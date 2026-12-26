from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import norm as _sp_norm

try:
    import kairos_physics as _kp
    USING_RUST_BACKEND = True
except ImportError:
    _kp = None
    USING_RUST_BACKEND = False

REPO_ROOT = Path(__file__).resolve().parent.parent
CLIP_Z = 3.719016
_QUANTILES_7 = np.array([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95], dtype=np.float64)


def _load_prob_leq():
    dro_path = REPO_ROOT / "ml" / "08_dro_tail_eval.py"
    if dro_path.exists():
        try:
            import importlib.util
            spec = importlib.util.spec_from_file_location("_kairos_08_dro", dro_path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod.prob_leq
        except Exception:
            pass
    def _fallback_prob_leq(P_sorted, thr=-1.5):
        return np.array(
            [np.interp(thr, row, _QUANTILES_7, left=0.0, right=1.0) for row in P_sorted],
            dtype=np.float64,
        )
    return _fallback_prob_leq


_PROB_LEQ_FN = _load_prob_leq()

HORIZON_LIMITATION_NOTES = {
    "flash_20d": (
        "flash_20d forecast reflects persistent soil-moisture memory from the unshocked "
        "historical record (sma_lag1/2/3 and sma_slope_3d dominate attribution). "
        "Sensitivity sweeps on Taluka_0 (2023 dekad 36) showed essentially zero response "
        "to single-dekad shock features: vpd_z_t [-3,+3] moved q50 by 0.000155 (0.04% of "
        "the ~0.40 prediction span) and spei_1m [-3,+3] by 0.001584 (0.40%). "
        "Treat the raw Monte Carlo soil-water rollout as the primary shock-responsive output "
        "for short-horizon scenarios."
    ),
    "seasonal_1m": (
        "Single-dekad shock influence on seasonal_1m flows primarily through spei_1m "
        "(sensitivity sweep [-2.06,+1.98] moved q50 by 0.8521, or 34.05% of the 2017-2023 "
        "p05-p95 span of 2.5027), NOT through soil-moisture/heat features: sma_t (0.23%), "
        "sm_deficit_x_vpd (0.13%), and vpd_z_t (0.27%) are near-flat on Taluka_0. "
        "Shock wiring: simulate_shock dynamically propagates both rain_delta and "
        "temp_delta into D' = P' - PET' (PET' = PET * (T' + 17.8) / (T + 17.8)) and "
        "recomputes spei_1m; lagged/3m features (spei_3m, pet_anom_t, tmax_anom_t, lags) remain at baseline."
    ),
    "seasonal_3m": (
        "seasonal_3m shows weak-to-moderate relative sensitivity to spei_1m (10.48% of "
        "span, 0.0043 absolute) and sma_t (29.61% of span, 0.0120 absolute, non-monotonic "
        "at sma_t=0.10), while sm_deficit_x_vpd (0.00%) and vpd_z_t (0.96%) are flat. "
        "Note that its entire 2017-2023 q50 p05-p95 prediction span is compressed to "
        "0.0406 ([-0.0321, +0.0085]), so absolute shock deltas remain very small. "
        "Shock wiring: simulate_shock dynamically propagates both rain_delta and "
        "temp_delta into PET' and spei_1m (spei_3m, pet_anom_t, tmax_anom_t, and lags remain at baseline)."
    ),
}


def _rollout_soil_water_mc_numpy(
    rain_mm, tmean_c, td_c, pet_mm, sm_rz,
    rain_delta_pct, temp_delta_c, n_ensemble,
):
    """Vectorized pure-Python/NumPy fallback matching water_balance.rs equations."""
    rng = np.random.default_rng()
    n = rain_mm.shape[0]
    p_shock = rain_mm[:, None] * (1.0 + rain_delta_pct / 100.0) + rng.normal(0.0, 0.1, size=(n, n_ensemble))
    t_shock = tmean_c[:, None] + temp_delta_c + rng.normal(0.0, 0.2, size=(n, n_ensemble))

    es = 0.6108 * np.exp((17.27 * t_shock) / (t_shock + 237.3))
    ea = 0.6108 * np.exp((17.27 * td_c[:, None]) / (td_c[:, None] + 237.3))
    vpd = np.maximum(0.0, es - ea)

    # Deliberate no-op baseline guard: when temp_delta_c == 0.0, MC random temperature
    # draws (dist_t) do not perturb PET — PET uses unperturbed pet_mm directly so
    # (0, 0) is bit-identical. PET' temperature scaling applies only to explicit temp_delta_c != 0.
    pet_shock = (
        pet_mm[:, None]
        if temp_delta_c == 0.0
        else np.maximum(0.0, pet_mm[:, None] * ((tmean_c[:, None] + temp_delta_c + 17.8) / np.maximum(tmean_c[:, None] + 17.8, 1e-6)))
    )
    s_now = sm_rz[:, None] * 280.0
    s_min, s_max = 28.0, 126.0
    aet = pet_shock * np.clip((s_now - s_min) / (s_max - s_min), 0.0, 1.0)
    s_next = np.clip(s_now + p_shock - aet, s_min, s_max) / 280.0

    sm_sorted = np.sort(s_next, axis=1)
    vpd_sorted = np.sort(vpd, axis=1)
    return np.column_stack([
        sm_sorted[:, n_ensemble // 2],
        sm_sorted[:, n_ensemble // 20],
        sm_sorted[:, (n_ensemble * 19) // 20],
        vpd_sorted[:, n_ensemble // 2],
    ])


def _compute_spei_scalar(x, alpha, beta, gamma_loc):
    if USING_RUST_BACKEND:
        return _kp.compute_spei(float(x), float(alpha), float(beta), float(gamma_loc))
    if x <= gamma_loc:
        return float(_sp_norm.ppf(1e-4))
    f = 1.0 / (1.0 + (alpha / (x - gamma_loc)) ** beta)
    f = 1e-4 if np.isnan(f) else float(np.clip(f, 1e-4, 1.0 - 1e-4))
    return float(_sp_norm.ppf(f))


_SHOCK_CACHE_APPLIED = True
_SHOCK_MEMO: dict[tuple, list] = {}

class KairosWorldModel:
    def __init__(
        self,
        raw_path=None,
        feature_path=None,
        climatology_path=None,
        artifacts_dir=None,
        aci_state_path=None,
        default_base_year=2023,
    ):
        self.using_rust_backend = USING_RUST_BACKEND
        self.raw_path = Path(raw_path) if raw_path else REPO_ROOT / "data" / "processed" / "kairos_raw_dekadal.parquet"
        self.feature_path = Path(feature_path) if feature_path else REPO_ROOT / "data" / "processed" / "kairos_features_2002_2024.parquet"
        self.climatology_path = Path(climatology_path) if climatology_path else REPO_ROOT / "ml" / "artifacts" / "climatology_params_1981_2013.json"
        self.artifacts_dir = Path(artifacts_dir) if artifacts_dir else REPO_ROOT / "ml" / "artifacts" / "stage1_v31_real"

        self.raw_df = pd.read_parquet(self.raw_path)
        self.feature_df = pd.read_parquet(self.feature_path)
        with open(self.climatology_path, "r", encoding="utf-8") as f:
            self.climatology = json.load(f)
        self.aci_state_path = Path(aci_state_path) if aci_state_path else self.artifacts_dir / "aci_state.json"
        if self.aci_state_path.exists():
            with open(self.aci_state_path, "r", encoding="utf-8") as f:
                self.aci_state = json.load(f)
        else:
            self.aci_state = {}

        self.models = {}
        self._load_models()

        all_cols = self.feature_df.columns.tolist()
        drop_keys = ["taluka_id", "year", "dekad_of_year", "target_flash", "target_seasonal_1m", "target_seasonal"]
        self.flash_feature_cols = [c for c in all_cols if c not in drop_keys + ["sma_t", "sm_deficit_x_vpd"]]
        self.seasonal_feature_cols = [c for c in all_cols if c not in drop_keys]

        self._flash_booster_q50 = self.models["flash_20d"].get_booster()
        self._s1m_booster_q50 = self.models["seasonal_1m"].get_booster() if "seasonal_1m" in self.models else None
        self._s3m_booster_q50 = self.models["seasonal_3m"].get_booster() if "seasonal_3m" in self.models else None

        expected_flash = list(self._flash_booster_q50.feature_names or [])
        if expected_flash and expected_flash != self.flash_feature_cols:
            raise ValueError(f"flash_20d feature mismatch: expected={expected_flash}, got={self.flash_feature_cols}")
        if self._s1m_booster_q50 is not None:
            expected_s1m = list(self._s1m_booster_q50.feature_names or [])
            if expected_s1m and expected_s1m != self.seasonal_feature_cols:
                raise ValueError(f"seasonal_1m feature mismatch: expected={expected_s1m}, got={self.seasonal_feature_cols}")
        if self._s3m_booster_q50 is not None:
            expected_s3m = list(self._s3m_booster_q50.feature_names or [])
            if expected_s3m and expected_s3m != self.seasonal_feature_cols:
                raise ValueError(f"seasonal_3m feature mismatch: expected={expected_s3m}, got={self.seasonal_feature_cols}")

        self._idx_vpd_z_t = self.flash_feature_cols.index("vpd_z_t")
        self._idx_spei_1m = self.flash_feature_cols.index("spei_1m")

        self._sidx_sma_t = self.seasonal_feature_cols.index("sma_t")
        self._sidx_sm_def = self.seasonal_feature_cols.index("sm_deficit_x_vpd")
        self._sidx_vpd_z_t = self.seasonal_feature_cols.index("vpd_z_t")
        self._sidx_spei_1m = self.seasonal_feature_cols.index("spei_1m")

        self._snapshot_cache = {}
        self._prepare_snapshot(default_base_year)

    def _load_models(self):
        for horizon in ["flash_20d", "seasonal_1m", "seasonal_3m"]:
            model_file = self.artifacts_dir / horizon / "xgb_mq.ubj"
            if model_file.exists():
                m = xgb.XGBRegressor()
                m.load_model(str(model_file))
                self.models[horizon] = m

    def _compute_spei_1m_vec(self, spei_1m_specs, wb_3d_vals):
        out = np.full(len(spei_1m_specs), np.nan, dtype=np.float32)
        for i, (kind, params) in enumerate(spei_1m_specs):
            val = float(wb_3d_vals[i])
            if not np.isfinite(val):
                continue
            if kind == "fallback":
                mu, sigma = params
                out[i] = np.float32(np.clip((val - mu) / sigma, -CLIP_Z, CLIP_Z))
            elif kind == "ll":
                out[i] = np.float32(_compute_spei_scalar(val, *params))
        return out

    def _predict_q50(self, booster, X):
        raw = np.asarray(booster.inplace_predict(X))
        if raw.ndim == 2:
            return raw[:, 3]  # [q05, q10, q25, q50, q75, q90, q95] -> q50 is index 3
        return raw

    def _predict_horizon_full(self, horizon_name, booster, X):
        raw = np.asarray(booster.inplace_predict(X))
        if raw.ndim != 2 or raw.shape[1] != 7:
            return {
                "q50": raw,
                "limitation_note": HORIZON_LIMITATION_NOTES[horizon_name],
            }
        P_sorted = np.sort(np.asarray(raw, dtype=np.float64), axis=1)
        q_hat = float(self.aci_state.get(horizon_name, {}).get("q_hat_final", 0.0))
        P_cal = P_sorted.copy()
        P_cal[:, 0] -= q_hat
        P_cal[:, 6] += q_hat
        P_cal = np.sort(P_cal, axis=1)
        prob_mod = _PROB_LEQ_FN(P_cal, thr=-1.0)
        prob_sev = _PROB_LEQ_FN(P_cal, thr=-1.5)
        return {
            "q05": P_sorted[:, 0],
            "q10": P_sorted[:, 1],
            "q25": P_sorted[:, 2],
            "q50": raw[:, 3],
            "q75": P_sorted[:, 4],
            "q90": P_sorted[:, 5],
            "q95": P_sorted[:, 6],
            "quantiles": P_sorted,
            "aci_q_hat": q_hat,
            "aci_lo": P_cal[:, 0],
            "aci_hi": P_cal[:, 6],
            "prob_mod": prob_mod,
            "prob_sev": prob_sev,
            "limitation_note": HORIZON_LIMITATION_NOTES[horizon_name],
        }

    def _prepare_snapshot(self, base_year, base_dekad=None):
        cache_key = (base_year, base_dekad)
        if cache_key in self._snapshot_cache:
            return self._snapshot_cache[cache_key]

        raw_sub = self.raw_df[self.raw_df["year"] == base_year]
        feat_sub = self.feature_df[self.feature_df["year"] == base_year]
        if base_dekad is not None:
            raw_sub = raw_sub[raw_sub["dekad_of_year"] == base_dekad]
            feat_sub = feat_sub[feat_sub["dekad_of_year"] == base_dekad]

        current_raw = raw_sub.groupby("taluka_id").last().reset_index()
        current_features = feat_sub.groupby("taluka_id").last().reset_index()
        current_raw = current_raw.set_index("taluka_id").reindex(current_features["taluka_id"]).reset_index()

        n = len(current_features)
        vpd_mu = np.zeros(n, dtype=np.float64)
        vpd_sigma = np.ones(n, dtype=np.float64)
        sm_mu = np.zeros(n, dtype=np.float64)
        sm_sigma = np.ones(n, dtype=np.float64)
        spei_1m_specs = []

        wb_curr_raw = current_raw["rain_mm"].values - current_raw["pet_mm"].values
        wb_3d_base = current_features["water_balance_3d"].values.astype(np.float64)
        wb_prev2 = wb_3d_base - wb_curr_raw

        tids = current_features["taluka_id"].tolist()
        dekads = current_features["dekad_of_year"].astype(int).tolist()
        for i, (tid, d) in enumerate(zip(tids, dekads)):
            stats = self.climatology[tid]["stats"].get(
                f"d{d}", {"vpd_mu": 0.0, "vpd_sigma": 1.0, "sm_mu": 0.0, "sm_sigma": 1.0}
            )
            vpd_mu[i] = float(stats.get("vpd_mu", 0.0))
            sig = float(stats.get("vpd_sigma", 1.0))
            vpd_sigma[i] = sig if sig != 0.0 else 1.0
            sm_mu[i] = float(stats.get("sm_mu", 0.0))
            sm_sig = float(stats.get("sm_sigma", 1.0))
            sm_sigma[i] = max(sm_sig, 0.01) if sm_sig > 0.0 else 1.0

            dkey = f"d{d}_1m"
            fb = self.climatology[tid].get("spei_fallback", {}).get(dkey)
            if fb is not None:
                spei_1m_specs.append(("fallback", (float(fb["mu"]), float(fb["sigma"]))))
            else:
                spei_params = self.climatology[tid]["spei"].get(dkey)
                spei_1m_specs.append(("ll", tuple(float(x) for x in spei_params)) if spei_params is not None else ("missing", ()))

        spei_1m_vec = self._compute_spei_1m_vec(spei_1m_specs, wb_3d_base)

        snap = {
            "taluka_ids": np.array(tids),
            "rain_mm": np.ascontiguousarray(current_raw["rain_mm"].values, dtype=np.float64),
            "tmean_c": np.ascontiguousarray(current_raw["tmean_c"].values, dtype=np.float64),
            "td_c": np.ascontiguousarray(current_raw["td_c"].values, dtype=np.float64),
            "pet_mm": np.ascontiguousarray(current_raw["pet_mm"].values, dtype=np.float64),
            "sm_rz": np.ascontiguousarray(current_raw["sm_rz_m3m3"].values, dtype=np.float64),
            "vpd_mu": vpd_mu,
            "vpd_sigma": vpd_sigma,
            "sm_mu": sm_mu,
            "sm_sigma": sm_sigma,
            "wb_prev2": np.ascontiguousarray(wb_prev2, dtype=np.float64),
            "spei_1m_specs": spei_1m_specs,
            "spei_1m_vec": spei_1m_vec,
            "base_X_flash": np.ascontiguousarray(current_features[self.flash_feature_cols].values, dtype=np.float32),
            "base_X_seasonal": np.ascontiguousarray(current_features[self.seasonal_feature_cols].values, dtype=np.float32),
        }
        self._snapshot_cache[cache_key] = snap
        return snap

    def _run_mc(self, snap, rain_delta, temp_delta, n_ensemble):
        if self.using_rust_backend:
            return _kp.rollout_soil_water_mc(
                snap["rain_mm"], snap["tmean_c"], snap["td_c"], snap["pet_mm"], snap["sm_rz"],
                float(rain_delta), float(temp_delta), int(n_ensemble),
            )
        return _rollout_soil_water_mc_numpy(
            snap["rain_mm"], snap["tmean_c"], snap["td_c"], snap["pet_mm"], snap["sm_rz"],
            float(rain_delta), float(temp_delta), int(n_ensemble),
        )

    def simulate_shock(self, rain_delta=0.0, temp_delta=0.0, base_year=2023, n_ensemble=500, base_dekad=None):
        _key = (
            str(getattr(slice_df.iloc[0], 'get', lambda *_: '')('date', '') if len(slice_df) else ''),
            len(slice_df),
            round(float(rain_delta_pct), 4),
            round(float(temp_delta_c), 4),
            str(horizon),
        )
        if _key in _SHOCK_MEMO:
            return [dict(r) for r in _SHOCK_MEMO[_key]]
        # OPTION 3 — KNOWN MODEL-SENSITIVITY LIMITATIONS (No retraining, no lag shifting):
        #   * flash_20d is dominated by frozen historical soil-moisture-memory lags
        #     (sma_lag1/2/3, sma_slope_3d) and is effectively invariant to vpd_z_t
        #     (0.04% of span) and spei_1m (0.40% of span) on Taluka_0.
        #   * seasonal_1m and seasonal_3m are NOT broadly sensitive to sma_t,
        #     sm_deficit_x_vpd, or vpd_z_t (all <= 0.96% except seasonal_3m sma_t at
        #     29.61% of a compressed 0.0406 span). Meaningful shock sensitivity flows
        #     primarily through spei_1m (34.05% seasonal_1m, 10.48% seasonal_3m).
        #   * Shocked spei_1m is recomputed dynamically from (P' - PET') with
        #     PET' = PET * (T' + 17.8) / (T + 17.8) in both MC rollout and SPEI-1m.
        snap = self._prepare_snapshot(base_year, base_dekad=base_dekad)
        res = self._run_mc(snap, rain_delta, temp_delta, n_ensemble)

        sm_med = res[:, 0]
        sma_t_z = np.clip((sm_med - snap["sm_mu"]) / np.maximum(snap["sm_sigma"], 0.01), -CLIP_Z, CLIP_Z).astype(np.float32)
        vpd_z_new = ((res[:, 3] - snap["vpd_mu"]) / snap["vpd_sigma"]).astype(np.float32)

        p_shock = snap["rain_mm"] * (1.0 + float(rain_delta) / 100.0)
        t_shock_mean = snap["tmean_c"] + float(temp_delta)
        pet_shock = np.maximum(0.0, snap["pet_mm"] * ((t_shock_mean + 17.8) / np.maximum(snap["tmean_c"] + 17.8, 1e-6)))
        wb_3d_shock = snap["wb_prev2"] + (p_shock - pet_shock)
        spei_1m_new = self._compute_spei_1m_vec(snap["spei_1m_specs"], wb_3d_shock)

        X_flash = snap["base_X_flash"].copy()
        X_flash[:, self._idx_vpd_z_t] = vpd_z_new
        X_flash[:, self._idx_spei_1m] = spei_1m_new

        X_seas = snap["base_X_seasonal"].copy()
        X_seas[:, self._sidx_sma_t] = sma_t_z
        X_seas[:, self._sidx_vpd_z_t] = vpd_z_new
        X_seas[:, self._sidx_sm_def] = (-sma_t_z) * vpd_z_new
        X_seas[:, self._sidx_spei_1m] = spei_1m_new

        return {
            "backend": "rust" if self.using_rust_backend else "numpy",
            "taluka_ids": snap["taluka_ids"],
            "physical_mc": {
                "sm_med": res[:, 0],
                "sm_p05": res[:, 1],
                "sm_p95": res[:, 2],
                "vpd_med": res[:, 3],
            },
            "flash_20d": self._predict_horizon_full("flash_20d", self._flash_booster_q50, X_flash),
            "seasonal_1m": (
                self._predict_horizon_full("seasonal_1m", self._s1m_booster_q50, X_seas)
                if self._s1m_booster_q50 is not None
                else {"q50": None, "limitation_note": HORIZON_LIMITATION_NOTES["seasonal_1m"]}
            ),
            "seasonal_3m": (
                self._predict_horizon_full("seasonal_3m", self._s3m_booster_q50, X_seas)
                if self._s3m_booster_q50 is not None
                else {"q50": None, "limitation_note": HORIZON_LIMITATION_NOTES["seasonal_3m"]}
            ),
        }

    def benchmark_simulate_shock(self, rain_delta=-30.0, temp_delta=2.0, base_year=2023, n_ensemble=500, n_runs=10):
        rows = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            snap = self._prepare_snapshot(base_year)
            t1 = time.perf_counter()
            res = self._run_mc(snap, rain_delta, temp_delta, n_ensemble)
            t2 = time.perf_counter()
            X = snap["base_X_flash"].copy()
            X[:, self._idx_vpd_z_t] = ((res[:, 3] - snap["vpd_mu"]) / snap["vpd_sigma"]).astype(np.float32)
            p_shock = snap["rain_mm"] * (1.0 + float(rain_delta) / 100.0)
            pet_shock = np.maximum(0.0, snap["pet_mm"] * ((snap["tmean_c"] + float(temp_delta) + 17.8) / np.maximum(snap["tmean_c"] + 17.8, 1e-6)))
            X[:, self._idx_spei_1m] = self._compute_spei_1m_vec(snap["spei_1m_specs"], snap["wb_prev2"] + (p_shock - pet_shock))
            t3 = time.perf_counter()
            preds = self._flash_booster_q50.inplace_predict(X)
            t4 = time.perf_counter()
            rows.append(((t1 - t0) * 1000, (t2 - t1) * 1000, (t3 - t2) * 1000, (t4 - t3) * 1000, (t4 - t0) * 1000, preds))
        return rows


if __name__ == "__main__":
    wm = KairosWorldModel()
    print(f"Backend: {'RUST (kairos_physics)' if wm.using_rust_backend else 'PURE-PYTHON NUMPY FALLBACK'}")
    print(f"Loaded horizons: {list(wm.models.keys())}")
    out = wm.simulate_shock(rain_delta=-30.0, temp_delta=2.0, base_year=2023, n_ensemble=500)
    print("\n--- simulate_shock(-30%, +2.0C) END-TO-END CHECK ---")
    print("physical_mc[0]:", {k: round(float(v[0]), 4) for k, v in out["physical_mc"].items()})
    for h in ["flash_20d", "seasonal_1m", "seasonal_3m"]:
        vals = out[h]["q50"]
        print(f"\n[{h}] first 5 q50: {np.round(vals[:5], 4) if vals is not None else None}")
        print(f"[{h}] limitation_note: {out[h]['limitation_note']}")

    bench = wm.benchmark_simulate_shock(-30.0, 2.0, n_runs=10)
    arr = np.array([r[:5] for r in bench[1:]])
    print("\nSteady-state median (Runs 2-10, flash_20d benchmark): "
          f"prep={np.median(arr[:,0]):.2f} ms | mc={np.median(arr[:,1]):.2f} ms | "
          f"feat={np.median(arr[:,2]):.2f} ms | xgb={np.median(arr[:,3]):.2f} ms | "
          f"TOTAL={np.median(arr[:,4]):.2f} ms")
