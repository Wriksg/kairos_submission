"""
KAIROS-Omega Pillar 2A Closeout:
  1) Thorough PyOperon re-run (pop=1000, gen=100, max_len=16, sub=25000) + Pareto front + stats.
  2) Smooth C^inf soft-clamp on (theta, VPD) inputs & output r within 2002-2013 envelope.
  3) Exact monsoon-season bias closure (+0.0298 -> remaining) on Train 2002-2013 & Unseen Val 2014-2016.
Updates data/physics/discovered_symbolic_law.json (leaves 2017-2023 strictly blind).
"""
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import jax.numpy as jnp

spec_u = importlib.util.spec_from_file_location("ude_real", "omega_lab/01_jax_fractional_ude_real.py")
ude = importlib.util.module_from_spec(spec_u); spec_u.loader.exec_module(ude)

spec_s = importlib.util.spec_from_file_location("sindy_mod", "omega_lab/02_symbolic_sindy_operon.py")
smod = importlib.util.module_from_spec(spec_s); spec_s.loader.exec_module(smod)


def softplus_stable(z):
    z = np.asarray(z, dtype=np.float64)
    return np.where(z > 30.0, z, np.log1p(np.exp(np.clip(z, -40.0, 30.0))))


def soft_clamp_np(x, lo, hi, frac=0.05):
    """Smooth C^inf saturation keeping x within [lo, hi] (exact Rust-translatable formula)."""
    eps = max(frac * (hi - lo), 1e-6)
    x_lo = lo + eps * softplus_stable((x - lo) / eps)
    return hi - eps * softplus_stable((hi - x_lo) / eps)


def eval_stlsq_clamped(X_raw, b_vec, intercept, coef_raw, bounds, out_lo, out_hi, frac=0.05):
    """Evaluate STLSQ physical law with soft-clamped (theta, vpd, vci, rain_norm) & output r."""
    idx = {n: i for i, n in enumerate(smod.BASIS_NAMES)}
    th = soft_clamp_np(X_raw[:, idx["theta"]], bounds["theta"][0], bounds["theta"][1], frac)
    vpd = soft_clamp_np(X_raw[:, idx["vpd"]], bounds["vpd"][0], bounds["vpd"][1], frac)
    vci = soft_clamp_np(X_raw[:, idx["vci"]], bounds["vci"][0], bounds["vci"][1], frac)
    rain_n = soft_clamp_np(X_raw[:, idx["rain_norm"]], bounds["rain_norm"][0], bounds["rain_norm"][1], frac)
    # Reconstruct ef cleanly from original basis: vpd_x_1m_ef / max(vpd, 1e-6)
    orig_vpd = np.maximum(X_raw[:, idx["vpd"]], 1e-6)
    one_m_ef = np.where(X_raw[:, idx["vpd"]] > 1e-6, X_raw[:, idx["vpd_x_1m_ef"]] / orig_vpd, 0.0)
    one_m_ef = soft_clamp_np(one_m_ef, 0.0, 1.0, frac)

    feats = {
        "theta": th,
        "vpd": vpd,
        "vci": vci,
        "theta_pow_neg_b": np.power(np.maximum(th, 0.05), -b_vec),
        "vpd_x_1m_ef": vpd * one_m_ef,
        "theta_x_vpd": th * vpd,
        "rain_norm": rain_n,
    }
    r_raw = np.full(len(X_raw), float(intercept), dtype=np.float64)
    for k, c in coef_raw.items():
        if k in feats:
            r_raw += float(c) * feats[k]
    r_safe = soft_clamp_np(r_raw, out_lo, out_hi, frac)
    return r_raw, r_safe


def main():
    t0 = time.perf_counter()
    law_path = Path("data/physics/discovered_symbolic_law.json")
    with open(law_path, "r", encoding="utf-8") as f:
        law = json.load(f)
    with open("data/physics/taluka_soil_params_76_real.json", "r", encoding="utf-8") as f:
        p_json = json.load(f)
    fitted = p_json["talukas"]

    # Recompute exact train/val residuals & basis matrices (identical to 02_symbolic_sindy_operon.py)
    taluka_ids, _d, arrs, _c, _t0_tr, _t0_s1, _t0_va = ude._prep_real_data("data/real/kairos_raw_dekadal.parquet")
    df_meta = pd.read_parquet("data/real/kairos_raw_dekadal.parquet")
    yr_df = df_meta[(df_meta["taluka_id"] == taluka_ids[0]) & (df_meta["year"] >= 2001) & (df_meta["year"] <= 2016)].sort_values(["year", "dekad_of_year"])
    yr_arr = yr_df["year"].to_numpy()
    dk_arr = yr_df["dekad_of_year"].to_numpy()

    idx_2002 = int(np.where(yr_arr == 2002)[0][0])
    idx_2014 = int(np.where(yr_arr == 2014)[0][0])
    t_tr = list(range(max(idx_2002, ude.MEM_WIN), idx_2014))
    t_va = list(range(idx_2014, len(yr_arr)))

    params_mat = jnp.asarray([[fitted[tid][k] for k in ude.PARAM_NAMES] for tid in taluka_ids], dtype=jnp.float32)
    b_vec_76 = np.asarray(params_mat[:, 3])

    tr_t = smod._build_step_tensors(arrs, t_tr)
    va_t = smod._build_step_tensors(arrs, t_va)
    pred_tr, ef_tr = smod._one_step_batch(params_mat, tr_t[0], tr_t[1], tr_t[2], tr_t[3], tr_t[4], tr_t[5], tr_t[7])
    pred_va, ef_va = smod._one_step_batch(params_mat, va_t[0], va_t[1], va_t[2], va_t[3], va_t[4], va_t[5], va_t[7])

    r_tr_2d = np.asarray(tr_t[6] - pred_tr)
    r_va_2d = np.asarray(va_t[6] - pred_va)
    r_tr = r_tr_2d.reshape(-1)
    r_va = r_va_2d.reshape(-1)

    b_tr = np.broadcast_to(b_vec_76[:, None], (76, len(t_tr))).reshape(-1)
    b_va = np.broadcast_to(b_vec_76[:, None], (76, len(t_va))).reshape(-1)

    X_tr = smod._assemble_basis(
        np.asarray(tr_t[0]), np.asarray(tr_t[1]), np.asarray(tr_t[2]),
        np.asarray(tr_t[3]), np.asarray(tr_t[4]), np.asarray(tr_t[5]),
        np.asarray(ef_tr), np.broadcast_to(b_vec_76[:, None], (76, len(t_tr))),
    ).reshape(-1, len(smod.BASIS_NAMES))
    X_va = smod._assemble_basis(
        np.asarray(va_t[0]), np.asarray(va_t[1]), np.asarray(va_t[2]),
        np.asarray(va_t[3]), np.asarray(va_t[4]), np.asarray(va_t[5]),
        np.asarray(ef_va), np.broadcast_to(b_vec_76[:, None], (76, len(t_va))),
    ).reshape(-1, len(smod.BASIS_NAMES))

    # ================= CHECK 1: THOROUGH PYOPERON RE-RUN =================
    print("=== CHECK 1: THOROUGH PYOPERON RE-RUN (pop=1000, gen=100, max_len=16, sub=25000) ===")
    from pyoperon.sklearn import SymbolicRegressor as OperonSR
    rng = np.random.default_rng(42)
    sub_n = min(25000, len(X_tr))
    idx_sub = rng.choice(len(X_tr), size=sub_n, replace=False)

    op = OperonSR(
        allowed_symbols="add,sub,mul,div,constant,variable",
        offspring_generator="basic",
        max_length=16,
        max_depth=6,
        population_size=1000,
        generations=100,
        random_state=42,
        n_threads=4,
        objectives=["rmse", "length"],
        model_selection_criterion="minimum_description_length",
    )
    t_op = time.perf_counter()
    op.fit(X_tr[idx_sub], r_tr[idx_sub])
    op_sec = time.perf_counter() - t_op

    op_pred_tr = np.asarray(op.predict(X_tr))
    op_pred_va = np.asarray(op.predict(X_va))
    op_str = op.get_model_string(op.model_, names=smod.BASIS_NAMES, precision=5)
    base_tr = smod._rmse(r_tr, np.zeros_like(r_tr))
    base_va = smod._rmse(r_va, np.zeros_like(r_va))
    op_tr_e = smod._rmse(r_tr, op_pred_tr)
    op_va_e = smod._rmse(r_va, op_pred_va)
    stats = getattr(op, "stats_", {})
    print(f"  runtime={op_sec:.2f}s | stats_={stats}")
    print(f"  MDL-selected expr: r = {op_str}")
    print(f"  train_RMSE={op_tr_e:.6f} ({100*(base_tr-op_tr_e)/base_tr:+.2f}%) | val_RMSE={op_va_e:.6f} ({100*(base_va-op_va_e)/base_va:+.2f}%)")

    pareto_summary = []
    pf = getattr(op, "pareto_front_", None)
    if pf:
        print(f"\n  Pareto front ({len(pf)} models):")
        for entry in pf[:12]:
            try:
                m_obj = entry.get("tree") if isinstance(entry, dict) else entry
                m_len = entry.get("length", "?") if isinstance(entry, dict) else "?"
                m_fit = entry.get("mean_squared_error", entry.get("objective_values", "?")) if isinstance(entry, dict) else "?"
                m_str = op.get_model_string(m_obj, names=smod.BASIS_NAMES, precision=4) if m_obj is not None else str(entry)
                print(f"    len={m_len} | fit={m_fit} | {m_str}")
                pareto_summary.append({"length": m_len, "fit": str(m_fit), "expr": m_str})
            except Exception as ex:
                print(f"    (could not format entry: {ex})")

    # ================= CHECK 2: SOFT CLAMP ENVELOPE (2002-2013) =================
    print("\n=== CHECK 2: SOFT-CLAMP ENVELOPE (2002-2013 OBSERVED BOUNDS, frac=0.05) ===")
    bounds = {}
    for nm in ["theta", "vpd", "vci", "rain_norm"]:
        j = smod.BASIS_NAMES.index(nm)
        col = X_tr[:, j]
        bounds[nm] = [round(float(col.min()), 6), round(float(col.max()), 6)]
        print(f"  {nm:12s} 2002-2013 min/max = [{bounds[nm][0]:.4f}, {bounds[nm][1]:.4f}]")

    out_lo = float(np.quantile(r_tr, 0.005))
    out_hi = float(np.quantile(r_tr, 0.995))
    print(f"  output r soft-clamp (p00.5..p99.5) = [{out_lo:+.5f}, {out_hi:+.5f}] (raw min/max=[{r_tr.min():+.5f}, {r_tr.max():+.5f}])")

    st = law["stlsq_best"]
    r_tr_raw, r_tr_safe = eval_stlsq_clamped(X_tr, b_tr, st["intercept_raw"], st["coef_raw"], bounds, out_lo, out_hi)
    r_va_raw, r_va_safe = eval_stlsq_clamped(X_va, b_va, st["intercept_raw"], st["coef_raw"], bounds, out_lo, out_hi)

    raw_tr_e, safe_tr_e = smod._rmse(r_tr, r_tr_raw), smod._rmse(r_tr, r_tr_safe)
    raw_va_e, safe_va_e = smod._rmse(r_va, r_va_raw), smod._rmse(r_va, r_va_safe)
    print(f"  TRAIN RMSE: unclamped={raw_tr_e:.6f} | soft-clamped={safe_tr_e:.6f} (diff={safe_tr_e-raw_tr_e:+.6f})")
    print(f"  VAL   RMSE: unclamped={raw_va_e:.6f} | soft-clamped={safe_va_e:.6f} (diff={safe_va_e-raw_va_e:+.6f})")

    # Extreme out-of-envelope stress test
    idx = {n: i for i, n in enumerate(smod.BASIS_NAMES)}
    X_ext = np.zeros((3, len(smod.BASIS_NAMES)), dtype=np.float64)
    # 0: extreme dry heatwave (theta=0.01, vpd=20 kPa), 1: flooded heat (theta=0.90, vpd=20 kPa), 2: extreme rain (rain=1000mm)
    X_ext[0, [idx["theta"], idx["vpd"], idx["vpd_x_1m_ef"], idx["theta_x_vpd"]]] = [0.01, 20.0, 20.0, 0.2]
    X_ext[1, [idx["theta"], idx["vpd"], idx["vpd_x_1m_ef"], idx["theta_x_vpd"]]] = [0.90, 20.0, 10.0, 18.0]
    X_ext[2, [idx["theta"], idx["vpd"], idx["rain_norm"]]] = [0.48, 0.8, 10.0]
    ext_raw, ext_safe = eval_stlsq_clamped(X_ext, np.array([0.5, 0.5, 0.5]), st["intercept_raw"], st["coef_raw"], bounds, out_lo, out_hi)
    for k, lbl in enumerate(["dry_heat(th=0.01,VPD=20)", "wet_heat(th=0.90,VPD=20)", "deluge(rain=1000mm)"]):
        print(f"  stress {lbl:26s}: raw={ext_raw[k]:+.4f} -> soft_clamped={ext_safe[k]:+.4f}")

    # ================= CHECK 3: EXACT MONSOON BIAS CLOSURE =================
    print("\n=== CHECK 3: MONSOON-SEASON BIAS CLOSURE (d16-27 vs dry) ===")
    dk_tr = dk_arr[t_tr]
    dk_va = dk_arr[t_va]
    m_tr_2d = np.broadcast_to((dk_tr >= 16) & (dk_tr <= 27), (76, len(t_tr))).reshape(-1)
    m_va_2d = np.broadcast_to((dk_va >= 16) & (dk_va <= 27), (76, len(t_va))).reshape(-1)

    closure = {}
    for split, r_true, r_corr, mask in [
        ("train_2002_2013", r_tr, r_tr_safe, m_tr_2d),
        ("val_2014_2016", r_va, r_va_safe, m_va_2d),
    ]:
        closure[split] = {}
        print(f"  [{split}]")
        for seg, smask in [("monsoon_d16_27", mask), ("dry_other", ~mask), ("overall", np.ones_like(mask, dtype=bool))]:
            b0 = float(r_true[smask].mean())
            b1 = float((r_true[smask] - r_corr[smask]).mean())
            e0 = smod._rmse(r_true[smask], np.zeros_like(r_true[smask]))
            e1 = smod._rmse(r_true[smask], r_corr[smask])
            b_closed_pct = 100.0 * (abs(b0) - abs(b1)) / abs(b0) if abs(b0) > 1e-8 else 0.0
            e_red_pct = 100.0 * (e0 - e1) / e0
            closure[split][seg] = {
                "bias_before": round(b0, 6), "bias_after": round(b1, 6),
                "bias_closed_pct": round(b_closed_pct, 2),
                "rmse_before": round(e0, 6), "rmse_after": round(e1, 6),
                "rmse_red_pct": round(e_red_pct, 2),
            }
            print(f"    {seg:15s}: bias {b0:+.5f} -> {b1:+.5f} (closed {b_closed_pct:5.1f}%) | RMSE {e0:.5f} -> {e1:.5f} ({e_red_pct:+.2f}%)")

    # Save enriched JSON
    law["pyoperon_thorough"] = {
        "config": {"population_size": 1000, "generations": 100, "max_length": 16, "max_depth": 6, "subsample_n": int(sub_n), "model_selection_criterion": "minimum_description_length"},
        "stats": {k: (int(v) if isinstance(v, (int, np.integer)) else float(v) if isinstance(v, (float, np.floating)) else str(v)) for k, v in stats.items()} if isinstance(stats, dict) else str(stats),
        "runtime_s": round(op_sec, 2),
        "expression": op_str,
        "train_rmse": op_tr_e,
        "val_rmse": op_va_e,
        "train_reduction_pct": round(100.0 * (base_tr - op_tr_e) / base_tr, 2),
        "val_reduction_pct": round(100.0 * (base_va - op_va_e) / base_va, 2),
        "pareto_front": pareto_summary,
    }
    law["soft_clamp_spec"] = {
        "method": "smooth_softplus_clamp",
        "frac": 0.05,
        "input_bounds_2002_2013": bounds,
        "output_bounds_p005_p995": [round(out_lo, 6), round(out_hi, 6)],
        "train_rmse_unclamped": round(raw_tr_e, 6),
        "train_rmse_clamped": round(safe_tr_e, 6),
        "val_rmse_unclamped": round(raw_va_e, 6),
        "val_rmse_clamped": round(safe_va_e, 6),
        "stress_tests": {
            "dry_heat_th001_vpd20": {"raw": round(float(ext_raw[0]), 5), "clamped": round(float(ext_safe[0]), 5)},
            "wet_heat_th090_vpd20": {"raw": round(float(ext_raw[1]), 5), "clamped": round(float(ext_safe[1]), 5)},
            "deluge_rain1000": {"raw": round(float(ext_raw[2]), 5), "clamped": round(float(ext_safe[2]), 5)},
        },
    }
    law["seasonal_bias_closure"] = closure
    law_path.write_text(json.dumps(law, indent=2), encoding="utf-8")
    print(f"\nUpdated {law_path} in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
