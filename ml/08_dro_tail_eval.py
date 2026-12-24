"""Standalone DRO-MILP CVaR90 tail-loss evaluation on the locked blind 2017-2023 set.

Uses the exact frozen Stage 1 mq_vec_d3 models (ml/artifacts/stage1_v31_real/*/xgb_mq.ubj)
and real WorldPop population_total from data/processed/taluka_static_metadata.csv.
NO retraining, NO edits to metrics_test_2017_2023.json or 07_blind_test_2017_2023.py.
Outputs ml/artifacts/stage1_v31_real/dro_tail_eval_2017_2023.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
import kairos_physics as kp

ARTIFACT_DIR = REPO_ROOT / "ml" / "artifacts" / "stage1_v31_real"
FEATURE_PATH = REPO_ROOT / "data" / "processed" / "kairos_features_2002_2024.parquet"
META_CSV_PATH = REPO_ROOT / "data" / "processed" / "taluka_static_metadata.csv"
RAW_PATH = REPO_ROOT / "data" / "processed" / "kairos_raw_dekadal.parquet"
LOCKED_TEST_JSON = ARTIFACT_DIR / "metrics_test_2017_2023.json"
ACI_STATE_JSON = ARTIFACT_DIR / "aci_state.json"
OUT_JSON = ARTIFACT_DIR / "dro_tail_eval_2017_2023.json"

QUANTILES = np.array([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95], dtype=np.float64)
TARGET_ALPHA = 0.10
GAMMA = 0.015
WINDOW_DEKADS = 36
WINDOW_OBS = WINDOW_DEKADS * 76
HORIZON_SPECS = [
    ("flash_20d", "sma_t", 2, ["sma_t", "sm_deficit_x_vpd"]),
    ("seasonal_1m", "spei_3m", 3, []),
    ("seasonal_3m", "spei_3m", 9, []),
]


def load_real_worldpop():
    if META_CSV_PATH.exists():
        mc = pd.read_csv(META_CSV_PATH)
        if "population_total" in mc.columns and "taluka_id" in mc.columns:
            src = f"taluka_static_metadata.csv"
            pop_df = mc[["taluka_id", "population_total"]].copy()
        else:
            raise ValueError(f"Expected taluka_id & population_total in {META_CSV_PATH}")
    else:
        raw = pd.read_parquet(RAW_PATH)
        src = "kairos_raw_dekadal.parquet"
        pop_df = raw.groupby("taluka_id", as_index=False)["population_total"].first()

    # Assert real MH_* WorldPop data (not synthetic Taluka_* or placeholder STANDIN)
    tids = pop_df["taluka_id"].astype(str).tolist()
    assert len(tids) == 76, f"Expected 76 Talukas, got {len(tids)}"
    assert all(t.startswith("MH_") for t in tids), f"Non-MH IDs detected: {tids[:5]}"
    assert pop_df["population_total"].isna().sum() == 0, "NaNs found in population_total"
    assert (pop_df["population_total"] > 0).all(), "Non-positive population_total found"
    return pop_df, src


def prob_leq(P_sorted, thr=-1.5):
    return np.array([np.interp(thr, row, QUANTILES, left=0.0, right=1.0) for row in P_sorted], dtype=np.float64)


def eval_dro_block(df_t, y_t, P_t, aci_w_vec, pop_vec, kappa1=0.05, kappa2=0.0, v0=1.0, lipschitz_l=2.0, k_cap=15, thr=-1.5):
    p_nom = prob_leq(P_t, thr=thr)
    v_neutral = [1.0] * len(p_nom)  # barrier neutralized (kappa2=0.0) until real gMAM V_j is integrated
    p_dro = np.asarray(
        kp.wasserstein_dro_risk_batch(
            p_nom.tolist(), aci_w_vec.tolist(), v_neutral, kappa1, kappa2, v0, lipschitz_l
        ),
        dtype=np.float64,
    )
    sev = (y_t <= thr).astype(np.float64)
    brier_nom = float(np.mean((p_nom - sev) ** 2))
    brier_dro = float(np.mean((p_dro - sev) ** 2))

    tmp = pd.DataFrame({
        "year": df_t["year"].values,
        "dekad_of_year": df_t["dekad_of_year"].values,
        "sev_pop": sev * pop_vec,
        "sc_nom": p_nom * pop_vec,
        "sc_dro": p_dro * pop_vec,
    })
    miss_nom, miss_dro, tot_sev = [], [], []
    for _, g in tmp.groupby(["year", "dekad_of_year"], sort=True):
        sp = g["sev_pop"].to_numpy()
        tot_sev.append(float(sp.sum()))
        i_nom = np.argsort(-g["sc_nom"].to_numpy())[:k_cap]
        i_dro = np.argsort(-g["sc_dro"].to_numpy())[:k_cap]
        miss_nom.append(float(sp.sum() - sp[i_nom].sum()))
        miss_dro.append(float(sp.sum() - sp[i_dro].sum()))

    mn = np.asarray(miss_nom, dtype=np.float64)
    md = np.asarray(miss_dro, dtype=np.float64)
    k_tail = max(1, int(np.ceil(0.10 * len(mn))))
    cvar90_nom = float(np.sort(mn)[-k_tail:].mean())
    cvar90_dro = float(np.sort(md)[-k_tail:].mean())
    return {
        "kappa1": kappa1,
        "kappa2": kappa2,
        "lipschitz_l": lipschitz_l,
        "k_cap_per_dekad": k_cap,
        "severity_threshold": thr,
        "severe_event_rate": float(sev.mean()),
        "n_dekads": int(len(mn)),
        "mean_true_sev_pop": float(np.mean(tot_sev)),
        "p_nom_mean": float(p_nom.mean()),
        "p_dro_mean": float(p_dro.mean()),
        "brier_nominal": brier_nom,
        "brier_dro": brier_dro,
        "brier_delta_dro_minus_nom": float(brier_dro - brier_nom),
        "mean_missed_sev_pop_nom": float(mn.mean()),
        "mean_missed_sev_pop_dro": float(md.mean()),
        "cvar90_missed_sev_pop_nom": cvar90_nom,
        "cvar90_missed_sev_pop_dro": cvar90_dro,
        "cvar90_delta_dro_minus_nom": float(cvar90_dro - cvar90_nom),
        "cvar90_pct_change": float(100.0 * (cvar90_dro - cvar90_nom) / cvar90_nom) if cvar90_nom > 0 else 0.0,
    }


def main():
    pop_df, pop_src = load_real_worldpop()
    print(f"WorldPop source verified: {pop_src} | 76 MH_* Talukas | "
          f"min={pop_df['population_total'].min():.0f} med={pop_df['population_total'].median():.0f} "
          f"max={pop_df['population_total'].max():.0f} total={pop_df['population_total'].sum():.0f}")

    feat = pd.read_parquet(FEATURE_PATH).sort_values(["taluka_id", "year", "dekad_of_year"]).reset_index(drop=True)
    locked = json.loads(LOCKED_TEST_JSON.read_text(encoding="utf-8"))["horizons"]
    aci_state = json.loads(ACI_STATE_JSON.read_text(encoding="utf-8"))

    out = {
        "population_source": pop_src,
        "worldpop_total_76": float(pop_df["population_total"].sum()),
        "model_dir": str(ARTIFACT_DIR.relative_to(REPO_ROOT)),
        "eval_target_years": [2017, 2023],
        "barrier_note": "Neutralized (kappa2=0.0) because raw gMAM V_j is scoped as retrospective severity attribution, not early warning.",
        "horizons": {},
    }

    for hname, target_col, shift_k, extra_drop in HORIZON_SPECS:
        df = feat.copy()
        df["target"] = df.groupby("taluka_id")[target_col].shift(-shift_k)
        df["target_year"] = df.groupby("taluka_id")["year"].shift(-shift_k)
        df = df.dropna(subset=["target", "target_year"]).copy()
        df["target_year"] = df["target_year"].astype(int)
        df = df[(df["target_year"] >= 2014) & (df["target_year"] <= 2023)].copy()
        df = df.merge(pop_df, on="taluka_id", how="left")
        assert df["population_total"].isna().sum() == 0
        df = df.sort_values(["year", "dekad_of_year", "taluka_id"]).reset_index(drop=True)

        drop_cols = ["taluka_id", "year", "dekad_of_year", "target", "target_year", "population_total"] + extra_drop
        fcols = [c for c in df.columns if c not in drop_cols]

        model = xgb.XGBRegressor()
        model.load_model(str(ARTIFACT_DIR / hname / "xgb_mq.ubj"))
        expected_f = list(model.get_booster().feature_names or [])
        assert expected_f == fcols, f"{hname} feature mismatch"

        P_all = np.asarray(model.predict(df[fcols]), dtype=np.float64)
        P_all = np.sort(P_all, axis=1)
        y_all = df["target"].to_numpy(dtype=np.float64)
        e_signed = np.maximum(P_all[:, 0] - y_all, y_all - P_all[:, 6])

        dekad_sizes = df.groupby(["year", "dekad_of_year"], sort=True).size().to_numpy(dtype=int).tolist()
        val_dekads = df[df["target_year"] <= 2016].groupby(["year", "dekad_of_year"], sort=True).ngroups
        alpha_d, qhat_d = kp.run_aci_dekadal_closed_loop(
            e_signed.tolist(), dekad_sizes, TARGET_ALPHA, GAMMA, WINDOW_OBS
        )
        qh_row = np.repeat(np.asarray(qhat_d, dtype=np.float64), dekad_sizes)

        # Cross-check seam and test ACI coverage against locked c58c0be metrics
        seam_a = abs(float(alpha_d[val_dekads - 1]) - float(aci_state[hname]["alpha_final"]))
        tmask = (df["target_year"].to_numpy() >= 2017) & (df["target_year"].to_numpy() <= 2023)
        df_t = df.loc[tmask].reset_index(drop=True)
        y_t = y_all[tmask]
        P_t = P_all[tmask]
        qh_t = qh_row[tmask]
        aci_w = (P_t[:, 6] - P_t[:, 0]) + 2.0 * qh_t
        pop_t = df_t["population_total"].to_numpy(dtype=np.float64)

        cov_chk = float(np.mean(e_signed[tmask] <= qh_t))
        w_chk = float(np.mean(aci_w))
        locked_ov = locked[hname].get("test_2017_2023") or locked[hname].get("overall") or {}
        print(f"\n=== {hname} (n_test={len(df_t)}, seam_alpha_diff={seam_a:.2e}, ACI_cov={cov_chk:.2%} vs locked {locked_ov.get('aci_cov90', float('nan')):.2%}, W90={w_chk:.3f}) ===")

        res_k05 = eval_dro_block(df_t, y_t, P_t, aci_w, pop_t, kappa1=0.05, kappa2=0.0, lipschitz_l=2.0, k_cap=15, thr=-1.5)
        res_k10 = eval_dro_block(df_t, y_t, P_t, aci_w, pop_t, kappa1=0.10, kappa2=0.0, lipschitz_l=2.0, k_cap=15, thr=-1.5)
        for tag, r in [("kappa1=0.05", res_k05), ("kappa1=0.10", res_k10)]:
            print(
                f"  [{tag}] sev_rate={100*r['severe_event_rate']:.2f}% | "
                f"Brier: nom={r['brier_nominal']:.4f} dro={r['brier_dro']:.4f} (d={r['brier_delta_dro_minus_nom']:+.4f}) | "
                f"MeanMissPop: {r['mean_missed_sev_pop_nom']:,.0f} -> {r['mean_missed_sev_pop_dro']:,.0f} | "
                f"CVaR90: {r['cvar90_missed_sev_pop_nom']:,.0f} -> {r['cvar90_missed_sev_pop_dro']:,.0f} "
                f"(d={r['cvar90_delta_dro_minus_nom']:+,.0f}, {r['cvar90_pct_change']:+.2f}%)"
            )

        out["horizons"][hname] = {
            "n_test_rows": int(len(df_t)),
            "seam_alpha_diff": seam_a,
            "aci_cov90_check": cov_chk,
            "aci_cov90_locked": float(locked_ov.get("aci_cov90", float("nan"))),
            "aci_width90_check": w_chk,
            "dro_kappa1_005": res_k05,
            "dro_kappa1_010": res_k10,
        }

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
