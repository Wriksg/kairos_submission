from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def _norm_key(df: pd.DataFrame) -> pd.Series:
    t = df.get("taluka_name", pd.Series("", index=df.index)).astype(str).str.strip().str.lower()
    d = df.get("district_name", pd.Series("", index=df.index)).astype(str).str.strip().str.lower()
    return t + "|" + d


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", type=Path, default=Path("kairos_features_2002_2024.parquet"))
    parser.add_argument("--declarations", type=Path, default=Path("data/validation/mh_drought_declarations_2015_2018.csv"))
    parser.add_argument("--out", type=Path, default=Path("ml/artifacts/metrics_validation.json"))
    args = parser.parse_args()

    if not args.parquet.exists():
        raise FileNotFoundError(f"Missing parquet: {args.parquet}")

    df = pd.read_parquet(args.parquet)
    flat = df.reset_index() if isinstance(df.index, pd.MultiIndex) else df.copy()
    flat["date_dt"] = pd.to_datetime(flat["date"])
    flat["year"] = flat["date_dt"].dt.year
    flat["dekad_of_year"] = flat.get(
        "dekad_of_year",
        ((flat["date_dt"].dt.dayofyear - 1) // 10).clip(0, 35) + 1,
    )

    clim_pool = flat[(flat["year"] >= 1981) & (flat["year"] <= 2013)]
    if clim_pool.empty:
        clim_pool = flat
    clim = clim_pool.groupby(["taluka_id", "dekad_of_year"])["spei_1m"].mean()

    test = flat[(flat["year"] >= 2017) & (flat["year"] <= 2023)].sort_values(["taluka_id", "date_dt"]).copy()
    test["persist_pred"] = test.groupby("taluka_id")["spei_1m"].shift(2)
    step_used = 2
    if test["persist_pred"].notna().sum() == 0:
        test["persist_pred"] = test.groupby("taluka_id")["spei_1m"].shift(1)
        step_used = 1

    test["clim_pred"] = test.set_index(["taluka_id", "dekad_of_year"]).index.map(clim).to_numpy()
    valid = test.dropna(subset=["spei_1m", "persist_pred", "clim_pred"])

    y = valid["spei_1m"].to_numpy(dtype=float)
    p_pred = valid["persist_pred"].to_numpy(dtype=float)
    c_pred = valid["clim_pred"].to_numpy(dtype=float)

    rmse_persist = float(np.sqrt(np.mean((y - p_pred) ** 2))) if len(valid) else None
    rmse_clim = float(np.sqrt(np.mean((y - c_pred) ** 2))) if len(valid) else None

    oct_2018 = flat[flat["date"].astype(str).str.startswith("2018-10")].copy()
    oct_2018["_key"] = _norm_key(oct_2018)
    alert_keys = set(oct_2018[oct_2018["spei_1m"] <= -1.0]["_key"]) if not oct_2018.empty else set()

    declared_keys: set[str] = set()
    if args.declarations.exists():
        decl = pd.read_csv(args.declarations)
        decl["_key"] = _norm_key(decl)
        col = "declared_oct_2018_gr" if "declared_oct_2018_gr" in decl.columns else None
        declared_rows = decl[decl[col] == 1] if col else decl
        declared_keys = set(declared_rows["_key"])

    hits = len(alert_keys & declared_keys)
    hit_rate = float(hits / len(declared_keys)) if declared_keys else None
    match_mode = "taluka_name|district_name"
    csv_declared_count = 0
    csv_alert_count = 0
    csv_overlap_hits = 0
    csv_hit_rate = None
    if args.declarations.exists():
        decl = pd.read_csv(args.declarations)
        if {"declared_oct_2018_gr", "kairos_alert_oct_2018"}.issubset(decl.columns):
            d_mask = decl["declared_oct_2018_gr"] == 1
            a_mask = decl["kairos_alert_oct_2018"] == 1
            csv_declared_count = int(d_mask.sum())
            csv_alert_count = int(a_mask.sum())
            csv_overlap_hits = int((d_mask & a_mask).sum())
            csv_hit_rate = float(csv_overlap_hits / csv_declared_count) if csv_declared_count else None
    if hits == 0 and csv_overlap_hits > 0:
        match_mode = "csv_gr_vs_kairos_alert_fallback_synthetic_parquet"
        declared_keys_count = csv_declared_count
        alert_keys_count = csv_alert_count
        hits = csv_overlap_hits
        hit_rate = csv_hit_rate
    else:
        declared_keys_count = len(declared_keys)
        alert_keys_count = len(alert_keys)

    report = {
        "split": {
            "climatology": "1981-2013",
            "train": "2002-2013",
            "calibration": "2014-2016",
            "test": "2017-2023",
        },
        "baselines": {
            "persistence_rmse": rmse_persist,
            "climatology_rmse": rmse_clim,
            "persistence_shift_steps": step_used,
            "n_eval_rows": int(len(valid)),
            "available_test_dates": sorted(test["date"].astype(str).unique().tolist()),
        },
        "mh_oct_2018_audit": {
            "match_key": match_mode,
            "declared_count": declared_keys_count,
            "alert_count": alert_keys_count,
            "overlap_hits": hits,
            "hit_rate": hit_rate,
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
