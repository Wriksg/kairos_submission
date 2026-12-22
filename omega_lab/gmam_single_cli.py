"""
Single-point JSON stdout CLI wrapper for the validated CasADi 3.8.2 gMAM solver
(`omega_lab/03_casadi_gmam_instantons.py`; z-scaled config: M=25, max_iter=500,
sigma1=0.03426, sigma2=0.02284).

SCOPE: Retrospective collapse-severity/attribution ONLY — NOT an early-warning
system. Direct IPOPT bypass testing confirmed that V_j coincides with or lags
the SMA collapse threshold signal rather than leading it.

The `ALREADY_COLLAPSED` shortcut is fixed as default production behavior and
is not bypassable through this CLI.
"""
import argparse
import contextlib
import importlib.util
import json
import os
import sys
from pathlib import Path

ALLOWED_STATUSES = {
    "Solve_Succeeded",
    "Solved_To_Acceptable_Level",
    "ALREADY_COLLAPSED",
}


def main():
    parser = argparse.ArgumentParser(
        description="Retrospective single-dekad gMAM severity-attribution CLI (JSON stdout)."
    )
    parser.add_argument("--taluka", required=True, help="Canonical Taluka ID, e.g. MH_LAT_06")
    parser.add_argument("--dekad", required=True, type=int, help="Dekad of year (1..36)")
    parser.add_argument("--year", required=True, type=int, help="Calendar year")
    args = parser.parse_args()

    if not (1 <= args.dekad <= 36):
        print(f"ERROR: dekad must be in 1..36, got {args.dekad}", file=sys.stderr)
        sys.exit(2)

    repo_root = Path(__file__).resolve().parent.parent
    os.chdir(repo_root)
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    # Redirect any import/library prints (e.g. JAX/CasADi) to stderr so stdout
    # contains strictly one JSON object line.
    with contextlib.redirect_stdout(sys.stderr):
        import numpy as np
        import pandas as pd

        spec_g = importlib.util.spec_from_file_location(
            "gmam_validated", repo_root / "omega_lab" / "03_casadi_gmam_instantons.py"
        )
        gmam = importlib.util.module_from_spec(spec_g)
        spec_g.loader.exec_module(gmam)

        with open("data/physics/taluka_soil_params_76_real.json", "r", encoding="utf-8") as f:
            p_all = json.load(f)["talukas"]
        if args.taluka not in p_all:
            raise KeyError(f"Unknown taluka_id: {args.taluka}")
        with open("data/physics/discovered_symbolic_law.json", "r", encoding="utf-8") as f:
            law = json.load(f)

        df = (
            pd.read_parquet("data/real/kairos_raw_dekadal.parquet")
            .sort_values(["taluka_id", "year", "dekad_of_year"])
            .reset_index(drop=True)
        )
        df["vpd_bg"] = np.maximum(
            0.0,
            gmam.ude._es_np(df["tmean_c"].to_numpy()) - gmam.ude._es_np(df["td_c"].to_numpy()),
        )
        df["ndvi_fill"] = df.groupby("taluka_id")["ndvi_cropland"].ffill(limit=2)
        b02_13 = df[(df["year"] >= 2002) & (df["year"] <= 2013)]
        for nm, agg in [("nd_min", "min"), ("nd_max", "max"), ("nd_med", "median")]:
            df = df.merge(
                b02_13.groupby(["taluka_id", "dekad_of_year"])["ndvi_fill"].agg(agg).rename(nm),
                on=["taluka_id", "dekad_of_year"],
                how="left",
            )
        df["ndvi_fill"] = df["ndvi_fill"].fillna(df["nd_med"]).fillna(0.40)
        span = (df["nd_max"] - df["nd_min"]).replace(0.0, 1.0).fillna(1.0)
        df["vci_causal"] = np.clip(
            100.0 * (df["ndvi_fill"] - df["nd_min"].fillna(0.15)) / span, 0.0, 100.0
        )

        b81_13 = df[(df["year"] >= 1981) & (df["year"] <= 2013)]
        sm_mu = b81_13.groupby(["taluka_id", "dekad_of_year"])["sm_rz_m3m3"].mean()
        sm_sig = b81_13.groupby(["taluka_id", "dekad_of_year"])["sm_rz_m3m3"].std().clip(lower=0.01)

        match = df[
            (df["taluka_id"] == args.taluka)
            & (df["year"] == args.year)
            & (df["dekad_of_year"] == args.dekad)
        ]
        if len(match) != 1:
            raise ValueError(
                f"Expected 1 row for ({args.taluka}, {args.year}, d{args.dekad}), found {len(match)}"
            )
        row = match.iloc[0]

        mu = float(sm_mu.loc[(args.taluka, args.dekad)])
        sg = float(sm_sig.loc[(args.taluka, args.dekad)])
        th_col = max(0.06, mu - 1.5 * sg)
        sm_obs = float(row["sm_rz_m3m3"])
        u_force = (
            float(row["rain_mm"]),
            float(row["pet_mm"]),
            float(row["tmean_c"]),
            float(row["vpd_bg"]),
            float(row["vci_causal"]),
        )
        sigma2 = float(law["soft_clamp_spec"]["train_rmse_clamped"])
        sigma1 = 1.5 * sigma2

        # Default production behavior: ALREADY_COLLAPSED shortcut remains active.
        res = gmam.solve_gmam_dekad(sm_obs, th_col, p_all[args.taluka], u_force, law, sigma1, sigma2)

    status = str(res["status"])
    if status not in ALLOWED_STATUSES:
        print(f"ERROR: unexpected solver status {status!r}", file=sys.stderr)
        sys.exit(3)

    payload = {
        "taluka_id": args.taluka,
        "dekad": int(args.dekad),
        "year": int(args.year),
        "v": float(res["V"]),
        "iterations": int(res["iters"]),
        "status": status,
    }
    sys.stdout.write(json.dumps(payload, separators=(",", ":")) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
