"""
Part 10 latency benchmark — real 6x76 scale, 50 runs, 95th percentile check.
v_daily_avail_kl resolves from the real reservoirs_marathwada.json via
explicit legacy design-cap fallback (5% design-storage rule) for v3.1 ablation.
Run with: python scripts/benchmark_solve_latency.py
"""
import json
import time
import statistics
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from backend.milp_optimizer import DispatchProblem, solve_relief_dispatch

RESERVOIR_JSON = "data/processed/reservoirs_marathwada.json"
TALUKA_CSV = "data/processed/taluka_static_metadata.csv"
ROAD_MATRIX_CSV = "data/processed/reservoir_road_matrix.csv"

N_RUNS = 50
LATENCY_LIMIT_MS = 400.0
STRESSED_FRACTION_STANDIN = 0.3


def load_reservoirs():
    with open(RESERVOIR_JSON, "r") as f:
        data = json.load(f)
    reservoirs = data["reservoirs"]
    reservoir_ids = [r["reservoir_id"] for r in reservoirs]

    # Static design live capacity, converted from MCM to kL.
    reservoir_cap_kl = np.array([
        float(r["designed_live_storage_mcm"]) * 1e6
        for r in reservoirs
    ], dtype=float)

    if np.any(~np.isfinite(reservoir_cap_kl)) or np.any(reservoir_cap_kl <= 0):
        raise ValueError("Invalid reservoir design capacities")

    return reservoir_ids, reservoir_cap_kl


def load_talukas():
    df = pd.read_csv(TALUKA_CSV, comment="#")
    required = {"taluka_id", "population_total", "cropland_km2"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing taluka metadata columns: {sorted(missing)}")

    taluka_ids = df["taluka_id"].tolist()

    # Explicit synthetic stand-ins: these are NOT verified rural population
    # or rainfed-cropland measurements.
    rural_population_standin = df["population_total"].to_numpy(dtype=float)
    rainfed_cropland_km2_standin = df["cropland_km2"].to_numpy(dtype=float)

    if np.any(~np.isfinite(rural_population_standin)) or np.any(rural_population_standin < 0):
        raise ValueError("Invalid population stand-in values")
    if np.any(~np.isfinite(rainfed_cropland_km2_standin)) or np.any(rainfed_cropland_km2_standin < 0):
        raise ValueError("Invalid cropland stand-in values")

    return taluka_ids, rural_population_standin, rainfed_cropland_km2_standin


def load_road_matrix(reservoir_ids, taluka_ids):
    df = pd.read_csv(ROAD_MATRIX_CSV)

    required = {"reservoir_id", "taluka_id", "distance_km"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing road matrix columns: {sorted(missing)}")

    # Explicit mapping from road-matrix names to optimizer reservoir IDs.
    road_id_to_optimizer_id = {
        "jayakwadi": "RES_JAY",
        "yeldari": "RES_YEL",
        "majalgaon": "RES_MAJ",
        "manjara": "RES_MAN",
        "lower_terna": "RES_TER",
        "vishnupuri": "RES_VIS",
    }

    df["optimizer_reservoir_id"] = (
        df["reservoir_id"].astype(str).str.strip().str.lower()
        .map(road_id_to_optimizer_id)
    )

    if df["optimizer_reservoir_id"].isna().any():
        unknown = sorted(df.loc[
            df["optimizer_reservoir_id"].isna(), "reservoir_id"
        ].unique().tolist())
        raise ValueError(f"Unknown road-matrix reservoir IDs: {unknown}")

    r_index = {rid: i for i, rid in enumerate(reservoir_ids)}
    t_index = {tid: j for j, tid in enumerate(taluka_ids)}
    mat = np.full((len(reservoir_ids), len(taluka_ids)), np.nan)

    for _, row in df.iterrows():
        r = row["optimizer_reservoir_id"]
        t = row["taluka_id"]

        if r not in r_index or t not in t_index:
            continue

        if pd.isna(row["distance_km"]):
            raise ValueError(f"Missing road distance for {r}, {t}")

        i, j = r_index[r], t_index[t]
        if not np.isnan(mat[i, j]):
            raise ValueError(f"Duplicate road-matrix pair: {r}, {t}")

        mat[i, j] = float(row["distance_km"])

    if np.isnan(mat).any():
        missing_pairs = np.argwhere(np.isnan(mat))
        raise ValueError(
            f"Road matrix incomplete: {len(missing_pairs)} pairs missing"
        )

    if np.any(~np.isfinite(mat)) or np.any(mat <= 0):
        raise ValueError("Road distances must be finite and positive")

    print(f"Verified road matrix: {mat.size} / {mat.size} pairs matched.")
    return mat


def make_synthetic_probabilities(n_talukas, seed=42):
    rng = np.random.default_rng(seed)
    p_sev = np.clip(rng.uniform(0.05, 0.55, size=n_talukas), 0.0, 0.85)
    p_mod = np.clip(rng.uniform(0.10, 0.45, size=n_talukas) * (1.0 - p_sev), 0.0, 0.90)
    return p_sev, p_mod


def build_problem(reservoir_ids, reservoir_cap_kl, taluka_ids,
                   rural_population_standin, rainfed_cropland_km2_standin,
                   road_dist_km, p_sev, p_mod):
    n_t = len(taluka_ids)
    return DispatchProblem(
        reservoir_ids=reservoir_ids,
        taluka_ids=taluka_ids,
        reservoir_cap_kl=reservoir_cap_kl,
        demand_kl=np.zeros(n_t),
        road_dist_km=road_dist_km,
        fuel_rate_inr_per_km=42.0,
        p_sev_synthetic=p_sev,
        p_mod_synthetic=p_mod,
        fleet_max_trips=120,
        budget_inr=120000000.0,
        drought_risk_gate=0.35,
        v_daily_avail_kl=None,
        allow_legacy_design_cap_fallback=True,
        rural_population_standin=rural_population_standin,
        stressed_fraction_standin=np.full(n_t, STRESSED_FRACTION_STANDIN),
        rainfed_cropland_km2_standin=rainfed_cropland_km2_standin,
    )


def percentile(data, pct):
    data_sorted = sorted(data)
    k = (len(data_sorted) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(data_sorted) - 1)
    if f == c:
        return data_sorted[f]
    return data_sorted[f] + (data_sorted[c] - data_sorted[f]) * (k - f)


def run_benchmark(prob, n_runs, label):
    times_ms = []
    print(f"\n=== {label}: running {n_runs} solves ===")
    for i in range(n_runs):
        t0 = time.perf_counter()
        result = solve_relief_dispatch(prob)
        t1 = time.perf_counter()
        elapsed_ms = (t1 - t0) * 1000.0

        if result.get("success") is not True:
            raise RuntimeError(
                f"{label} run {i+1}: MILP did not report success: "
                f"{result.get('status')}"
            )

        trips = float(result.get("total_trips", 0.0))
        if trips <= 0:
            raise RuntimeError(
                f"{label} run {i+1}: zero tanker dispatch; "
                "benchmark cannot count this as a meaningful solve."
            )

        times_ms.append(elapsed_ms)
        print(f"  run {i+1:02d}: {elapsed_ms:.2f} ms | trips={trips:.0f}")

    p95 = percentile(times_ms, 95)
    over_limit = sum(1 for t in times_ms if t > LATENCY_LIMIT_MS)

    print(f"\n--- {label} summary ---")
    print(f"min:    {min(times_ms):.2f} ms")
    print(f"max:    {max(times_ms):.2f} ms")
    print(f"mean:   {statistics.mean(times_ms):.2f} ms")
    print(f"p95:    {p95:.2f} ms")
    print(f"runs over {LATENCY_LIMIT_MS}ms limit: {over_limit} / {n_runs}")
    print("PASS" if p95 < LATENCY_LIMIT_MS else "FAIL", f"— p95 {'<' if p95 < LATENCY_LIMIT_MS else '>='} {LATENCY_LIMIT_MS}ms")
    return times_ms, p95


if __name__ == "__main__":
    reservoir_ids, reservoir_cap_kl = load_reservoirs()
    taluka_ids, rural_pop, cropland = load_talukas()
    road_dist_km = load_road_matrix(reservoir_ids, taluka_ids)
    p_sev, p_mod = make_synthetic_probabilities(len(taluka_ids))

    print(f"Loaded {len(reservoir_ids)} reservoirs, {len(taluka_ids)} talukas.")
    print(f"Road matrix shape: {road_dist_km.shape} (expect {len(reservoir_ids)} x {len(taluka_ids)})")

    prob = build_problem(
        reservoir_ids, reservoir_cap_kl, taluka_ids,
        rural_pop, cropland, road_dist_km, p_sev, p_mod,
    )

    times_pruned, p95_pruned = run_benchmark(prob, N_RUNS, "PRUNED (drought-gate + haul filter)")

    prob_unpruned = DispatchProblem(
        reservoir_ids=reservoir_ids,
        taluka_ids=taluka_ids,
        reservoir_cap_kl=reservoir_cap_kl,
        demand_kl=np.zeros(len(taluka_ids)),
        road_dist_km=road_dist_km,
        fuel_rate_inr_per_km=42.0,
        p_sev_synthetic=np.full(len(taluka_ids), 0.9),
        p_mod_synthetic=np.full(len(taluka_ids), 0.9),
        fleet_max_trips=120,
        budget_inr=120000000.0,
        drought_risk_gate=0.0,
        v_daily_avail_kl=None,
        allow_legacy_design_cap_fallback=True,
        rural_population_standin=rural_pop,
        stressed_fraction_standin=np.full(len(taluka_ids), STRESSED_FRACTION_STANDIN),
        rainfed_cropland_km2_standin=cropland,
    )

    times_unpruned, p95_unpruned = run_benchmark(prob_unpruned, N_RUNS, "UNPRUNED (all pairs eligible)")

    print("\n=== FINAL COMPARISON ===")
    print(f"Pruned   p95: {p95_pruned:.2f} ms")
    print(f"Unpruned p95: {p95_unpruned:.2f} ms")
