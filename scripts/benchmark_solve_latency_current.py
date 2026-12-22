"""
Controlled 50-run MILP latency benchmark using verified current reservoir storage.

Compares the production drought gate (0.35) with gate disabled (0.0).
All other inputs are identical between configurations.

Population/cropland and drought probabilities are explicitly synthetic/provisional.
This benchmark requires a fresh, fully accepted current-storage snapshot.

Run:
    python scripts/benchmark_solve_latency_current.py
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")

from backend.milp_optimizer import (
    DispatchProblem,
    make_synthetic_drought_probs,
    solve_relief_dispatch,
    verify_hard_constraints,
)
from backend.reservoir_storage_pipeline import load_verified_current_live_storage


ROOT = Path(".")
RESERVOIR_JSON = ROOT / "data/processed/reservoirs_marathwada.json"
CURRENT_STORAGE_JSON = ROOT / "data/processed/reservoir_storage_current.json"
TALUKA_CSV = ROOT / "data/processed/taluka_static_metadata.csv"
ROAD_MATRIX_CSV = ROOT / "data/processed/reservoir_road_matrix_v1_standin.csv"

N_RUNS = 50
LATENCY_LIMIT_MS = 400.0
RANDOM_SEED = 42
STRESSED_FRACTION_STANDIN = 0.3


def load_inputs():
    with RESERVOIR_JSON.open("r", encoding="utf-8") as handle:
        catalog = json.load(handle)

    reservoirs = catalog["reservoirs"]
    reservoir_ids = [item["reservoir_id"] for item in reservoirs]
    design_live_storage = {
        item["reservoir_id"]: float(item["designed_live_storage_mcm"])
        for item in reservoirs
    }

    current_live_storage, storage_diagnostics = (
        load_verified_current_live_storage(
            catalog_path=str(RESERVOIR_JSON),
            snapshot_path=str(CURRENT_STORAGE_JSON),
        )
    )

    # Do not benchmark against missing, stale, or partially verified storage.
    if storage_diagnostics.get("accepted_count") != len(reservoir_ids):
        raise RuntimeError(
            "Benchmark requires verified current storage for every catalog "
            f"reservoir. Diagnostics: {storage_diagnostics}"
        )
    if storage_diagnostics.get("missing_reservoir_ids"):
        raise RuntimeError(
            f"Missing current storage: {storage_diagnostics['missing_reservoir_ids']}"
        )
    if any(rid not in current_live_storage for rid in reservoir_ids):
        raise RuntimeError("Verified storage map does not cover the reservoir catalog.")

    taluka_df = pd.read_csv(TALUKA_CSV, comment="#")
    taluka_ids = taluka_df["taluka_id"].tolist()

    # These are provisional proxies, not verified rural population/rainfed area.
    population_proxy = pd.to_numeric(
        taluka_df["population_total"], errors="raise"
    ).to_numpy(dtype=float)
    cropland_proxy = pd.to_numeric(
        taluka_df["cropland_km2"], errors="raise"
    ).to_numpy(dtype=float)

    if not np.all(np.isfinite(population_proxy)) or np.any(population_proxy <= 0):
        raise ValueError("Invalid population_total proxy values.")
    if not np.all(np.isfinite(cropland_proxy)) or np.any(cropland_proxy <= 0):
        raise ValueError("Invalid cropland_km2 proxy values.")

    road_df = pd.read_csv(ROAD_MATRIX_CSV)
    reservoir_index = {rid: i for i, rid in enumerate(reservoir_ids)}
    taluka_index = {tid: j for j, tid in enumerate(taluka_ids)}
    road_dist_km = np.full((len(reservoir_ids), len(taluka_ids)), np.nan)

    for _, row in road_df.iterrows():
        rid = row["reservoir_id"]
        tid = row["taluka_id"]
        distance = row["road_distance_km"]
        if rid in reservoir_index and tid in taluka_index and pd.notna(distance):
            road_dist_km[reservoir_index[rid], taluka_index[tid]] = float(distance)

    # Match the production builder's missing-route treatment.
    road_dist_km = np.where(np.isnan(road_dist_km), 500.0, road_dist_km)

    if road_dist_km.shape != (len(reservoir_ids), len(taluka_ids)):
        raise ValueError(f"Unexpected road matrix shape: {road_dist_km.shape}")

    p_sev, p_mod, provenance = make_synthetic_drought_probs(
        taluka_ids, seed=RANDOM_SEED
    )

    reservoir_cap_kl_placeholder = np.full(len(reservoir_ids), 1_000_000.0)

    problem = DispatchProblem(
        reservoir_ids=reservoir_ids,
        taluka_ids=taluka_ids,
        reservoir_cap_kl=reservoir_cap_kl_placeholder,
        demand_kl=np.zeros(len(taluka_ids)),
        road_dist_km=road_dist_km,
        fuel_rate_inr_per_km=42.0,
        p_sev_synthetic=p_sev,
        p_mod_synthetic=p_mod,
        fleet_max_trips=120,
        budget_inr=120_000_000.0,
        drought_risk_gate=0.35,
        v_daily_avail_kl=None,
        current_live_storage_mcm=np.asarray(
            [current_live_storage[rid] for rid in reservoir_ids],
            dtype=float,
        ),
        reservoir_design_storage_mcm=np.asarray(
            [design_live_storage[rid] for rid in reservoir_ids],
            dtype=float,
        ),
        min_reserve_mcm=0.0,
        allow_legacy_design_cap_fallback=False,
        rural_population_standin=population_proxy,
        stressed_fraction_standin=np.full(
            len(taluka_ids), STRESSED_FRACTION_STANDIN
        ),
        rainfed_cropland_km2_standin=cropland_proxy,
        provenance=provenance,
    )

    return problem, storage_diagnostics


def percentile(values, pct):
    ordered = sorted(values)
    position = (len(ordered) - 1) * pct / 100.0
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def validate_solution(problem, solution, label):
    if not solution.get("success", False):
        raise RuntimeError(
            f"{label} solver did not report success; "
            f"status={solution.get('status')}"
        )

    checks = verify_hard_constraints(problem, solution)
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(f"{label} failed hard constraints: {failed}")

    trips = float(solution["total_trips"])
    if trips <= 0:
        raise RuntimeError(
            f"{label} produced zero tanker trips; refusing to report "
            "a zero-dispatch latency benchmark."
        )

    return checks


def run_configuration(problem, label):
    eligible_count = int(
        np.count_nonzero(problem.p_mod_synthetic >= problem.drought_risk_gate)
    )

    if eligible_count == 0:
        raise RuntimeError(f"{label} has no talukas eligible under its drought gate.")

    # Warm up outside the measured sample.
    warmup_solution = solve_relief_dispatch(problem)
    validate_solution(problem, warmup_solution, f"{label} warm-up")

    times_ms = []
    last_solution = warmup_solution

    for _ in range(N_RUNS):
        start = time.perf_counter()
        solution = solve_relief_dispatch(problem)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        validate_solution(problem, solution, label)
        times_ms.append(elapsed_ms)
        last_solution = solution

    p95 = percentile(times_ms, 95)
    over_limit = sum(value > LATENCY_LIMIT_MS for value in times_ms)

    result = {
        "configuration": label,
        "drought_risk_gate": float(problem.drought_risk_gate),
        "eligible_talukas": eligible_count,
        "runs": N_RUNS,
        "min_ms": min(times_ms),
        "median_ms": statistics.median(times_ms),
        "mean_ms": statistics.mean(times_ms),
        "p95_ms": p95,
        "max_ms": max(times_ms),
        "runs_over_400ms": over_limit,
        "total_trips": float(last_solution["total_trips"]),
        "total_fodder_lakhs": float(last_solution["total_fodder_lakhs"]),
        "hard_constraints_passed": True,
        "latency_target_passed": p95 < LATENCY_LIMIT_MS,
    }

    return result


def main():
    problem, storage_diagnostics = load_inputs()

    availability_kl = problem.resolved_v_daily_avail_kl()
    demand_kl = problem.resolved_demand_kl()

    print("===== BENCHMARK INPUT VALIDATION =====")
    print(f"Reservoirs: {len(problem.reservoir_ids)}")
    print(f"Talukas: {len(problem.taluka_ids)}")
    print(f"Road matrix: {problem.road_dist_km.shape}")
    print(f"Verified storage diagnostics: {json.dumps(storage_diagnostics)}")
    print(f"Usable daily storage: {availability_kl.sum():,.2f} kL")
    print(f"Derived stand-in demand: {demand_kl.sum():,.2f} kL")
    print(f"Synthetic probability seed: {RANDOM_SEED}")
    print(f"Provenance: {problem.provenance}")

    if availability_kl.sum() <= 0:
        raise RuntimeError("No usable current-storage availability; benchmark stopped.")
    if demand_kl.sum() <= 0:
        raise RuntimeError("Derived demand is zero; benchmark stopped.")

    # The only changed input is the drought-risk gate.
    pruned_problem = replace(problem, drought_risk_gate=0.35)
    unpruned_problem = replace(problem, drought_risk_gate=0.0)

    pruned_eligible = int(
        np.count_nonzero(
            pruned_problem.p_mod_synthetic >= pruned_problem.drought_risk_gate
        )
    )
    if pruned_eligible == 0:
        raise RuntimeError(
            "Seeded synthetic probabilities produce no eligible talukas at "
            "the production gate of 0.35. No benchmark was run."
        )

    print("\n===== CONTROLLED COMPARISON =====")
    print("Same storage, demand, roads, fleet, budget, and synthetic probabilities.")
    print("Only drought_risk_gate changes: 0.35 versus 0.0.")
    print(f"PRUNED eligible talukas: {pruned_eligible}/{len(problem.taluka_ids)}")
    print(f"UNPRUNED eligible talukas: {len(problem.taluka_ids)}/{len(problem.taluka_ids)}")

    results = [
        run_configuration(pruned_problem, "PRUNED"),
        run_configuration(unpruned_problem, "UNPRUNED"),
    ]

    print("\n===== 50-RUN BENCHMARK RESULTS =====")
    print(json.dumps(results, indent=2))

    print("\n===== ACCEPTANCE =====")
    for result in results:
        outcome = "PASS" if result["latency_target_passed"] else "FAIL"
        print(
            f"{result['configuration']}: {outcome} — "
            f"p95 {result['p95_ms']:.2f} ms "
            f"(target < {LATENCY_LIMIT_MS:.0f} ms), "
            f"trips={result['total_trips']:.0f}, "
            f"hard constraints passed"
        )

    overall_pass = all(item["latency_target_passed"] for item in results)
    print(f"\nOVERALL LATENCY TARGET: {'PASS' if overall_pass else 'FAIL'}")


if __name__ == "__main__":
    main()
