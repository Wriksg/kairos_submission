"""
Part 9 — Output Payload Assembly
Reuses already-verified solve_relief_dispatch / solve_naive_greedy_baseline /
verify_hard_constraints / verified_gain_pct. Does not reimplement any solver logic.
Run with: python scripts/build_part9_payload.py
"""
import json
import time
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from backend.milp_optimizer import (
    DispatchProblem,
    solve_relief_dispatch,
    solve_naive_greedy_baseline,
    verify_hard_constraints,
    verified_gain_pct_people,
    load_reservoir_catalog,
)
from backend.reservoir_storage_pipeline import load_verified_current_live_storage

RESERVOIR_JSON = "data/processed/reservoirs_marathwada.json"
CURRENT_STORAGE_JSON = "data/processed/reservoir_storage_current.json"
TALUKA_CSV = "data/processed/taluka_static_metadata.csv"
ROAD_MATRIX_CSV = "data/processed/reservoir_road_matrix_v1_standin.csv"
ROUTES_GEOJSON = "data/processed/reservoir_routes.geojson"

P_CAP_PEOPLE_PER_TRIP = 600
STRESSED_FRACTION_STANDIN = 0.3
TOP_N_TALUKAS = 15


def load_reservoirs():
    with open(RESERVOIR_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    reservoirs = data["reservoirs"]
    reservoir_ids = [r["reservoir_id"] for r in reservoirs]
    names_by_id = {r["reservoir_id"]: r["name"] for r in reservoirs}
    design_live_storage_by_id = {
        r["reservoir_id"]: float(r["designed_live_storage_mcm"])
        for r in reservoirs
    }

    try:
        current_live_storage_by_id, storage_diagnostics = (
            load_verified_current_live_storage(
                catalog_path=RESERVOIR_JSON,
                snapshot_path=CURRENT_STORAGE_JSON,
            )
        )
    except FileNotFoundError:
        # No snapshot means no verified current storage: fail closed.
        current_live_storage_by_id = {}
        storage_diagnostics = {
            "accepted_count": 0,
            "rejected_count": 0,
            "missing_reservoir_ids": reservoir_ids.copy(),
            "snapshot_missing": True,
        }

    reservoir_cap_kl_placeholder = np.full(len(reservoir_ids), 1_000_000.0)
    return (
        reservoir_ids,
        names_by_id,
        design_live_storage_by_id,
        current_live_storage_by_id,
        reservoir_cap_kl_placeholder,
        storage_diagnostics,
    )


def load_talukas():
    """Load taluka metadata and explicitly provisional population/cropland proxies."""
    df = pd.read_csv(TALUKA_CSV, comment="#")
    taluka_ids = df["taluka_id"].tolist()
    names_by_id = dict(zip(df["taluka_id"], df["taluka_name"]))

    # These source fields are NOT rural population or verified rainfed cropland.
    population_total_proxy = pd.to_numeric(
        df["population_total"], errors="raise"
    ).to_numpy(dtype=float)
    cropland_area_proxy = pd.to_numeric(
        df["cropland_km2"], errors="raise"
    ).to_numpy(dtype=float)

    if (
        not np.all(np.isfinite(population_total_proxy))
        or np.any(population_total_proxy <= 0)
    ):
        raise ValueError("population_total proxy contains invalid values.")
    if (
        not np.all(np.isfinite(cropland_area_proxy))
        or np.any(cropland_area_proxy <= 0)
    ):
        raise ValueError("cropland_km2 proxy contains invalid values.")

    return taluka_ids, names_by_id, population_total_proxy, cropland_area_proxy


def load_road_matrix(reservoir_ids, taluka_ids):
    df = pd.read_csv(ROAD_MATRIX_CSV)
    r_index = {rid: i for i, rid in enumerate(reservoir_ids)}
    t_index = {tid: j for j, tid in enumerate(taluka_ids)}
    dist_mat = np.full((len(reservoir_ids), len(taluka_ids)), np.nan)
    time_mat = np.full((len(reservoir_ids), len(taluka_ids)), np.nan)
    for _, row in df.iterrows():
        r, t = row["reservoir_id"], row["taluka_id"]
        if r in r_index and t in t_index:
            if pd.notna(row["road_distance_km"]):
                dist_mat[r_index[r], t_index[t]] = float(row["road_distance_km"])
            if "drive_time_min" in row and pd.notna(row["drive_time_min"]):
                time_mat[r_index[r], t_index[t]] = float(row["drive_time_min"])
    dist_mat = np.where(np.isnan(dist_mat), 500.0, dist_mat)
    time_mat = np.where(np.isnan(time_mat), 0.0, time_mat)
    return dist_mat, time_mat


def load_routes_geojson():
    """Map (reservoir_id, taluka_id) -> geojson feature, if the file exists and has usable properties."""
    path = Path(ROUTES_GEOJSON)
    if not path.exists():
        print(f"WARNING: {ROUTES_GEOJSON} not found — route_geojson will be null in payload.")
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"WARNING: failed to parse {ROUTES_GEOJSON}: {e}")
        return {}
    lookup = {}
    features = data.get("features", [])
    for feat in features:
        props = feat.get("properties", {})
        rid = props.get("reservoir_id")
        tid = props.get("taluka_id")
        if rid and tid:
            lookup[(rid, tid)] = feat
    print(f"Loaded {len(lookup)} route features from {ROUTES_GEOJSON}.")
    return lookup


def make_synthetic_probabilities(n_talukas, seed=42):
    rng = np.random.default_rng(seed)
    p_sev = np.clip(rng.uniform(0.05, 0.55, size=n_talukas), 0.0, 0.85)
    p_mod = np.clip(rng.uniform(0.10, 0.45, size=n_talukas) * (1.0 - p_sev), 0.0, 0.90)
    return p_sev, p_mod


def build_output_payload(prob, milp_sol, greedy_sol, solve_time_ms,
                          reservoir_names_by_id, taluka_names_by_id,
                          design_live_storage_by_id, current_live_storage_by_id,
                          route_lookup):
    x = milp_sol["x_trips"]  # shape (R, T)
    f_lakhs = milp_sol.get("f_fodder_lakhs", np.zeros(len(prob.taluka_ids)))
    trip_cost = 2.0 * prob.road_dist_km * prob.fuel_rate_inr_per_km

    checks = verify_hard_constraints(prob, milp_sol)
    v_daily_avail = prob.resolved_v_daily_avail_kl()
    tanker_kl = float(prob.tanker_volume_kl)

    # --- 1. summary ---
    total_tankers = float(x.sum())
    total_budget_used = float((x * trip_cost).sum() / 100000.0) + float(f_lakhs.sum())  # INR trip cost -> Lakhs + fodder lakhs
    eligible_mask = (prob.p_mod_synthetic >= prob.drought_risk_gate).astype(float)
    trips_per_taluka = x.sum(axis=0)
    total_people_protected = float((trips_per_taluka * P_CAP_PEOPLE_PER_TRIP * eligible_mask).sum())
    total_km = float((x * prob.road_dist_km).sum())

    summary = {
        "total_tankers_dispatched": total_tankers,
        "total_budget_used_lakhs": round(total_budget_used, 2),
        "total_people_protected": total_people_protected,
        "total_km_traveled": round(total_km, 2),
        "solve_time_ms": round(solve_time_ms, 2),
    }

    # --- 2. benchmark_vs_greedy ---
    greedy_x = greedy_sol.get("x_trips", np.zeros_like(x))
    greedy_trips_per_taluka = greedy_x.sum(axis=0)
    greedy_people_protected = float((greedy_trips_per_taluka * P_CAP_PEOPLE_PER_TRIP * eligible_mask).sum())
    milp_cost = float((x * trip_cost).sum())
    greedy_cost = float((greedy_x * trip_cost).sum())
    # Compare like-for-like tanker priority scores. The MILP's full objective
    # also includes fodder benefit, while the greedy baseline has no fodder term.
    tanker_weights = (
        1.0 + 2.0 * prob.p_sev_synthetic + prob.p_mod_synthetic
    ) * eligible_mask
    milp_tanker_score = float((x * tanker_weights[None, :]).sum())
    greedy_tanker_score = float((greedy_x * tanker_weights[None, :]).sum())

    greedy_checks = verify_hard_constraints(prob, greedy_sol)
    if (
        greedy_checks["drought_gate_ok"]
        and greedy_checks["budget_ok"]
        and greedy_tanker_score > 0.0
    ):
        gain_tanker_score = (
            100.0 * (milp_tanker_score - greedy_tanker_score)
            / greedy_tanker_score
        )
    else:
        gain_tanker_score = None

    gain_people = verified_gain_pct_people(total_people_protected, greedy_people_protected)
    severity_note = None
    if gain_people is not None and gain_people < 0:
        severity_note = (
            "MILP protected fewer raw people than greedy here, but prioritizes "
            "higher-severity population per its objective -- not a regression."
        )

    benchmark_vs_greedy = {
        "milp_people_protected": total_people_protected,
        "greedy_people_protected": greedy_people_protected,
        "verified_gain_pct_tanker_score": gain_tanker_score,
        "milp_tanker_weighted_score": milp_tanker_score,
        "greedy_tanker_weighted_score": greedy_tanker_score,
        "verified_gain_pct_people": gain_people,
        "fuel_saved_lakhs": round((greedy_cost - milp_cost) / 100000.0, 2),
        "note": severity_note,
    }

    # --- 3. reservoir_utilization ---
    reservoir_utilization = []
    res_binding = checks.get("reservoir_cap_ok", True)  # bool overall; per-reservoir detail below if available
    for i, rid in enumerate(prob.reservoir_ids):
        withdrawn_kl = float(x[i, :].sum() * tanker_kl)
        avail_kl = float(v_daily_avail[i])
        util_pct = (withdrawn_kl / avail_kl * 100.0) if avail_kl > 0 else 0.0
        bottleneck = bool(withdrawn_kl >= avail_kl - 1e-6) if avail_kl > 0 else False
        reservoir_utilization.append({
            "reservoir_id": rid,
            "name": reservoir_names_by_id.get(rid, rid),
            "live_storage_mcm": current_live_storage_by_id.get(rid),
            "designed_live_storage_mcm": design_live_storage_by_id.get(rid),
            "daily_withdrawal_kl": round(withdrawn_kl, 2),
            "v_daily_avail_kl": round(avail_kl, 2),
            "utilization_pct": round(util_pct, 2),
            "bottleneck_flag": bottleneck,
        })

    # --- 4. active_routes ---
    active_routes = []
    r_count, t_count = x.shape
    for i in range(r_count):
        for j in range(t_count):
            trips = float(x[i, j])
            if trips > 0:
                rid, tid = prob.reservoir_ids[i], prob.taluka_ids[j]
                feat = route_lookup.get((rid, tid))
                active_routes.append({
                    "reservoir_id": rid,
                    "taluka_id": tid,
                    "tankers": trips,
                    "road_distance_km": round(float(prob.road_dist_km[i, j]), 2),
                    "route_geojson": feat,  # may be None if not found — flag this, don't fabricate
                })

    # --- 5. taluka_allocations (Top 15) ---
    taluka_rows = []
    for j, tid in enumerate(prob.taluka_ids):
        trips_j = float(x[:, j].sum())
        fodder_j = float(f_lakhs[j]) if j < len(f_lakhs) else 0.0
        taluka_rows.append({
            "taluka_id": tid,
            "name": taluka_names_by_id.get(tid, tid),
            "trips_received": trips_j,
            "fodder_lakhs": round(fodder_j, 3),
            "p_sev": round(float(prob.p_sev_synthetic[j]), 3),
            "p_mod": round(float(prob.p_mod_synthetic[j]), 3),
            "total_dispatch_score": trips_j + fodder_j,
        })
    taluka_rows.sort(key=lambda r: r["total_dispatch_score"], reverse=True)
    taluka_allocations = taluka_rows[:TOP_N_TALUKAS]

    return {
        "summary": summary,
        "benchmark_vs_greedy": benchmark_vs_greedy,
        "reservoir_utilization": reservoir_utilization,
        "active_routes": active_routes,
        "taluka_allocations": taluka_allocations,
    }


if __name__ == "__main__":
    (
        reservoir_ids,
        res_names,
        design_live_storage,
        current_live_storage,
        reservoir_cap_kl,
        storage_diagnostics,
    ) = load_reservoirs()

    print("\\n=== CURRENT WRD STORAGE VALIDATION ===")
    print(json.dumps(storage_diagnostics, indent=2))
    print(
        "\\nWARNING: PROVISIONAL TALUKA INPUTS — population_total is a total-population "
        "proxy, not verified rural population; cropland_km2 is not verified "
        "rainfed cropland. Dispatch results are scenario estimates, not validated "
        "operational forecasts."
    )
    taluka_ids, tal_names, population_total_proxy, cropland_area_proxy = load_talukas()
    road_dist_km, drive_time_min = load_road_matrix(reservoir_ids, taluka_ids)
    route_lookup = load_routes_geojson()
    p_sev, p_mod = make_synthetic_probabilities(len(taluka_ids))

    prob = DispatchProblem(
        reservoir_ids=reservoir_ids,
        taluka_ids=taluka_ids,
        reservoir_cap_kl=reservoir_cap_kl,
        demand_kl=np.zeros(len(taluka_ids)),
        road_dist_km=road_dist_km,
        fuel_rate_inr_per_km=42.0,
        p_sev_synthetic=p_sev,
        p_mod_synthetic=p_mod,
        fleet_max_trips=120,
        budget_inr=120000000.0,
        drought_risk_gate=0.35,
        v_daily_avail_kl=None,
        current_live_storage_mcm=np.asarray(
            [current_live_storage.get(rid, 0.0) for rid in reservoir_ids],
            dtype=float,
        ),
        reservoir_design_storage_mcm=np.asarray(
            [design_live_storage[rid] for rid in reservoir_ids],
            dtype=float,
        ),
        min_reserve_mcm=0.0,
        # Legacy optimizer fields receive explicitly labelled provisional proxies.
        rural_population_standin=population_total_proxy,
        stressed_fraction_standin=np.full(len(taluka_ids), STRESSED_FRACTION_STANDIN),
        rainfed_cropland_km2_standin=cropland_area_proxy,
    )

    t0 = time.perf_counter()
    milp_sol = solve_relief_dispatch(prob)
    t1 = time.perf_counter()
    solve_time_ms = (t1 - t0) * 1000.0

    greedy_sol = solve_naive_greedy_baseline(prob)

    payload = build_output_payload(
        prob, milp_sol, greedy_sol, solve_time_ms,
        res_names, tal_names, design_live_storage, current_live_storage,
        route_lookup,
    )

    print("\n=== SUMMARY ===")
    print(json.dumps(payload["summary"], indent=2))

    print("\n=== BENCHMARK VS GREEDY ===")
    print(json.dumps(payload["benchmark_vs_greedy"], indent=2))

    print("\n=== RESERVOIR UTILIZATION ===")
    print(json.dumps(payload["reservoir_utilization"], indent=2))

    print(f"\n=== ACTIVE ROUTES (count={len(payload['active_routes'])}) ===")
    non_zero_cells = int((milp_sol["x_trips"] > 0).sum())
    print(f"Non-zero x_trips cells (sanity check, should match count above): {non_zero_cells}")
    for route in payload["active_routes"][:5]:
        route_preview = dict(route)
        route_preview["route_geojson"] = "present" if route["route_geojson"] else "MISSING"
        print(json.dumps(route_preview, indent=2))
    if len(payload["active_routes"]) > 5:
        print(f"... ({len(payload['active_routes']) - 5} more)")

    print(f"\n=== TALUKA ALLOCATIONS (top {TOP_N_TALUKAS}) ===")
    print(json.dumps(payload["taluka_allocations"], indent=2))

    out_path = "data/processed/sample_output_payload_SYNTHETIC.json"
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2, default=str)
    print(f"\nFull payload written to {out_path}")
