"""
Part 9 follow-up: test whether gating the greedy baseline by drought_risk_gate
produces a real (non-null) verified_gain_pct, without touching production code.
Run with: python scripts/check_gated_greedy.py
"""
import sys
import numpy as np
import pandas as pd
import json

sys.path.insert(0, ".")
from backend.milp_optimizer import DispatchProblem, solve_relief_dispatch

RESERVOIR_JSON = "data/processed/reservoirs_marathwada.json"
TALUKA_CSV = "data/processed/taluka_static_metadata.csv"
ROAD_MATRIX_CSV = "data/processed/reservoir_road_matrix_v1_standin.csv"

P_CAP_PEOPLE_PER_TRIP = 600
STRESSED_FRACTION_STANDIN = 0.3


def load_reservoirs():
    with open(RESERVOIR_JSON, "r") as f:
        data = json.load(f)
    reservoirs = data["reservoirs"]
    reservoir_ids = [r["reservoir_id"] for r in reservoirs]
    reservoir_cap_kl_placeholder = np.full(len(reservoir_ids), 1_000_000.0)
    return reservoir_ids, reservoir_cap_kl_placeholder


def load_talukas():
    df = pd.read_csv(TALUKA_CSV, comment="#")
    taluka_ids = df["taluka_id"].tolist()
    rural_population_standin = df["rural_population_STANDIN"].to_numpy(dtype=float)
    rainfed_cropland_km2_standin = df["rainfed_cropland_km2_STANDIN"].to_numpy(dtype=float)
    return taluka_ids, rural_population_standin, rainfed_cropland_km2_standin


def load_road_matrix(reservoir_ids, taluka_ids):
    df = pd.read_csv(ROAD_MATRIX_CSV)
    r_index = {rid: i for i, rid in enumerate(reservoir_ids)}
    t_index = {tid: j for j, tid in enumerate(taluka_ids)}
    mat = np.full((len(reservoir_ids), len(taluka_ids)), np.nan)
    for _, row in df.iterrows():
        r, t = row["reservoir_id"], row["taluka_id"]
        if r in r_index and t in t_index and pd.notna(row["road_distance_km"]):
            mat[r_index[r], t_index[t]] = float(row["road_distance_km"])
    return np.where(np.isnan(mat), 500.0, mat)


def make_synthetic_probabilities(n_talukas, seed=42):
    rng = np.random.default_rng(seed)
    p_sev = np.clip(rng.uniform(0.05, 0.55, size=n_talukas), 0.0, 0.85)
    p_mod = np.clip(rng.uniform(0.10, 0.45, size=n_talukas) * (1.0 - p_sev), 0.0, 0.90)
    return p_sev, p_mod


def gated_greedy_baseline(prob):
    """
    Mirrors playbook Part 7 behavior: ranks by raw population, assigns each
    eligible taluka to its NEAREST reservoir regardless of that reservoir's
    remaining capacity relative to others, allocates budget greedily --
    but respects the same hard drought_risk_gate eligibility as the MILP,
    since the playbook frames that gate as an operational rule, not an
    MILP-specific optimization choice.
    """
    r_count, t_count = prob.road_dist_km.shape
    x = np.zeros((r_count, t_count))
    trip_cost = 2.0 * prob.road_dist_km * prob.fuel_rate_inr_per_km
    eligible_mask = (prob.p_mod_synthetic >= prob.drought_risk_gate)

    v_daily_avail = prob.resolved_v_daily_avail_kl()
    demand_kl = prob.resolved_demand_kl()
    tanker_kl = float(prob.tanker_volume_kl)

    rem_res_kl = v_daily_avail.copy()
    rem_fleet = float(prob.fleet_max_trips)
    rem_budget = float(prob.budget_inr)
    rem_demand_kl = demand_kl.copy()

    # Rank eligible talukas by raw population (descending) -- greedy ignores severity
    pop = prob.rural_population_standin if prob.rural_population_standin is not None else np.ones(t_count)
    eligible_talukas = [j for j in range(t_count) if eligible_mask[j]]
    eligible_talukas.sort(key=lambda j: pop[j], reverse=True)

    for j in eligible_talukas:
        # nearest reservoir, regardless of its remaining capacity vs others
        nearest_r = int(np.argmin(prob.road_dist_km[:, j]))
        cost_per_trip = trip_cost[nearest_r, j]
        if cost_per_trip <= 0:
            continue
        max_trips_by_res = np.floor(rem_res_kl[nearest_r] / tanker_kl) if tanker_kl > 0 else 0
        max_trips_by_demand = np.floor(rem_demand_kl[j] / tanker_kl) if tanker_kl > 0 else 0
        max_trips_by_budget = np.floor(rem_budget / cost_per_trip) if cost_per_trip > 0 else 0
        trips = max(0, min(rem_fleet, max_trips_by_res, max_trips_by_demand, max_trips_by_budget))
        if trips > 0:
            x[nearest_r, j] = trips
            rem_res_kl[nearest_r] -= trips * tanker_kl
            rem_fleet -= trips
            rem_budget -= trips * cost_per_trip
            rem_demand_kl[j] -= trips * tanker_kl

    return {"x_trips": x}


def verified_gain_pct_manual(milp_people, greedy_people):
    if greedy_people is None or greedy_people <= 0:
        return None
    return 100.0 * (milp_people - greedy_people) / max(1.0, greedy_people)


if __name__ == "__main__":
    reservoir_ids, reservoir_cap_kl = load_reservoirs()
    taluka_ids, rural_pop, cropland = load_talukas()
    road_dist_km = load_road_matrix(reservoir_ids, taluka_ids)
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
        rural_population_standin=rural_pop,
        stressed_fraction_standin=np.full(len(taluka_ids), STRESSED_FRACTION_STANDIN),
        rainfed_cropland_km2_standin=cropland,
    )

    milp_sol = solve_relief_dispatch(prob)
    gated_greedy_sol = gated_greedy_baseline(prob)

    eligible_mask = (prob.p_mod_synthetic >= prob.drought_risk_gate).astype(float)

    milp_trips_per_taluka = milp_sol["x_trips"].sum(axis=0)
    greedy_trips_per_taluka = gated_greedy_sol["x_trips"].sum(axis=0)

    milp_people = float((milp_trips_per_taluka * P_CAP_PEOPLE_PER_TRIP * eligible_mask).sum())
    greedy_people = float((greedy_trips_per_taluka * P_CAP_PEOPLE_PER_TRIP * eligible_mask).sum())

    gain = verified_gain_pct_manual(milp_people, greedy_people)

    print("=== GATED GREEDY COMPARISON ===")
    print(f"MILP people protected:   {milp_people}")
    print(f"Greedy people protected: {greedy_people}")
    print(f"verified_gain_pct:       {gain}")
    print()
    print("MILP dispatch by (reservoir, taluka), non-zero only:")
    r_count, t_count = milp_sol["x_trips"].shape
    for i in range(r_count):
        for j in range(t_count):
            if milp_sol["x_trips"][i, j] > 0:
                print(f"  {reservoir_ids[i]} -> {taluka_ids[j]}: {milp_sol['x_trips'][i,j]} trips")
    print("Greedy dispatch by (reservoir, taluka), non-zero only:")
    for i in range(r_count):
        for j in range(t_count):
            if gated_greedy_sol["x_trips"][i, j] > 0:
                print(f"  {reservoir_ids[i]} -> {taluka_ids[j]}: {gated_greedy_sol['x_trips'][i,j]} trips")
