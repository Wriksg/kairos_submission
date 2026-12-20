"""
Part 9 validation: a less-sparse, capacity-tense scenario to confirm the MILP's
advantage over gated-greedy shows up as a real, non-degenerate positive gain
when more Talukas are genuinely eligible and reservoirs have real capacity
tension. Reuses production solve_relief_dispatch / solve_naive_greedy_baseline /
verified_gain_pct / verified_gain_pct_people -- no solver logic reimplemented.
Run with: python scripts/check_realistic_scenario.py
"""
import sys
sys.path.insert(0, ".")
import json
import numpy as np
import pandas as pd
from backend.milp_optimizer import (
    DispatchProblem, solve_relief_dispatch, solve_naive_greedy_baseline,
    verified_gain_pct, verified_gain_pct_people,
)

RESERVOIR_JSON = "data/processed/reservoirs_marathwada.json"
TALUKA_CSV = "data/processed/taluka_static_metadata.csv"
ROAD_MATRIX_CSV = "data/processed/reservoir_road_matrix_v1_standin.csv"
P_CAP_PEOPLE_PER_TRIP = 600
STRESSED_FRACTION_STANDIN = 0.3
ELIGIBLE_FRACTION_TARGET = 0.35  # ~35% of 76 Talukas should cross the gate


def load_reservoirs():
    with open(RESERVOIR_JSON) as f:
        reservoirs = json.load(f)["reservoirs"]
    reservoir_ids = [r["reservoir_id"] for r in reservoirs]
    return reservoir_ids


def load_talukas():
    df = pd.read_csv(TALUKA_CSV, comment="#")
    taluka_ids = df["taluka_id"].tolist()
    rural_pop = df["rural_population_STANDIN"].to_numpy(dtype=float)
    cropland = df["rainfed_cropland_km2_STANDIN"].to_numpy(dtype=float)
    return taluka_ids, rural_pop, cropland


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


def make_realistic_probabilities(n_talukas, eligible_fraction, seed=7):
    """
    Wider, more realistic drought-probability spread than the uniform synthetic
    used elsewhere -- deliberately tuned so close to eligible_fraction of
    Talukas cross p_mod >= 0.35, instead of whatever uniform sampling happens
    to produce.
    """
    rng = np.random.default_rng(seed)
    n_eligible = int(round(n_talukas * eligible_fraction))
    p_mod = np.concatenate([
        rng.uniform(0.35, 0.85, size=n_eligible),       # genuinely drought-hit
        rng.uniform(0.05, 0.34, size=n_talukas - n_eligible),  # not eligible
    ])
    rng.shuffle(p_mod)
    p_sev = np.clip(p_mod * rng.uniform(0.4, 0.8, size=n_talukas), 0.0, 0.85)
    return p_sev, p_mod


def tight_reservoir_caps(n_reservoirs, n_talukas_eligible, tanker_kl, seed=7):
    """
    Size each reservoir's daily cap so the fleet, if evenly split, would need
    roughly as many trips as the cap allows -- tight enough that at least one
    reservoir should hit its cap under greedy's naive nearest-reservoir policy.
    """
    rng = np.random.default_rng(seed)
    base_trips_per_reservoir = max(1, (120 // n_reservoirs))  # fleet_max_trips=120 below
    caps_kl = rng.uniform(0.6, 1.2, size=n_reservoirs) * base_trips_per_reservoir * tanker_kl
    return caps_kl


if __name__ == "__main__":
    reservoir_ids = load_reservoirs()
    taluka_ids, rural_pop, cropland = load_talukas()
    road_dist_km = load_road_matrix(reservoir_ids, taluka_ids)
    p_sev, p_mod = make_realistic_probabilities(len(taluka_ids), ELIGIBLE_FRACTION_TARGET)

    tanker_kl = 12.0  # 12,000 L per tanker trip, matches playbook Part 4.2
    reservoir_cap_kl = tight_reservoir_caps(len(reservoir_ids), int(len(taluka_ids) * ELIGIBLE_FRACTION_TARGET), tanker_kl)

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
        v_daily_avail_kl=reservoir_cap_kl,
        rural_population_standin=rural_pop,
        stressed_fraction_standin=np.full(len(taluka_ids), STRESSED_FRACTION_STANDIN),
        rainfed_cropland_km2_standin=cropland,
    )

    actual_eligible = int((prob.p_mod_synthetic >= prob.drought_risk_gate).sum())
    print(f"Eligible Talukas: {actual_eligible}/{len(taluka_ids)} "
          f"({100*actual_eligible/len(taluka_ids):.1f}%, target was {ELIGIBLE_FRACTION_TARGET*100:.0f}%)")

    milp_sol = solve_relief_dispatch(prob)
    greedy_sol = solve_naive_greedy_baseline(prob)

    eligible_mask = (prob.p_mod_synthetic >= prob.drought_risk_gate).astype(float)
    milp_people = float((milp_sol["x_trips"].sum(axis=0) * P_CAP_PEOPLE_PER_TRIP * eligible_mask).sum())
    greedy_people = float((greedy_sol["x_trips"].sum(axis=0) * P_CAP_PEOPLE_PER_TRIP * eligible_mask).sum())

    v_avail = prob.resolved_v_daily_avail_kl()
    withdrawn = greedy_sol["x_trips"].sum(axis=1) * tanker_kl
    any_reservoir_capped = bool(np.any(withdrawn >= v_avail - 1e-6))

    print(f"milp_people_protected:   {milp_people}")
    print(f"greedy_people_protected: {greedy_people}")
    print(f"verified_gain_pct (weighted_score): {verified_gain_pct(milp_sol, greedy_sol, prob)}")
    print(f"verified_gain_pct_people:            {verified_gain_pct_people(milp_people, greedy_people)}")
    print(f"At least one reservoir hit its cap under greedy: {any_reservoir_capped}")
    print()
    print("Per-reservoir greedy withdrawal vs cap:")
    for i, rid in enumerate(reservoir_ids):
        print(f"  {rid}: withdrawn={withdrawn[i]:.1f} kl, avail={v_avail[i]:.1f} kl, "
              f"capped={'YES' if withdrawn[i] >= v_avail[i]-1e-6 else 'no'}")
