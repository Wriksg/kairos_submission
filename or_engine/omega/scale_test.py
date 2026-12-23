"""Timing test only: all inputs are synthetic."""
import time
import numpy as np
import two_stage_dro_cvar as m
from scenario_gen_standin import generate_dro_scenarios_standin

R, T = 6, 76
rng = np.random.default_rng(42)
baseline = rng.uniform(60, 250, T)
scen = generate_dro_scenarios_standin(baseline)

base = m.DispatchProblem(
    reservoir_ids=[f"RES_{i}" for i in range(R)],
    taluka_ids=[f"T{i}" for i in range(T)],
    reservoir_cap_kl=np.full(R, 100_000.0),
    v_daily_avail_kl=np.full(R, 100_000.0),  # SYNTHETIC benchmark water availability
    demand_kl=baseline,
    road_dist_km=rng.uniform(10, 150, (R, T)),
    fuel_rate_inr_per_km=42.0,
    p_sev_synthetic=rng.uniform(0.1, 0.6, T),
    p_mod_synthetic=rng.uniform(0.2, 0.9, T),
    fleet_max_trips=800,
    budget_inr=10_000_000.0,
)
prob = m.TwoStageDispatchProblem(
    base=base,
    demand_kl_scenarios=scen["demand_kl_standin"],
    p_omega=scen["p_omega"],
    fleet_size=400,                 # SYNTHETIC; actual fleet count unverified
    max_trips_per_tanker=2,         # SYNTHETIC; OSRM turnaround not integrated
)

real_milp = m.milp
def timed_milp(*args, **kwargs):
    start = time.perf_counter()
    res = real_milp(*args, **kwargs)
    print(f"SOLVER TIME: {(time.perf_counter() - start) * 1000:.0f} ms (status {res.status})")
    return res
m.milp = timed_milp

start = time.perf_counter()
m.solve_two_stage_dro_cvar(prob)
print(f"TOTAL TIME: {(time.perf_counter() - start) * 1000:.0f} ms")
