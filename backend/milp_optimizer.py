"""Project Kairos v3.1 — Relief dispatch MILP optimizer and greedy baseline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np
from scipy.optimize import LinearConstraint, milp


SYNTHETIC_PROVENANCE_FLAG = (
    "SYNTHETIC_STANDIN: P_sev and P_mod are placeholder drought probabilities "
    "pending Wrik's real forecast output — DO NOT cite as live forecast benchmarks."
)


@dataclass(frozen=True)
class DispatchProblem:
    reservoir_ids: list[str]
    taluka_ids: list[str]
    # Shapes: (R,) and (T,)
    reservoir_cap_kl: np.ndarray
    demand_kl: np.ndarray
    # Shape: (R, T)
    road_dist_km: np.ndarray
    fuel_rate_inr_per_km: float
    # Synthetic forecast inputs (shape: (T,))
    p_sev_synthetic: np.ndarray
    p_mod_synthetic: np.ndarray
    # Hard limits
    fleet_max_trips: int
    budget_inr: float
    drought_risk_gate: float = 0.25  # Minimum (p_sev + p_mod) to qualify for dispatch
    max_demand_saturation: float = 1.0
    provenance: str = SYNTHETIC_PROVENANCE_FLAG


def make_synthetic_drought_probs(
    taluka_ids: list[str], seed: int = 42
) -> tuple[np.ndarray, np.ndarray, str]:
    """Generate clearly-flagged synthetic (P_sev, P_mod) vectors for Talukas."""
    rng = np.random.default_rng(seed)
    n = len(taluka_ids)
    p_sev = np.clip(rng.uniform(0.05, 0.55, size=n), 0.0, 0.85)
    p_mod = np.clip(rng.uniform(0.10, 0.45, size=n) * (1.0 - p_sev), 0.0, 0.90)
    return p_sev, p_mod, SYNTHETIC_PROVENANCE_FLAG


def _priority_weights(prob: DispatchProblem) -> np.ndarray:
    """Risk-weighted value per kL delivered to Taluka j."""
    risk = prob.p_sev_synthetic + prob.p_mod_synthetic
    eligible = (risk >= prob.drought_risk_gate).astype(float)
    return (1.0 + 2.0 * prob.p_sev_synthetic + 1.0 * prob.p_mod_synthetic) * eligible


def solve_relief_dispatch(prob: DispatchProblem) -> dict[str, Any]:
    """Solve integer dispatch x[r, t] (trips) via MILP (HiGHS)."""
    r_count = len(prob.reservoir_ids)
    t_count = len(prob.taluka_ids)
    n_vars = r_count * t_count

    trip_cost = 2.0 * prob.road_dist_km * prob.fuel_rate_inr_per_km  # (R, T)
    risk = prob.p_sev_synthetic + prob.p_mod_synthetic
    eligible_mask = (risk >= prob.drought_risk_gate).astype(float)  # (T,)
    weights = _priority_weights(prob)

    # Objective: maximize sum(weights[t] * x[r, t])  <=>  minimize -weights[t] * x[r, t]
    c = np.tile(-weights, r_count)

    # Upper bounds per variable: 0 if gated out, else integer up to max trips
    max_per_pair = int(max(prob.fleet_max_trips, 0))
    ub = np.zeros(n_vars, dtype=float)
    for r in range(r_count):
        for t in range(t_count):
            if eligible_mask[t] > 0.0:
                ub[r * t_count + t] = max_per_pair

    rows: list[np.ndarray] = []
    lbs: list[float] = []
    ubs: list[float] = []

    # 1. Reservoir cap: sum_t x[r, t] <= reservoir_cap_kl[r]
    for r in range(r_count):
        row = np.zeros(n_vars)
        row[r * t_count : (r + 1) * t_count] = 1.0
        rows.append(row)
        lbs.append(-np.inf)
        ubs.append(float(prob.reservoir_cap_kl[r]))

    # 2. Demand saturation: sum_r x[r, t] <= max_demand_saturation * demand_kl[t]
    for t in range(t_count):
        row = np.zeros(n_vars)
        for r in range(r_count):
            row[r * t_count + t] = 1.0
        rows.append(row)
        lbs.append(-np.inf)
        ubs.append(float(prob.max_demand_saturation * prob.demand_kl[t]))

    # 3. Fleet limit: sum_{r,t} x[r, t] <= fleet_max_trips
    rows.append(np.ones(n_vars))
    lbs.append(-np.inf)
    ubs.append(float(prob.fleet_max_trips))

    # 4. Budget: sum_{r,t} trip_cost[r, t] * x[r, t] <= budget_inr
    rows.append(trip_cost.reshape(-1))
    lbs.append(-np.inf)
    ubs.append(float(prob.budget_inr))

    constraints = LinearConstraint(np.vstack(rows), lbs, ubs)
    integrality = np.ones(n_vars, dtype=int)

    res = milp(c=c, integrality=integrality, bounds=(np.zeros(n_vars), ub), constraints=constraints)
    x = np.rint(res.x).reshape(r_count, t_count) if res.x is not None else np.zeros((r_count, t_count))

    total_trips = float(x.sum())
    total_cost = float((x * trip_cost).sum())
    weighted_score = float((x * weights[None, :]).sum())

    return {
        "status": res.status,
        "success": bool(res.success),
        "provenance": prob.provenance,
        "x_trips": x,
        "total_trips": total_trips,
        "total_cost_inr": total_cost,
        "weighted_score": weighted_score,
        "gated_out_talukas": [
            tid for tid, ok in zip(prob.taluka_ids, eligible_mask) if ok == 0.0
        ],
    }


def solve_naive_greedy_baseline(prob: DispatchProblem) -> dict[str, Any]:
    """Greedy baseline: rank (r, t) by highest risk/cost ratio without drought-risk gate."""
    r_count = len(prob.reservoir_ids)
    t_count = len(prob.taluka_ids)
    x = np.zeros((r_count, t_count), dtype=float)

    trip_cost = 2.0 * prob.road_dist_km * prob.fuel_rate_inr_per_km
    risk = prob.p_sev_synthetic + prob.p_mod_synthetic
    weights = 1.0 + 2.0 * prob.p_sev_synthetic + 1.0 * prob.p_mod_synthetic

    candidates = []
    for r in range(r_count):
        for t in range(t_count):
            denom = max(float(trip_cost[r, t]), 1e-6)
            candidates.append((float(risk[t]) / denom, r, t))
    candidates.sort(reverse=True)

    rem_res = prob.reservoir_cap_kl.astype(float).copy()
    rem_dem = (prob.max_demand_saturation * prob.demand_kl).astype(float).copy()
    rem_fleet = float(prob.fleet_max_trips)
    rem_budget = float(prob.budget_inr)

    for _, r, t in candidates:
        cost = float(trip_cost[r, t])
        if cost <= 0 or cost > rem_budget:
            continue
        avail = min(rem_res[r], rem_dem[t], rem_fleet, np.floor(rem_budget / cost))
        if avail >= 1.0:
            trips = float(avail)
            x[r, t] += trips
            rem_res[r] -= trips
            rem_dem[t] -= trips
            rem_fleet -= trips
            rem_budget -= trips * cost

    return {
        "status": 0,
        "success": True,
        "provenance": prob.provenance,
        "x_trips": x,
        "total_trips": float(x.sum()),
        "total_cost_inr": float((x * trip_cost).sum()),
        "weighted_score": float((x * weights[None, :]).sum()),
    }


def verified_gain_pct(
    milp_sol: dict[str, Any],
    greedy_sol: dict[str, Any],
    prob: DispatchProblem | None = None,
) -> float | None:
    """Return % gain over greedy only when greedy is gate-compliant; else None."""
    if prob is not None:
        checks = verify_hard_constraints(prob, greedy_sol)
        if not checks["drought_gate_ok"] or not checks["budget_ok"]:
            return None

    base = float(greedy_sol["weighted_score"])
    if base <= 0.0:
        return None
    return 100.0 * (float(milp_sol["weighted_score"]) - base) / base

def verify_hard_constraints(prob: DispatchProblem, sol: dict[str, Any]) -> dict[str, bool]:
    x = sol["x_trips"]
    trip_cost = 2.0 * prob.road_dist_km * prob.fuel_rate_inr_per_km
    risk = prob.p_sev_synthetic + prob.p_mod_synthetic
    ineligible_cols = np.where(risk < prob.drought_risk_gate)[0]

    return {
        "fleet_limit_ok": bool(x.sum() <= prob.fleet_max_trips + 1e-6),
        "reservoir_cap_ok": bool(np.all(x.sum(axis=1) <= prob.reservoir_cap_kl + 1e-6)),
        "budget_ok": bool((x * trip_cost).sum() <= prob.budget_inr + 1e-6),
        "demand_saturation_ok": bool(
            np.all(x.sum(axis=0) <= prob.max_demand_saturation * prob.demand_kl + 1e-6)
        ),
        "drought_gate_ok": bool(
            len(ineligible_cols) == 0 or np.all(x[:, ineligible_cols] == 0.0)
        ),
    }


if __name__ == "__main__":
    prob = DispatchProblem(
        reservoir_ids=["RES_JAY", "RES_YEL"],
        taluka_ids=["T1_HIGH", "T2_MED", "T3_LOW_GATED"],
        reservoir_cap_kl=np.array([3.0, 3.0]),
        demand_kl=np.array([5.0, 5.0, 5.0]),
        road_dist_km=np.array([[20.0, 30.0, 10.0], [25.0, 35.0, 15.0]]),
        fuel_rate_inr_per_km=42.0,
        p_sev_synthetic=np.array([0.50, 0.20, 0.05]),
        p_mod_synthetic=np.array([0.30, 0.15, 0.05]),
        fleet_max_trips=4,
        budget_inr=5000.0,
        drought_risk_gate=0.25,
    )
    milp_res = solve_relief_dispatch(prob)
    greedy_res = solve_naive_greedy_baseline(prob)
    checks = verify_hard_constraints(prob, milp_res)
    print("MILP checks:", checks)
    print("MILP trips / cost / score:", milp_res["total_trips"], milp_res["total_cost_inr"], milp_res["weighted_score"])
    print("Greedy trips / cost / score:", greedy_res["total_trips"], greedy_res["total_cost_inr"], greedy_res["weighted_score"])
    print(f"verified_gain_pct: {verified_gain_pct(milp_res, greedy_res):.2f}%")
