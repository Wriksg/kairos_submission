"""
Pillar 1: Two-Stage DRO-CVaR MILP.

Wraps the existing, already-verified DispatchProblem (backend/milp_optimizer.py)
rather than duplicating its fields -- reservoir caps, fleet limits, budget,
road distances are scenario-independent and reused as-is. Only demand varies
per scenario, via scenario_gen_standin.generate_dro_scenarios_standin()
(or Wrik's real DRO export once it lands -- same shape contract).

Stage 1 (here-and-now): y[r] -- integer tankers pre-positioned at reservoir r,
  before the scenario is known.
Stage 2 (recourse, per scenario): x[r, j, omega] -- trips dispatched once the
  scenario is realized; u[j, omega] -- unserved population in Taluka j under
  scenario omega.

CVaR_0.95 linearization verified in isolation in test_cvar_isolated.py
(exact match on a hand-checkable 2-scenario case) before being wired in here.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog, milp, LinearConstraint, Bounds

import sys
sys.path.insert(0, ".")
from backend.milp_optimizer import DispatchProblem


@dataclass
class TwoStageDispatchProblem:
    base: DispatchProblem
    demand_kl_scenarios: np.ndarray   # (S, T)
    p_omega: np.ndarray               # (S,)
    alpha: float = 0.95
    lambda_risk: float = 0.5          # weight on CVaR vs expected loss
    gamma_km: float = 0.01            # distance penalty weight
    w_people: float = 1.0             # per-unserved-person deprivation weight

    @property
    def n_scenarios(self) -> int:
        return self.demand_kl_scenarios.shape[0]

    @property
    def n_reservoirs(self) -> int:
        return len(self.base.reservoir_ids)

    @property
    def n_talukas(self) -> int:
        return len(self.base.taluka_ids)


def solve_two_stage_dro_cvar(prob: TwoStageDispatchProblem) -> dict:
    """
    NOTE: skeleton for review before full wiring -- builds variable layout
    and objective only; constraint matrix (A_ub) intentionally left as a
    stub (raises NotImplementedError) until the layout below is confirmed
    correct. Do not call this expecting a real solve yet.
    """
    R, T, S = prob.n_reservoirs, prob.n_talukas, prob.n_scenarios

    # Variable layout (flattened, in this fixed order):
    #   y[r]            : R vars       -- stage-1 integer pre-positioning
    #   x[r, j, omega]  : R*T*S vars   -- stage-2 continuous recourse trips
    #   u[j, omega]     : T*S vars     -- stage-2 continuous unserved pop
    #   eta             : 1 var        -- VaR_0.95 (free)
    #   z[omega]        : S vars       -- CVaR slack (>= 0)
    n_y = R
    n_x = R * T * S
    n_u = T * S
    n_eta = 1
    n_z = S
    n_vars = n_y + n_x + n_u + n_eta + n_z

    def y_idx(r): return r
    def x_idx(r, j, w): return n_y + (r * T * S) + (j * S) + w
    def u_idx(j, w): return n_y + n_x + (j * S) + w
    def eta_idx(): return n_y + n_x + n_u
    def z_idx(w): return n_y + n_x + n_u + n_eta + w

    # --- Objective ---
    # (1 - lambda) * sum_omega p_omega * L_omega
    #   where L_omega = sum_j w_people * u[j, omega]
    # + lambda * ( eta + (1/(1-alpha)) * sum_omega p_omega * z[omega] )
    # + gamma_km * sum_{omega,r,j} p_omega * d_rj * x[r,j,omega]
    c = np.zeros(n_vars)
    for w in range(S):
        for j in range(T):
            c[u_idx(j, w)] += (1 - prob.lambda_risk) * prob.p_omega[w] * prob.w_people
        c[z_idx(w)] += prob.lambda_risk * (1.0 / (1 - prob.alpha)) * prob.p_omega[w]
    c[eta_idx()] += prob.lambda_risk
    for w in range(S):
        for r in range(R):
            for j in range(T):
                c[x_idx(r, j, w)] += prob.gamma_km * prob.p_omega[w] * prob.base.road_dist_km[r, j]

    print(f"Variable layout built: n_vars={n_vars} (y={n_y}, x={n_x}, u={n_u}, eta={n_eta}, z={n_z})")
    print("Objective vector c built, shape:", c.shape)

    raise NotImplementedError(
        "Constraint matrix (A_ub/A_eq) not yet implemented -- review the "
        "variable layout and objective above first. Constraints to add next: "
        "demand balance per (j,omega), fleet/budget/reservoir caps linking "
        "stage-1 y to stage-2 x, and the CVaR z_omega >= L_omega - eta rows."
    )


if __name__ == "__main__":
    from scenario_gen_standin import generate_dro_scenarios_standin
    baseline = np.array([100.0, 250.0, 60.0])
    scen = generate_dro_scenarios_standin(baseline)

    dummy_base = DispatchProblem(
        reservoir_ids=["RES_A", "RES_B"],
        taluka_ids=["T1", "T2", "T3"],
        reservoir_cap_kl=np.array([1000.0, 1000.0]),
        demand_kl=baseline,
        road_dist_km=np.array([[10.0, 20.0, 15.0], [25.0, 12.0, 30.0]]),
        fuel_rate_inr_per_km=42.0,
        p_sev_synthetic=np.array([0.5, 0.3, 0.2]),
        p_mod_synthetic=np.array([0.5, 0.4, 0.3]),
        fleet_max_trips=20,
        budget_inr=1_000_000.0,
    )
    two_stage = TwoStageDispatchProblem(
        base=dummy_base,
        demand_kl_scenarios=scen["demand_kl_standin"],
        p_omega=scen["p_omega"],
    )
    solve_two_stage_dro_cvar(two_stage)
