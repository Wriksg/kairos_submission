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

    # --- PLACEHOLDER CONSTANT (assumption #1) ---
    # No OSRM turnaround-time model wired in yet (see Pillar 2, playbook Part 3.1).
    # This number is invented, not derived from H_max/road_dist_km.
    TRIPS_PER_TANKER_PLACEHOLDER = 2.0

    A_rows = []
    row_lb = []
    row_ub = []

    v_daily_avail = prob.base.resolved_v_daily_avail_kl()
    demand_scenarios = prob.demand_kl_scenarios
    trip_cost = 2.0 * prob.base.road_dist_km * prob.base.fuel_rate_inr_per_km

    # (A) Demand balance: sum_r x[r,j,w] + u[j,w] == demand_kl_scenarios[w,j]
    for w in range(S):
        for j in range(T):
            row = np.zeros(n_vars)
            for r in range(R):
                row[x_idx(r, j, w)] = float(prob.base.tanker_volume_kl)
            row[u_idx(j, w)] = 1.0
            A_rows.append(row)
            val = float(demand_scenarios[w, j])
            row_lb.append(val)
            row_ub.append(val)

    # (B) Stage-1 -> stage-2 fleet link
    for w in range(S):
        for r in range(R):
            row = np.zeros(n_vars)
            for j in range(T):
                row[x_idx(r, j, w)] = 1.0
            row[y_idx(r)] = -TRIPS_PER_TANKER_PLACEHOLDER
            A_rows.append(row)
            row_lb.append(-np.inf)
            row_ub.append(0.0)

    # (C) Global fleet cap
    for w in range(S):
        row = np.zeros(n_vars)
        for r in range(R):
            for j in range(T):
                row[x_idx(r, j, w)] = 1.0
        A_rows.append(row)
        row_lb.append(-np.inf)
        row_ub.append(float(prob.base.fleet_max_trips))

    # (D) Reservoir cap
    for w in range(S):
        for r in range(R):
            row = np.zeros(n_vars)
            for j in range(T):
                row[x_idx(r, j, w)] = 1.0
            A_rows.append(row)
            row_lb.append(-np.inf)
            row_ub.append(float(prob.base.reservoir_cap_kl[r]) / float(prob.base.tanker_volume_kl))

    # (E) Daily extraction cap
    tanker_kl = float(prob.base.tanker_volume_kl)
    for w in range(S):
        for r in range(R):
            row = np.zeros(n_vars)
            for j in range(T):
                row[x_idx(r, j, w)] = tanker_kl
            A_rows.append(row)
            row_lb.append(-np.inf)
            row_ub.append(float(v_daily_avail[r]))

    # (F) Per-scenario budget (assumption #2: per-scenario, not expected-value)
    for w in range(S):
        row = np.zeros(n_vars)
        for r in range(R):
            for j in range(T):
                row[x_idx(r, j, w)] = float(trip_cost[r, j])
        A_rows.append(row)
        row_lb.append(-np.inf)
        row_ub.append(float(prob.base.budget_inr))

    # (G) CVaR slack: -sum_j w_people*u[j,w] + eta + z[w] >= 0
    for w in range(S):
        row = np.zeros(n_vars)
        for j in range(T):
            row[u_idx(j, w)] = -prob.w_people
        row[eta_idx()] = 1.0
        row[z_idx(w)] = 1.0
        A_rows.append(row)
        row_lb.append(0.0)
        row_ub.append(np.inf)

    # (H) NEW ASSUMPTION: tanker pool = fleet_max_trips // trips_per_tanker
    row = np.zeros(n_vars)
    for r in range(R):
        row[y_idx(r)] = 1.0
    A_rows.append(row)
    row_lb.append(-np.inf)
    row_ub.append(float(prob.base.fleet_max_trips // int(TRIPS_PER_TANKER_PLACEHOLDER)))

    expected_rows = T * S + R * S + S + R * S + R * S + S + S + 1
    A_matrix = np.vstack(A_rows)
    print(f"Constraint rows built: {A_matrix.shape[0]} (expected {expected_rows})")
    assert A_matrix.shape[0] == expected_rows, (
        f"ROW COUNT MISMATCH: got {A_matrix.shape[0]}, expected {expected_rows}"
    )
    assert A_matrix.shape[1] == n_vars, "column count must equal n_vars"

    constraints = LinearConstraint(A_matrix, np.array(row_lb), np.array(row_ub))

    lb = np.zeros(n_vars)
    ub = np.full(n_vars, np.inf)
    eligible = prob.base.p_mod_synthetic >= prob.base.drought_risk_gate
    for w in range(S):
        for r in range(R):
            for j in range(T):
                if not eligible[j]:
                    ub[x_idx(r, j, w)] = 0.0
    lb[eta_idx()] = -np.inf

    integrality = np.zeros(n_vars, dtype=int)
    for r in range(R):
        integrality[y_idx(r)] = 1

    print("Bounds and integrality built. Solving...")
    res = milp(c=c, integrality=integrality, bounds=Bounds(lb, ub), constraints=constraints)

    if res.x is None:
        print(f"SOLVE FAILED: status={res.status}, message={res.message}")
        return {"success": False, "status": res.status, "message": res.message}

    y_sol = np.rint(res.x[y_idx(0):y_idx(0) + R])
    print(f"Solve succeeded. objective={res.fun:.4f}")
    print(f"y (tankers pre-positioned per reservoir): {y_sol}")

    X = np.array([[[res.x[x_idx(r, j, w)] for w in range(S)] for j in range(T)] for r in range(R)])
    U = np.array([[res.x[u_idx(j, w)] for w in range(S)] for j in range(T)])
    out = X.sum(axis=1)  # trips per (reservoir, scenario)
    checks = {
        "water balance": np.allclose(tanker_kl * X.sum(axis=0) + U, demand_scenarios.T),
        "trips within y": np.all(out <= TRIPS_PER_TANKER_PLACEHOLDER * y_sol[:, None] + 1e-6),
        "fleet": np.all(out.sum(axis=0) <= prob.base.fleet_max_trips + 1e-6),
        "reservoir cap": np.all(tanker_kl * out <= prob.base.reservoir_cap_kl[:, None] + 1e-6),
        "daily cap": np.all(tanker_kl * out <= v_daily_avail[:, None] + 1e-6),
        "budget": np.all((trip_cost[:, :, None] * X).sum(axis=(0, 1)) <= prob.base.budget_inr + 1e-6),
        "drought gate": np.allclose(X[:, ~eligible, :], 0.0),
    }
    for name, ok in checks.items():
        print(f"{name}: {'PASS' if ok else 'FAIL'}")
    print("trips per scenario:", np.round(out.sum(axis=0), 2))
    print("unserved kL per scenario:", np.round(U.sum(axis=0), 1))

    X = np.array([[[res.x[x_idx(r, j, w)] for w in range(S)] for j in range(T)] for r in range(R)])
    U = np.array([[res.x[u_idx(j, w)] for w in range(S)] for j in range(T)])
    out = X.sum(axis=1)  # trips per (reservoir, scenario)
    checks = {
        "water balance": np.allclose(tanker_kl * X.sum(axis=0) + U, demand_scenarios.T),
        "trips within y": np.all(out <= TRIPS_PER_TANKER_PLACEHOLDER * y_sol[:, None] + 1e-6),
        "fleet": np.all(out.sum(axis=0) <= prob.base.fleet_max_trips + 1e-6),
        "reservoir cap": np.all(tanker_kl * out <= prob.base.reservoir_cap_kl[:, None] + 1e-6),
        "daily cap": np.all(tanker_kl * out <= v_daily_avail[:, None] + 1e-6),
        "budget": np.all((trip_cost[:, :, None] * X).sum(axis=(0, 1)) <= prob.base.budget_inr + 1e-6),
        "drought gate": np.allclose(X[:, ~eligible, :], 0.0),
    }
    for name, ok in checks.items():
        print(f"{name}: {'PASS' if ok else 'FAIL'}")
    print("trips per scenario:", np.round(out.sum(axis=0), 2))
    print("unserved kL per scenario:", np.round(U.sum(axis=0), 1))

    return {
        "success": True,
        "objective": float(res.fun),
        "y": y_sol,
        "raw_x": res.x,
        "n_constraint_rows": int(A_matrix.shape[0]),
    }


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
