"""
Pillar 1: Two-Stage Stochastic CVaR MILP (DRO integration pending).

Wraps the existing, already-verified DispatchProblem (backend/milp_optimizer.py)
rather than duplicating its fields -- reservoir caps, fleet limits, budget,
road distances are scenario-independent and reused as-is. Only demand varies
per scenario, via scenario_gen_standin.generate_dro_scenarios_standin()
(or Wrik's real DRO export once it lands -- same shape contract).

Stage 1 (here-and-now): y[r] -- integer tankers pre-positioned at reservoir r,
  before the scenario is known.
Stage 2 (recourse, per scenario): x[r, j, omega] -- trips dispatched once the
  scenario is realized; u[j, omega] -- unmet water demand in kL for Taluka j under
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
from or_engine.omega.scenario_inputs import validate_demand_scenarios
from or_engine.omega.routing_inputs import RoutingMatrix


@dataclass
class TwoStageDispatchProblem:
    base: DispatchProblem
    demand_kl_scenarios: np.ndarray   # (S, T)
    p_omega: np.ndarray               # (S,)
    fleet_size: int                  # Explicit tanker count; synthetic until verified
    max_trips_per_tanker: int        # Synthetic until OSRM turnaround is integrated
    alpha: float = 0.95
    lambda_risk: float = 0.5          # weight on CVaR vs expected loss
    gamma_km: float = 0.01            # distance penalty weight
    w_people: float = 1.0          # LEGACY NAME: coefficient on unmet kL, not people
    welfare_weights: np.ndarray | None = None  # optional per-taluka weights (length T)
    equity_alpha: float = 0.0                  # 0.0 = baseline w_people, 1.0 = full welfare_weights
    allow_synthetic_scenarios: bool = False  # True only for tests/benchmarks
    scenario_source: str = "Unverified caller-supplied scenario input"
    scenario_provenance: str = "Provenance not independently authenticated"
    routing_matrix: RoutingMatrix | None = None
    load_unload_min: float | None = None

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
    Solve the two-stage stochastic tanker dispatch MILP with CVaR risk.

    Stage 1: Integer tanker pre-positioning decisions.
    Stage 2: Scenario-specific integer tanker trips and unmet-demand recourse.
    Risk: Rockafellar-Uryasev CVaR formulation.
    Solver: SciPy MILP with the HiGHS backend.

    IMPORTANT:
        Scenario generation currently uses a synthetic stand-in.
        Wasserstein DRO and verified operational fleet integration
        are not yet implemented.
    """
    validated = validate_demand_scenarios(
        prob.demand_kl_scenarios,
        prob.p_omega,
        expected_talukas=prob.n_talukas,
        source=prob.scenario_source,
        provenance=prob.scenario_provenance,
        is_synthetic=prob.allow_synthetic_scenarios,
        allow_synthetic=prob.allow_synthetic_scenarios,
    )
    prob.demand_kl_scenarios = validated.demand_kl
    prob.p_omega = validated.probabilities

    R, T, S = prob.n_reservoirs, prob.n_talukas, prob.n_scenarios

    routing = prob.routing_matrix
    if routing is not None:
        if tuple(prob.base.reservoir_ids) != routing.reservoir_ids:
            raise ValueError("OSRM reservoir ID order does not match DispatchProblem")
        if tuple(prob.base.taluka_ids) != routing.taluka_ids:
            raise ValueError("OSRM taluka ID order does not match DispatchProblem")
        expected_shape = (R, T)
        if routing.distance_km.shape != expected_shape:
            raise ValueError(f"OSRM distance matrix shape must be {expected_shape}")
        if routing.drive_time_min.shape != expected_shape:
            raise ValueError(f"OSRM drive-time matrix shape must be {expected_shape}")
        if not np.all(np.isfinite(routing.distance_km)) or np.any(routing.distance_km <= 0):
            raise ValueError("OSRM distances must be finite and positive")
        if not np.all(np.isfinite(routing.drive_time_min)) or np.any(routing.drive_time_min < 0):
            raise ValueError("OSRM drive times must be finite and nonnegative")
        if prob.load_unload_min is not None:
            if not np.isfinite(prob.load_unload_min) or prob.load_unload_min < 0:
                raise ValueError("load_unload_min must be finite and nonnegative")
    elif prob.load_unload_min is not None:
        raise ValueError("load_unload_min requires an OSRM routing matrix")

    route_distance_km = (
        routing.distance_km if routing is not None else prob.base.road_dist_km
    )
    use_turnaround_limit = routing is not None and prob.load_unload_min is not None

    # Variable layout (flattened, in this fixed order):
    #   y[r]            : R vars       -- stage-1 integer pre-positioning
    #   x[r, j, omega]  : R*T*S vars   -- stage-2 continuous recourse trips
    #   u[j, omega]     : T*S vars     -- stage-2 continuous unmet demand (kL)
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
    #   where L_omega = sum_j w_people * u[j, omega] (unmet kL weighted by a coefficient)
    # + lambda * ( eta + (1/(1-alpha)) * sum_omega p_omega * z[omega] )
    # + gamma_km * sum_{omega,r,j} p_omega * d_rj * x[r,j,omega]
    if prob.welfare_weights is None or prob.equity_alpha == 0.0:
        w_unmet = np.full(T, float(prob.w_people), dtype=float)
    else:
        w_arr = np.asarray(prob.welfare_weights, dtype=float)
        if w_arr.shape != (T,):
            raise ValueError(f"welfare_weights shape {w_arr.shape} != ({T},)")
        alpha_eq = float(np.clip(prob.equity_alpha, 0.0, 1.0))
        w_unmet = float(prob.w_people) * (1.0 + alpha_eq * (w_arr - 1.0))

    c = np.zeros(n_vars)
    for w in range(S):
        for j in range(T):
            c[u_idx(j, w)] += (1 - prob.lambda_risk) * prob.p_omega[w] * w_unmet[j]
        c[z_idx(w)] += prob.lambda_risk * (1.0 / (1 - prob.alpha)) * prob.p_omega[w]
    c[eta_idx()] += prob.lambda_risk
    for w in range(S):
        for r in range(R):
            for j in range(T):
                c[x_idx(r, j, w)] += prob.gamma_km * prob.p_omega[w] * 2.0 * route_distance_km[r, j]

    print(f"Variable layout built: n_vars={n_vars} (y={n_y}, x={n_x}, u={n_u}, eta={n_eta}, z={n_z})")
    print("Objective vector c built, shape:", c.shape)

    # Explicit input; benchmark values remain synthetic until OSRM integration.
    max_trips_per_tanker = int(prob.max_trips_per_tanker)

    A_rows = []
    row_lb = []
    row_ub = []

    v_daily_avail = prob.base.resolved_v_daily_avail_kl()
    demand_scenarios = prob.demand_kl_scenarios
    trip_cost = 2.0 * route_distance_km * prob.base.fuel_rate_inr_per_km

    # (A) Demand balance: sum_r x[r,j,w] + u[j,w] == demand_kl_scenarios[w,j]
    for w in range(S):
        for j in range(T):
            row = np.zeros(n_vars)
            for r in range(R):
                row[x_idx(r, j, w)] = float(prob.base.tanker_volume_kl)
            row[u_idx(j, w)] = 1.0
            A_rows.append((np.flatnonzero(row), row[np.flatnonzero(row)]))
            val = float(demand_scenarios[w, j])
            row_lb.append(val)
            row_ub.append(val)

    # (B) Stage-1 -> stage-2 turnaround or synthetic trip-count link
    for w in range(S):
        for r in range(R):
            row = np.zeros(n_vars)
            for j in range(T):
                row[x_idx(r, j, w)] = (
                    2.0 * float(routing.drive_time_min[r, j])
                    + float(prob.load_unload_min)
                    if use_turnaround_limit
                    else 1.0
                )
            row[y_idx(r)] = -720.0 if use_turnaround_limit else -float(max_trips_per_tanker)
            A_rows.append((np.flatnonzero(row), row[np.flatnonzero(row)]))
            row_lb.append(-np.inf)
            row_ub.append(0.0)

    # (C) Global fleet cap
    for w in range(S):
        row = np.zeros(n_vars)
        for r in range(R):
            for j in range(T):
                row[x_idx(r, j, w)] = 1.0
        A_rows.append((np.flatnonzero(row), row[np.flatnonzero(row)]))
        row_lb.append(-np.inf)
        row_ub.append(float(prob.base.fleet_max_trips))

    # (D) Reservoir cap
    for w in range(S):
        for r in range(R):
            row = np.zeros(n_vars)
            for j in range(T):
                row[x_idx(r, j, w)] = 1.0
            A_rows.append((np.flatnonzero(row), row[np.flatnonzero(row)]))
            row_lb.append(-np.inf)
            row_ub.append(float(prob.base.reservoir_cap_kl[r]) / float(prob.base.tanker_volume_kl))

    # (E) Daily extraction cap
    tanker_kl = float(prob.base.tanker_volume_kl)
    for w in range(S):
        for r in range(R):
            row = np.zeros(n_vars)
            for j in range(T):
                row[x_idx(r, j, w)] = tanker_kl
            A_rows.append((np.flatnonzero(row), row[np.flatnonzero(row)]))
            row_lb.append(-np.inf)
            row_ub.append(float(v_daily_avail[r]))

    # (F) Per-scenario budget (assumption #2: per-scenario, not expected-value)
    for w in range(S):
        row = np.zeros(n_vars)
        for r in range(R):
            for j in range(T):
                row[x_idx(r, j, w)] = float(trip_cost[r, j])
        A_rows.append((np.flatnonzero(row), row[np.flatnonzero(row)]))
        row_lb.append(-np.inf)
        row_ub.append(float(prob.base.budget_inr))

    # (G) CVaR slack: -sum_j w_unmet[j]*u[j,w] + eta + z[w] >= 0 (loss is in weighted kL units)
    for w in range(S):
        row = np.zeros(n_vars)
        for j in range(T):
            row[u_idx(j, w)] = -w_unmet[j]
        row[eta_idx()] = 1.0
        row[z_idx(w)] = 1.0
        A_rows.append((np.flatnonzero(row), row[np.flatnonzero(row)]))
        row_lb.append(0.0)
        row_ub.append(np.inf)

    # (H) Physical tanker pool limit, separate from the global trip limit.
    row = np.zeros(n_vars)
    for r in range(R):
        row[y_idx(r)] = 1.0
    A_rows.append((np.flatnonzero(row), row[np.flatnonzero(row)]))
    row_lb.append(-np.inf)
    row_ub.append(float(prob.fleet_size))

    expected_rows = T * S + R * S + S + R * S + R * S + S + S + 1
    from scipy.sparse import csr_matrix
    cols = np.concatenate([i for i, _ in A_rows])
    vals = np.concatenate([v for _, v in A_rows])
    indptr = np.cumsum([0] + [len(i) for i, _ in A_rows])
    A_matrix = csr_matrix((vals, cols, indptr), shape=(len(A_rows), n_vars))
    print(f"Constraint rows built: {A_matrix.shape[0]} (expected {expected_rows})")
    assert A_matrix.shape[0] == expected_rows, (
        f"ROW COUNT MISMATCH: got {A_matrix.shape[0]}, expected {expected_rows}"
    )
    assert A_matrix.shape[1] == n_vars, "column count must equal n_vars"

    constraints = LinearConstraint(A_matrix, np.array(row_lb), np.array(row_ub))

    lb = np.zeros(n_vars)
    ub = np.full(n_vars, np.inf)
    eligible = prob.base.p_mod_synthetic >= prob.base.drought_risk_gate
    tanker_kl = float(prob.base.tanker_volume_kl)

    if not np.isfinite(tanker_kl) or tanker_kl <= 0:
        raise ValueError("tanker_volume_kl must be finite and positive")

    for w in range(S):
        for r in range(R):
            available_kl = max(
                0.0,
                min(
                    float(prob.base.reservoir_cap_kl[r]),
                    float(v_daily_avail[r]),
                ),
            )
            max_by_water = int(np.floor(available_kl / tanker_kl + 1e-9))

            for j in range(T):
                idx = x_idx(r, j, w)

                if not eligible[j]:
                    ub[idx] = 0.0
                    continue

                demand_kl = max(0.0, float(demand_scenarios[w, j]))
                max_by_demand = int(np.floor(demand_kl / tanker_kl + 1e-9))

                ub[idx] = min(
                    max_by_demand,
                    max_by_water,
                    int(prob.base.fleet_max_trips),
                )
    for r in range(R):
        ub[y_idx(r)] = float(prob.fleet_size)

    lb[eta_idx()] = -np.inf

    integrality = np.zeros(n_vars, dtype=int)
    for r in range(R):
        integrality[y_idx(r)] = 1
    for w in range(S):
        for r in range(R):
            for j in range(T):
                integrality[x_idx(r, j, w)] = 1

    print("Bounds and integrality built. Solving...")
    res = milp(c=c, integrality=integrality, bounds=Bounds(lb, ub), constraints=constraints)

    if res.x is None or not res.success or res.status != 0:
        print(f"SOLVE FAILED: status={res.status}, message={res.message}")
        return {
            "success": False,
            "scenario_source": validated.source,
            "scenario_provenance": validated.provenance,
            "scenarios_are_synthetic": validated.is_synthetic,
            "status": int(res.status),
            "message": str(res.message),
        }

    y_sol = np.rint(res.x[y_idx(0):y_idx(0) + R])
    print(f"Solve succeeded. objective={res.fun:.4f}")
    print(f"y (tankers pre-positioned per reservoir): {y_sol}")

    X = np.array([[[res.x[x_idx(r, j, w)] for w in range(S)] for j in range(T)] for r in range(R)])
    U = np.array([[res.x[u_idx(j, w)] for w in range(S)] for j in range(T)])
    out = X.sum(axis=1)  # trips per (reservoir, scenario)
    checks = {
        "water balance": np.allclose(tanker_kl * X.sum(axis=0) + U, demand_scenarios.T),
        "trips within y": (
            np.all(
                np.sum(
                    (2.0 * routing.drive_time_min[:, :, None]
                     + float(prob.load_unload_min)) * X,
                    axis=1,
                ) <= 720.0 * y_sol[:, None] + 1e-6
            ) if use_turnaround_limit else
            np.all(out <= max_trips_per_tanker * y_sol[:, None] + 1e-6)
        ),
        "fleet": np.all(out.sum(axis=0) <= prob.base.fleet_max_trips + 1e-6),
        "reservoir cap": np.all(tanker_kl * out <= prob.base.reservoir_cap_kl[:, None] + 1e-6),
        "daily cap": np.all(tanker_kl * out <= v_daily_avail[:, None] + 1e-6),
        "budget": np.all((trip_cost[:, :, None] * X).sum(axis=(0, 1)) <= prob.base.budget_inr + 1e-6),
        "drought gate": np.allclose(X[:, ~eligible, :], 0.0),
        "tanker count": np.sum(y_sol) <= prob.fleet_size + 1e-6,
        "nonnegative tanker allocation": np.all(y_sol >= 0),
        "integer tanker allocation": np.allclose(
            res.x[:n_y], np.rint(res.x[:n_y]), atol=1e-6
        ),
        "integer trips": np.allclose(X, np.rint(X), atol=1e-6),
        "nonnegative unmet demand": np.all(U >= -1e-6),
    }
    if use_turnaround_limit:
        checks["12-hour turnaround"] = checks["trips within y"]
    for name, ok in checks.items():
        print(f"{name}: {'PASS' if ok else 'FAIL'}")

    print("trips per scenario:", np.round(out.sum(axis=0), 2))
    print("unserved kL per scenario:", np.round(U.sum(axis=0), 1))

    if not all(checks.values()):
        failed = [name for name, ok in checks.items() if not ok]
        print("VALIDATION FAILED:", ", ".join(failed))
        return {
            "success": False,
            "scenario_source": validated.source,
            "scenario_provenance": validated.provenance,
            "scenarios_are_synthetic": validated.is_synthetic,
            "status": int(res.status),
            "message": "Post-solve feasibility validation failed",
            "failed_checks": failed,
            "checks": checks,
        }

    return {
        "success": True,
        "scenario_source": validated.source,
        "scenario_provenance": validated.provenance,
        "scenarios_are_synthetic": validated.is_synthetic,
        "status": int(res.status),
        "objective": float(res.fun),
        "y": y_sol,
        "x_trips": X,
        "unmet_demand": U,
        "raw_x": res.x,
        "checks": checks,
        "n_constraint_rows": int(A_matrix.shape[0]),
        "routing_source": routing.source if routing is not None else None,
        "routing_provenance": routing.provenance if routing is not None else None,
        "turnaround_limit_active": bool(use_turnaround_limit),
    }


if __name__ == "__main__":
    from or_engine.omega.scenario_gen_standin import generate_dro_scenarios_standin
    baseline = np.array([100.0, 250.0, 60.0])
    scen = generate_dro_scenarios_standin(baseline)

    dummy_base = DispatchProblem(
        reservoir_ids=["RES_A", "RES_B"],
        taluka_ids=["T1", "T2", "T3"],
        reservoir_cap_kl=np.array([1000.0, 1000.0]),
        v_daily_avail_kl=np.array([1000.0, 1000.0]),  # SYNTHETIC benchmark water only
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
        fleet_size=10,              # SYNTHETIC standalone example
        max_trips_per_tanker=2,     # SYNTHETIC standalone example
        allow_synthetic_scenarios=True,  # benchmark only; never operational
    )
    solve_two_stage_dro_cvar(two_stage)
