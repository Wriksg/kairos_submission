"""Focused tests for OSRM routing and the 12-hour tanker turnaround limit."""

import numpy as np
import pytest

from backend.milp_optimizer import DispatchProblem
from or_engine.omega.routing_inputs import RoutingMatrix
from or_engine.omega.two_stage_dro_cvar import solve_two_stage_dro_cvar, TwoStageDispatchProblem


def make_problem(drive_time):
    base = DispatchProblem(
        reservoir_ids=["RES_A"],
        taluka_ids=["T1"],
        reservoir_cap_kl=np.array([1000.0]),
        v_daily_avail_kl=np.array([1000.0]),
        demand_kl=np.array([12.0]),
        road_dist_km=np.array([[10.0]]),
        fuel_rate_inr_per_km=42.0,
        p_sev_synthetic=np.array([1.0]),
        p_mod_synthetic=np.array([1.0]),
        fleet_max_trips=20,
        budget_inr=1_000_000.0,
    )
    routing = RoutingMatrix(
        reservoir_ids=("RES_A",),
        taluka_ids=("T1",),
        distance_km=np.array([[10.0]]),
        drive_time_min=np.array([[float(drive_time)]]),
        source="synthetic OSRM test fixture",
        provenance="Synthetic unit-test data only",
    )
    return TwoStageDispatchProblem(
        base=base,
        demand_kl_scenarios=np.array([[12.0]]),
        p_omega=np.array([1.0]),
        fleet_size=1,
        max_trips_per_tanker=2,
        allow_synthetic_scenarios=True,
        routing_matrix=routing,
        load_unload_min=60.0,
    )


def test_turnaround_blocks_trip_over_12_hours():
    # 2 * 400 minutes driving + 60 minutes loading = 860 minutes.
    result = solve_two_stage_dro_cvar(make_problem(400.0))
    assert result["success"]
    assert result["turnaround_limit_active"]
    assert result["routing_source"] == "synthetic OSRM test fixture"
    assert result["checks"]["12-hour turnaround"]
    # Variable layout: y[0], x[1], u[2], eta[3], z[4].
    assert result["raw_x"][1] == pytest.approx(0.0)


def test_turnaround_allows_trip_within_12_hours():
    # 2 * 300 minutes driving + 60 minutes loading = 660 minutes.
    result = solve_two_stage_dro_cvar(make_problem(300.0))
    assert result["success"]
    assert result["turnaround_limit_active"]
    assert result["checks"]["12-hour turnaround"]
    assert result["raw_x"][1] == pytest.approx(1.0)


def test_osrm_rejects_reservoir_id_order_mismatch():
    problem = make_problem(300.0)
    problem.routing_matrix = RoutingMatrix(
        reservoir_ids=("RES_WRONG",),
        taluka_ids=("T1",),
        distance_km=np.array([[10.0]]),
        drive_time_min=np.array([[300.0]]),
        source="synthetic OSRM test fixture",
        provenance="Synthetic unit-test data only",
    )
    with pytest.raises(ValueError, match="reservoir ID order"):
        solve_two_stage_dro_cvar(problem)


def test_real_osrm_matrix_loads_and_reaches_solver():
    import json
    from pathlib import Path

    import pandas as pd

    from or_engine.omega.routing_inputs import load_osrm_routing_matrix

    root = Path(".")
    with (root / "data/processed/reservoirs_marathwada.json").open(
        "r", encoding="utf-8"
    ) as f:
        reservoir_ids = [
            item["reservoir_id"] for item in json.load(f)["reservoirs"]
        ]

    taluka_ids = pd.read_csv(
        root / "data/processed/taluka_static_metadata.csv",
        comment="#",
    )["taluka_id"].tolist()

    routing_full = load_osrm_routing_matrix(
        root / "data/processed/reservoir_road_matrix.csv",
        reservoir_ids,
        taluka_ids,
    )

    assert routing_full.distance_km.shape == (6, 76)
    assert routing_full.drive_time_min.shape == (6, 76)
    assert reservoir_ids[0] == "RES_JAY"
    assert taluka_ids[0] == "MH_BID_01"
    assert routing_full.distance_km[0, 0] == pytest.approx(191.29)
    assert routing_full.drive_time_min[0, 0] == pytest.approx(141.3)

    # Real route data; synthetic dispatch inputs. No assumed loading time.
    base = DispatchProblem(
        reservoir_ids=[reservoir_ids[0]],
        taluka_ids=[taluka_ids[0]],
        reservoir_cap_kl=np.array([1000.0]),
        v_daily_avail_kl=np.array([1000.0]),
        demand_kl=np.array([12.0]),
        road_dist_km=np.array([[191.29]]),
        fuel_rate_inr_per_km=42.0,
        p_sev_synthetic=np.array([1.0]),
        p_mod_synthetic=np.array([1.0]),
        fleet_max_trips=20,
        budget_inr=1_000_000.0,
    )
    real_route = RoutingMatrix(
        reservoir_ids=(reservoir_ids[0],),
        taluka_ids=(taluka_ids[0],),
        distance_km=routing_full.distance_km[:1, :1],
        drive_time_min=routing_full.drive_time_min[:1, :1],
        source=routing_full.source,
        provenance=routing_full.provenance,
    )
    problem = TwoStageDispatchProblem(
        base=base,
        demand_kl_scenarios=np.array([[12.0]]),
        p_omega=np.array([1.0]),
        fleet_size=1,
        max_trips_per_tanker=2,
        allow_synthetic_scenarios=True,
        routing_matrix=real_route,
    )

    result = solve_two_stage_dro_cvar(problem)
    assert result["success"]
    assert result["routing_source"] == str(
        root / "data/processed/reservoir_road_matrix.csv"
    )
    assert not result["turnaround_limit_active"]
