from types import SimpleNamespace
import numpy as np
import pytest

import backend.milp_optimizer as m
import or_engine.omega.two_stage_dro_cvar as omega_mod


def _make_base_problem():
    return m.DispatchProblem(
        reservoir_ids=["RES_JAY", "RES_YEL"],
        taluka_ids=["T1", "T2", "T3"],
        reservoir_cap_kl=np.array([120.0, 120.0]),
        v_daily_avail_kl=np.array([60.0, 60.0]),
        demand_kl=np.array([24.0, 24.0, 24.0]),
        road_dist_km=np.array([[20.0, 30.0, 10.0], [25.0, 35.0, 15.0]]),
        fuel_rate_inr_per_km=42.0,
        p_sev_synthetic=np.array([0.50, 0.20, 0.05]),
        p_mod_synthetic=np.array([0.40, 0.36, 0.10]),
        fleet_max_trips=4,
        budget_inr=500000.0,
        drought_risk_gate=0.35,
    )


def test_default_mode_delegates_to_v3_1_without_omega(monkeypatch):
    prob = _make_base_problem()

    def _boom(_prob):
        raise AssertionError("Omega solver must not run in default v3.1 mode")

    monkeypatch.setattr(omega_mod, "solve_two_stage_dro_cvar", _boom)
    sol = m.dispatch_relief_problem(prob)
    assert sol["solver_mode"] == "v3.1"
    assert "status" in sol


def test_omega_mode_rejects_missing_and_mismatched_problem():
    prob = _make_base_problem()
    other = _make_base_problem()

    with pytest.raises(ValueError):
        m.dispatch_relief_problem(prob, mode="omega_dro", omega_problem=None)

    bad_omega = SimpleNamespace(
        base=other,
        fleet_size=4,
        max_trips_per_tanker=2,
        allow_synthetic_scenarios=False,
    )
    with pytest.raises(ValueError):
        m.dispatch_relief_problem(prob, mode="omega_dro", omega_problem=bad_omega)


def test_omega_mode_blocks_synthetic_scenarios():
    prob = _make_base_problem()
    synth_omega = SimpleNamespace(
        base=prob,
        fleet_size=4,
        max_trips_per_tanker=2,
        allow_synthetic_scenarios=True,
    )
    with pytest.raises(ValueError):
        m.dispatch_relief_problem(prob, mode="omega_dro", omega_problem=synth_omega)
    with pytest.raises(ValueError):
        m.dispatch_relief_problem(
            prob,
            mode="omega_dro",
            omega_problem=SimpleNamespace(
                base=prob,
                fleet_size=4,
                max_trips_per_tanker=2,
                allow_synthetic_scenarios=False,
            ),
            allow_synthetic_scenarios=True,
        )


def test_omega_mode_returns_decoded_recourse_fields(monkeypatch):
    prob = _make_base_problem()
    omega_prob = SimpleNamespace(
        base=prob,
        fleet_size=4,
        max_trips_per_tanker=2,
        allow_synthetic_scenarios=False,
    )

    def _fake_solve(_prob):
        return {
            "success": True,
            "y": np.array([2.0, 2.0]),
            "x_trips": np.zeros((2, 3, 2)),
            "unmet_demand": np.zeros((3, 2)),
            "raw_x": np.zeros(10),
            "checks": {"drought gate": True},
        }

    monkeypatch.setattr(omega_mod, "solve_two_stage_dro_cvar", _fake_solve)
    sol = m.dispatch_relief_problem(prob, mode="omega_dro", omega_problem=omega_prob)
    assert sol["solver_mode"] == "omega_dro"
    assert sol["x_trips"].shape == (2, 3, 2)
    assert sol["unmet_demand"].shape == (3, 2)


def test_dispatch_relief_problem_rejects_synthetic_omega_result(monkeypatch):
    from backend.milp_optimizer import DispatchProblem, dispatch_relief_problem
    import or_engine.omega.two_stage_dro_cvar as omega_mod

    prob = DispatchProblem(
        reservoir_ids=["RES_A"],
        taluka_ids=["T1"],
        reservoir_cap_kl=[1000.0],
        demand_kl=[100.0],
        road_dist_km=[[10.0]],
        fuel_rate_inr_per_km=42.0,
        p_sev_synthetic=[0.5],
        p_mod_synthetic=[0.5],
        fleet_max_trips=10,
        budget_inr=100_000.0,
    )

    class DummyOmegaProblem:
        base = prob
        allow_synthetic_scenarios = False
        fleet_size = 5
        max_trips_per_tanker = 2

    monkeypatch.setattr(
        omega_mod,
        "solve_two_stage_dro_cvar",
        lambda _omega: {"success": True, "scenarios_are_synthetic": True},
    )

    try:
        dispatch_relief_problem(prob, mode="omega_dro", omega_problem=DummyOmegaProblem())
        assert False, "Expected ValueError for synthetic solver output"
    except ValueError as exc:
        assert "synthetic" in str(exc).lower()


def test_omega_dro_slack_feasibility_under_extreme_demand():
    """Ensure unmet-demand slack u[j, w] keeps the solver feasible when fleet is 0."""
    import dataclasses, importlib.util, sys
    from pathlib import Path
    import numpy as np

    root = Path(__file__).resolve().parents[1]
    dro_path = root / "or_engine" / "omega" / "two_stage_dro_cvar.py"
    osrm_path = root / "or_engine" / "omega" / "test_two_stage_osrm.py"
    if not dro_path.exists() or not osrm_path.exists():
        return

    def load(name, path):
        if name in sys.modules:
            return sys.modules[name]
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    dro = load("omega_two_stage_dro_cvar", dro_path)
    osrm = load("omega_test_two_stage_osrm", osrm_path)

    proto = osrm.make_problem(300.0)
    base = dataclasses.replace(
        proto.base,
        taluka_ids=("near", "far"),
        road_dist_km=np.array([[20.0, 60.0]]),
        p_mod_synthetic=np.array([1.0, 1.0]),
        fleet_max_trips=0,
        budget_inr=1e9,
    )
    prob = dro.TwoStageDispatchProblem(
        base=base,
        demand_kl_scenarios=np.array([[500.0, 500.0]]),
        p_omega=np.array([1.0]),
        fleet_size=0,
        max_trips_per_tanker=0,
        alpha=0.95,
        lambda_risk=0.5,
        gamma_km=0.01,
        w_people=1.0,
        welfare_weights=np.array([1.0, 2.0]),
        equity_alpha=0.5,
        allow_synthetic_scenarios=True,
    )
    out = dro.solve_two_stage_dro_cvar(prob)
    assert out.get("success", False) is True


def test_omega_historical_slices_and_figures() -> None:
    import json
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    artifacts = root / "or_engine/omega/artifacts"
    bench_path = artifacts / "omega_dispatch_benchmark.json"
    assert bench_path.exists(), "Missing omega_dispatch_benchmark.json"

    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    assert bench.get("provenance", {}).get("historical_slices_loaded") is True

    policies = bench.get("policies", {})
    for key in ("historical_2015_2016", "historical_2018"):
        assert key in policies, f"Missing {key}"
        assert policies[key].get("status") == "computed_historical"

    exporter = root / "or_engine/omega/05_export_paper_figures.py"
    assert exporter.exists(), "Missing 05_export_paper_figures.py"
    subprocess.run([sys.executable, str(exporter)], check=True, cwd=str(root))

    assert (artifacts / "pareto_frontier.png").stat().st_size > 0
    assert (artifacts / "reservoir_shadow_prices.png").stat().st_size > 0
