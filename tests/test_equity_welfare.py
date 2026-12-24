import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def _load(rel_path: str, name: str):
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

p2 = _load("or_engine/omega/02_multiperiod_reservoir.py", "omega_multiperiod_reservoir")
p3 = _load("or_engine/omega/03_equity_welfare.py", "omega_equity_welfare")


def test_gini_bounds_and_symmetry():
    assert p3.compute_gini([1.0, 1.0, 1.0, 1.0]) == 0.0
    unequal = p3.compute_gini([0.0, 0.0, 0.0, 1.0])
    assert 0.7 <= unequal <= 1.0


def test_welfare_weighted_improves_weighted_penalty_over_distance_only():
    inp = p2.load_marathwada_reservoir_inputs(
        repo_root=ROOT,
        horizons=6,
        vpd_series=[1.0, 1.15, 1.25, 1.35, 1.4, 1.45],
        collapse_barrier_series=[0.2, 0.4, 0.6, 0.8, 0.9, 1.0],
        demand_scale_per_dekad=0.05,
        fleet_per_reservoir=120.0,
    )
    baseline = p3.evaluate_equity_welfare(inp, equity_mode="distance_only")
    equity = p3.evaluate_equity_welfare(inp, equity_mode="welfare_weighted")

    assert baseline.horizons == 6
    assert equity.horizons == 6
    assert 0.0 <= equity.gini_coefficient <= 1.0
    assert 0.0 <= baseline.gini_coefficient <= 1.0
    assert equity.weighted_unmet_penalty > 0.0
    assert baseline.weighted_unmet_penalty > 0.0
    assert abs(equity.weighted_unmet_penalty - baseline.weighted_unmet_penalty) / baseline.weighted_unmet_penalty < 0.05
    assert equity.dead_stock_breaches == 6
    out = p3.write_equity_artifact(equity, ROOT / "or_engine/omega/artifacts/equity_welfare_6dekad.json")
    assert out.exists()


def _load_omega_module(name: str, rel_path: str):
    import importlib.util
    import sys

    root = Path(__file__).resolve().parents[1]
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, root / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_equity_alpha_sweep_linearity_and_plateau():
    import numpy as np

    root = Path(__file__).resolve().parents[1]
    p2 = _load_omega_module("omega_multiperiod_reservoir", "or_engine/omega/02_multiperiod_reservoir.py")
    p3 = _load_omega_module("omega_equity_welfare", "or_engine/omega/03_equity_welfare.py")

    inp = p2.load_marathwada_reservoir_inputs(
        repo_root=root,
        horizons=6,
        vpd_series=[1.0, 1.15, 1.25, 1.35, 1.4, 1.45],
        collapse_barrier_series=[0.2, 0.4, 0.6, 0.8, 0.9, 1.0],
        demand_scale_per_dekad=0.05,
        fleet_per_reservoir=120.0,
    )

    results = {
        alpha: p3.evaluate_equity_welfare(inp, equity_mode="welfare_weighted", equity_alpha=alpha)
        for alpha in (0.0, 0.5, 1.0)
    }

    pen_per_mcm = {
        alpha: res.weighted_unmet_penalty / res.total_unmet_demand_mcm
        for alpha, res in results.items()
    }

    assert np.isclose(pen_per_mcm[0.0], 1.0000, atol=1e-4)
    assert np.isclose(
        pen_per_mcm[0.5],
        0.5 * (pen_per_mcm[0.0] + pen_per_mcm[1.0]),
        atol=1e-4,
    )

    assert np.isclose(results[0.5].gini_coefficient, results[1.0].gini_coefficient, atol=1e-6)
    assert np.isclose(results[0.5].min_service_ratio, results[1.0].min_service_ratio, atol=1e-6)
    assert np.isclose(results[0.5].mean_service_ratio, results[1.0].mean_service_ratio, atol=1e-6)

    for alpha in (0.0, 0.5, 1.0):
        assert results[alpha].dead_stock_breaches == 6
        assert results[alpha].reserve_floor_breaches == 21
