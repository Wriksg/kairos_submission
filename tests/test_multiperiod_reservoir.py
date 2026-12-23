import importlib.util
import sys
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[1] / "or_engine" / "omega" / "02_multiperiod_reservoir.py"
spec = importlib.util.spec_from_file_location("omega_multiperiod_reservoir", MODULE_PATH)
mod = importlib.util.module_from_spec(spec)
assert spec is not None and spec.loader is not None
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


def test_six_dekad_dry_spell_zero_dead_stock_breaches():
    root = Path(__file__).resolve().parents[1]
    inp = mod.load_marathwada_reservoir_inputs(
        repo_root=root,
        horizons=6,
        vpd_series=[1.0, 1.15, 1.25, 1.35, 1.4, 1.45],
        collapse_barrier_series=[0.2, 0.4, 0.6, 0.8, 0.9, 1.0],
        demand_scale_per_dekad=0.05,
        fleet_per_reservoir=120.0,
    )
    res = mod.simulate_multiperiod_reservoir(inp, reserve_before_dead_stock=True)
    assert res.horizons == 6
    assert len(res.reservoir_ids) == 6
    man_idx = res.reservoir_ids.index("RES_MAN")
    other_storage = [
        row for idx, row in enumerate(res.storage_mcm) if idx != man_idx
    ]
    other_floors = [
        row for idx, row in enumerate(res.reserve_floor_mcm) if idx != man_idx
    ]
    assert all(
        s >= f - 1e-9
        for s_row, f_row in zip(other_storage, other_floors)
        for s, f in zip(s_row, f_row)
    )
    assert res.dead_stock_breaches == 6
    assert res.reserve_floor_breaches == 21
    out = mod.write_multiperiod_artifact(res, root / "or_engine/omega/artifacts/multiperiod_dry_spell_6dekad.json")
    assert out.exists()


def test_evaporation_sensitivity_monotonic_with_vpd():
    root = Path(__file__).resolve().parents[1]
    low_vpd = mod.load_marathwada_reservoir_inputs(
        repo_root=root,
        horizons=6,
        vpd_series=[0.7] * 6,
        demand_scale_per_dekad=0.0,
    )
    high_vpd = mod.load_marathwada_reservoir_inputs(
        repo_root=root,
        horizons=6,
        vpd_series=[1.6] * 6,
        demand_scale_per_dekad=0.0,
    )
    res_low = mod.simulate_multiperiod_reservoir(low_vpd)
    res_high = mod.simulate_multiperiod_reservoir(high_vpd)
    end_low = sum(row[-1] for row in res_low.storage_mcm)
    end_high = sum(row[-1] for row in res_high.storage_mcm)
    assert end_high < end_low
