import pytest

from backend.milp_optimizer import (
    SYNTHETIC_PROVENANCE_FLAG,
    normalize_reservoir_id,
    solve_relief_dispatch,
    verify_hard_constraints,
)
from backend.milp_production_adapter import build_production_dispatch_problem
from backend.operational_data_audit import audit_operational_data
from backend.world_model import KairosWorldModel


@pytest.fixture(scope="module")
def world_model():
    return KairosWorldModel(default_base_year=2023)


def test_reservoir_id_normalization_variants():
    assert normalize_reservoir_id("lower_terna") == "RES_TER"
    assert normalize_reservoir_id("lower terna") == "RES_TER"
    assert normalize_reservoir_id("jayakwadi") == "RES_JAY"
    assert normalize_reservoir_id("RES_JAY") == "RES_JAY"


def test_production_adapter_solves_and_satisfies_constraints(world_model):
    prob = build_production_dispatch_problem(
        world_model=world_model,
        horizon="flash_20d",
        base_year=2023,
        base_dekad=36,
        rain_delta=-30.0,
        temp_delta=2.0,
        use_dro=False,
    )
    assert len(prob.taluka_ids) == 76
    assert all(tid.startswith("MH_") for tid in prob.taluka_ids)
    assert prob.reservoir_ids == ["RES_JAY", "RES_YEL", "RES_MAJ", "RES_MAN", "RES_TER", "RES_VIS"]
    assert prob.provenance != SYNTHETIC_PROVENANCE_FLAG

    sol = solve_relief_dispatch(prob)
    checks = verify_hard_constraints(prob, sol)
    assert all(checks.values()), f"Constraint failure: {checks}"


def test_seasonal_dro_blocked_by_default_and_flash_dro_monotone(world_model):
    with pytest.raises(ValueError, match="use_dro=True is blocked"):
        build_production_dispatch_problem(
            world_model=world_model,
            horizon="seasonal_1m",
            base_year=2023,
            base_dekad=36,
            use_dro=True,
        )
    with pytest.raises(ValueError, match="use_dro=True is blocked"):
        build_production_dispatch_problem(
            world_model=world_model,
            horizon="seasonal_3m",
            base_year=2023,
            base_dekad=36,
            use_dro=True,
        )

    nom = build_production_dispatch_problem(
        world_model=world_model, horizon="flash_20d", base_year=2023, base_dekad=36, use_dro=False
    )
    dro = build_production_dispatch_problem(
        world_model=world_model, horizon="flash_20d", base_year=2023, base_dekad=36, use_dro=True
    )
    assert (dro.p_sev_synthetic >= nom.p_sev_synthetic - 1e-12).all()
    assert (dro.p_mod_synthetic >= nom.p_mod_synthetic - 1e-12).all()


def test_metadata_meta_json_clears_standin_warning():
    report = audit_operational_data(".")
    prov = next(c for c in report["checks"] if c["name"] == "static_data_provenance")
    assert "placeholder or stand-in" not in prov["detail"].lower()
