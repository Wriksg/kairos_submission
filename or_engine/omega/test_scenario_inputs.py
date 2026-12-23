import numpy as np
import pytest

from or_engine.omega.scenario_inputs import validate_demand_scenarios


def test_accepts_valid_real_scenario_input():
    result = validate_demand_scenarios(
        np.array([[100.0, 200.0], [120.0, 240.0]]),
        np.array([0.5, 0.5]),
        expected_talukas=2,
        source="verified_external_demand_export",
        provenance="Test fixture representing externally supplied demand",
    )
    assert result.demand_kl.shape == (2, 2)
    assert np.isclose(result.probabilities.sum(), 1.0)
    assert result.is_synthetic is False


def test_rejects_synthetic_scenarios_by_default():
    with pytest.raises(ValueError, match="Synthetic scenarios are blocked"):
        validate_demand_scenarios(
            np.array([[100.0, 200.0]]),
            np.array([1.0]),
            expected_talukas=2,
            source="standin",
            provenance="Synthetic test data",
            is_synthetic=True,
        )


def test_allows_synthetic_scenarios_only_when_explicitly_enabled():
    result = validate_demand_scenarios(
        np.array([[100.0, 200.0]]),
        np.array([1.0]),
        expected_talukas=2,
        source="standin",
        provenance="Synthetic test data",
        is_synthetic=True,
        allow_synthetic=True,
    )
    assert result.is_synthetic is True


@pytest.mark.parametrize(
    "demand, probabilities, expected_talukas",
    [
        (np.array([100.0, 200.0]), np.array([1.0]), 2),
        (np.array([[100.0]]), np.array([1.0]), 2),
        (np.array([[100.0, -1.0]]), np.array([1.0]), 2),
        (np.array([[np.nan, 2.0]]), np.array([1.0]), 2),
        (np.array([[100.0, 200.0]]), np.array([0.4]), 2),
        (np.array([[100.0, 200.0]]), np.array([0.4]), 2),
    ],
)
def test_rejects_invalid_scenario_inputs(demand, probabilities, expected_talukas):
    with pytest.raises(ValueError):
        validate_demand_scenarios(
            demand,
            probabilities,
            expected_talukas=expected_talukas,
            source="test",
            provenance="Invalid test fixture",
        )


def test_rejects_probabilities_that_do_not_sum_to_one():
    with pytest.raises(ValueError, match="sum to 1"):
        validate_demand_scenarios(
            np.array([[100.0, 200.0], [120.0, 240.0]]),
            np.array([0.4, 0.4]),
            expected_talukas=2,
            source="test",
            provenance="Invalid probability fixture",
        )


def test_validated_arrays_are_read_only():
    result = validate_demand_scenarios(
        np.array([[100.0, 200.0]]),
        np.array([1.0]),
        expected_talukas=2,
        source="test",
        provenance="Read-only fixture",
    )
    assert not result.demand_kl.flags.writeable
    assert not result.probabilities.flags.writeable
