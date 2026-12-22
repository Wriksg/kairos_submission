import pytest

from backend.reservoir_dynamics import (
    MODEL_STATUS,
    simulate_reservoir_storage,
)


def day(date="2026-12-22", **overrides):
    values = {
        "date": date,
        "inflow_mcm": 10.0,
        "rainfall_mcm": 2.0,
        "withdrawals_mcm": 3.0,
        "evaporation_mcm": 1.0,
        "releases_mcm": 2.0,
        "provenance": {
            "inflow_mcm": "ESTIMATED",
            "rainfall_mcm": "SYNTHETIC",
            "withdrawals_mcm": "MEASURED",
            "evaporation_mcm": "ESTIMATED",
            "releases_mcm": "MEASURED",
        },
        "sources": {
            "inflow_mcm": "catchment model",
            "rainfall_mcm": "scenario assumption",
            "withdrawals_mcm": "operator record",
            "evaporation_mcm": "estimated loss",
            "releases_mcm": "release register",
        },
    }
    values.update(overrides)
    return values


def simulate(initial, capacity, days):
    return simulate_reservoir_storage(
        initial,
        capacity,
        days,
        initial_storage_provenance="MEASURED",
        initial_storage_source="verified storage observation",
    )


def test_calculates_daily_water_balance_and_mixed_provenance():
    result = simulate(100, 200, [day()])
    row = result["days"][0]

    assert row["ending_storage_mcm"] == 106
    assert result["final_storage_mcm"] == 106
    assert result["complete"] is True
    assert result["model_status"] == MODEL_STATUS
    assert result["initial_storage_provenance"] == "MEASURED"
    assert row["provenance"]["inflow_mcm"] == "ESTIMATED"
    assert row["provenance"]["rainfall_mcm"] == "SYNTHETIC"


def test_records_spill_above_capacity():
    result = simulate(95, 100, [day(inflow_mcm=20)])
    assert result["days"][0]["ending_storage_mcm"] == 100
    assert result["days"][0]["spill_mcm"] == 11


def test_missing_component_makes_storage_unknown():
    result = simulate(100, 200, [day(inflow_mcm=None)])
    row = result["days"][0]

    assert row["ending_storage_mcm"] is None
    assert row["status"] == "INCOMPLETE"
    assert "inflow_mcm" in row["missing_components"]
    assert result["final_storage_mcm"] is None
    assert result["complete"] is False


def test_unknown_storage_propagates_to_later_days():
    result = simulate(
        100, 200,
        [day(inflow_mcm=None), day(date="2026-12-23")],
    )
    assert result["days"][1]["starting_storage_mcm"] is None
    assert result["days"][1]["ending_storage_mcm"] is None
    assert "previous_storage_unknown" in (
        result["days"][1]["missing_components"]
    )


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), True])
def test_rejects_invalid_initial_storage(value):
    with pytest.raises(ValueError):
        simulate(value, 200, [])


def test_rejects_initial_storage_above_capacity():
    with pytest.raises(ValueError):
        simulate(201, 200, [])


def test_rejects_negative_daily_component():
    with pytest.raises(ValueError):
        simulate(100, 200, [day(withdrawals_mcm=-1)])


def test_rejects_balance_that_would_make_storage_negative():
    with pytest.raises(ValueError, match="negative storage"):
        simulate(2, 200, [day(
            inflow_mcm=0,
            rainfall_mcm=0,
            withdrawals_mcm=5,
            evaporation_mcm=0,
            releases_mcm=0,
        )])


def test_empty_horizon_is_complete():
    result = simulate(100, 200, [])
    assert result["days"] == []
    assert result["final_storage_mcm"] == 100
    assert result["complete"] is True


@pytest.mark.parametrize("bad_date", ["22-12-2026", "2026-02-30", None])
def test_rejects_invalid_dates(bad_date):
    with pytest.raises(ValueError, match="date"):
        simulate(100, 200, [day(date=bad_date)])


def test_rejects_duplicate_or_out_of_order_dates():
    with pytest.raises(ValueError, match="chronological"):
        simulate(
            100, 200,
            [day(), day(date="2026-12-22")],
        )


def test_rejects_missing_provenance_for_supplied_component():
    record = day()
    del record["provenance"]["inflow_mcm"]

    with pytest.raises(ValueError, match="provenance and sources"):
        simulate(100, 200, [record])


def test_rejects_unknown_provenance_label():
    record = day()
    record["provenance"]["inflow_mcm"] = "GUESSED"

    with pytest.raises(ValueError, match="provenance must be one of"):
        simulate(100, 200, [record])


def test_rejects_empty_source_description():
    record = day()
    record["sources"]["inflow_mcm"] = " "

    with pytest.raises(ValueError, match="source must be non-empty"):
        simulate(100, 200, [record])


def test_missing_flow_does_not_require_fabricated_provenance():
    record = day(inflow_mcm=None)
    del record["provenance"]["inflow_mcm"]
    del record["sources"]["inflow_mcm"]

    result = simulate(100, 200, [record])
    assert result["days"][0]["ending_storage_mcm"] is None
    assert "inflow_mcm" in result["days"][0]["missing_components"]
def test_generic_period_simulation_returns_periods_not_days():
    from backend.reservoir_dynamics import simulate_reservoir_storage_periods

    result = simulate_reservoir_storage_periods(
        100,
        200,
        [
            day(date="2026-12-10"),
            day(date="2026-12-20"),
            day(date="2026-12-30"),
        ],
        initial_storage_provenance="MEASURED",
        initial_storage_source="verified storage observation",
    )

    assert len(result["periods"]) == 3
    assert "days" not in result
    assert result["periods"][0]["ending_storage_mcm"] == 106
    assert result["periods"][1]["ending_storage_mcm"] == 112
    assert result["periods"][2]["ending_storage_mcm"] == 118


def test_generic_period_simulation_preserves_incomplete_status():
    from backend.reservoir_dynamics import simulate_reservoir_storage_periods

    result = simulate_reservoir_storage_periods(
        100,
        200,
        [day(date="2026-12-10", inflow_mcm=None)],
        initial_storage_provenance="MEASURED",
        initial_storage_source="verified storage observation",
    )

    assert result["periods"][0]["status"] == "INCOMPLETE"
    assert result["periods"][0]["ending_storage_mcm"] is None
    assert result["final_storage_mcm"] is None
    assert result["complete"] is False