"""Transparent reservoir water-balance scenarios.

Independent of the production optimizer. Results are scenarios,
not operational forecasts.
"""
from __future__ import annotations

import math
from datetime import date
from typing import Any


MODEL_STATUS = "SCENARIO_NOT_OPERATIONAL_FORECAST"
PROVENANCE_TYPES = {"MEASURED", "ESTIMATED", "SYNTHETIC"}

FLOW_COMPONENTS = (
    "inflow_mcm",
    "rainfall_mcm",
    "withdrawals_mcm",
    "evaporation_mcm",
    "releases_mcm",
)


def _nonnegative_finite(value: Any, field: str) -> float:
    """Return a finite, nonnegative number or raise ValueError."""
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a finite nonnegative number")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"{field} must be a finite nonnegative number"
        ) from None
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{field} must be a finite nonnegative number")
    return number


def _validate_provenance(
    provenance: Any, sources: Any, components: set[str], field: str
) -> tuple[dict[str, str], dict[str, str]]:
    """Validate provenance labels and source descriptions."""
    if not isinstance(provenance, dict) or not isinstance(sources, dict):
        raise ValueError(f"{field} provenance and sources must be dictionaries")

    allowed = set(FLOW_COMPONENTS) | {"initial_storage"}
    if (
        not components.issubset(provenance)
        or not components.issubset(sources)
        or not set(provenance).issubset(allowed)
        or not set(sources).issubset(allowed)
    ):
        raise ValueError(
            f"{field} provenance and sources must cover supplied components"
        )

    clean_provenance = {}
    clean_sources = {}

    for component in components:
        label = provenance[component]
        source = sources[component]

        if label not in PROVENANCE_TYPES:
            raise ValueError(
                f"{field}.{component} provenance must be one of "
                f"{sorted(PROVENANCE_TYPES)}"
            )
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f"{field}.{component} source must be non-empty")

        clean_provenance[component] = label
        clean_sources[component] = source.strip()

    return clean_provenance, clean_sources


def _validate_date(value: Any, index: int) -> date:
    if not isinstance(value, str):
        raise ValueError(f"daily_inputs[{index}].date must use YYYY-MM-DD")
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        raise ValueError(
            f"daily_inputs[{index}].date must use YYYY-MM-DD"
        ) from None
    if parsed.isoformat() != value:
        raise ValueError(f"daily_inputs[{index}].date must use YYYY-MM-DD")
    return parsed


def simulate_reservoir_storage(
    initial_storage_mcm: float,
    capacity_mcm: float,
    daily_inputs: list[dict[str, Any]],
    *,
    initial_storage_provenance: str,
    initial_storage_source: str,
) -> dict[str, Any]:
    """Simulate daily storage with explicit, component-level provenance.

    Every supplied flow requires its own provenance label and source.
    Missing flow values remain unknown, and unknown storage propagates.
    Excess water is recorded as spill. Negative storage is rejected.
    """
    initial = _nonnegative_finite(
        initial_storage_mcm, "initial_storage_mcm"
    )
    capacity = _nonnegative_finite(capacity_mcm, "capacity_mcm")

    if capacity <= 0:
        raise ValueError("capacity_mcm must be greater than zero")
    if initial > capacity:
        raise ValueError("initial_storage_mcm exceeds capacity_mcm")

    initial_prov, initial_src = _validate_provenance(
        {"initial_storage": initial_storage_provenance},
        {"initial_storage": initial_storage_source},
        {"initial_storage"},
        "initial_storage",
    )

    if not isinstance(daily_inputs, list):
        raise ValueError("daily_inputs must be a list")

    current_storage: float | None = initial
    previous_date = None
    results = []

    for index, day in enumerate(daily_inputs):
        if not isinstance(day, dict):
            raise ValueError(f"daily_inputs[{index}] must be a dictionary")

        current_date = _validate_date(day.get("date"), index)
        if previous_date is not None and current_date <= previous_date:
            raise ValueError("daily input dates must be unique and chronological")
        previous_date = current_date

        flows: dict[str, float | None] = {}
        missing = []

        for component in FLOW_COMPONENTS:
            value = day.get(component)
            if value is None:
                flows[component] = None
                missing.append(component)
            else:
                flows[component] = _nonnegative_finite(
                    value, f"daily_inputs[{index}].{component}"
                )

        supplied = {key for key, value in flows.items() if value is not None}
        provenance, sources = _validate_provenance(
            day.get("provenance"),
            day.get("sources"),
            supplied,
            f"daily_inputs[{index}]",
        )

        start_storage = current_storage
        spill = 0.0
        end_storage: float | None = None

        if current_storage is None:
            missing.append("previous_storage_unknown")
        elif not missing:
            raw_end = (
                current_storage
                + flows["inflow_mcm"]
                + flows["rainfall_mcm"]
                - flows["withdrawals_mcm"]
                - flows["evaporation_mcm"]
                - flows["releases_mcm"]
            )
            if raw_end < 0:
                raise ValueError(
                    f"daily_inputs[{index}] would produce negative storage"
                )
            spill = max(0.0, raw_end - capacity)
            end_storage = min(raw_end, capacity)

        current_storage = end_storage

        results.append({
            "date": current_date.isoformat(),
            "starting_storage_mcm": start_storage,
            **flows,
            "provenance": provenance,
            "sources": sources,
            "spill_mcm": spill if end_storage is not None else None,
            "ending_storage_mcm": end_storage,
            "status": "COMPLETE" if end_storage is not None else "INCOMPLETE",
            "missing_components": missing,
        })

    return {
        "model_status": MODEL_STATUS,
        "initial_storage_mcm": initial,
        "initial_storage_provenance": initial_prov["initial_storage"],
        "initial_storage_source": initial_src["initial_storage"],
        "capacity_mcm": capacity,
        "final_storage_mcm": current_storage,
        "complete": all(row["status"] == "COMPLETE" for row in results),
        "days": results,
    }
def simulate_reservoir_storage_periods(
    initial_storage_mcm: float,
    capacity_mcm: float,
    period_inputs: list[dict[str, Any]],
    *,
    initial_storage_provenance: str,
    initial_storage_source: str,
) -> dict[str, Any]:
    """Simulate reservoir storage over arbitrary chronological periods.

    Each flow value represents the total volume for that period in MCM.
    The period date is its representative date, such as its ending date.

    Missing flow values remain unknown, and unknown storage propagates.
    Results are scenarios, not operational forecasts.
    """
    result = simulate_reservoir_storage(
        initial_storage_mcm,
        capacity_mcm,
        period_inputs,
        initial_storage_provenance=initial_storage_provenance,
        initial_storage_source=initial_storage_source,
    )

    result["periods"] = result.pop("days")
    return result