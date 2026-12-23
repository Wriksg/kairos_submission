"""Validated scenario input boundary for Pillar 1.

This module accepts externally produced demand scenarios. It does not
generate forecasts, infer demand from soil moisture, or implement
Wasserstein DRO.

Operational use requires an explicitly identified, verified source.
Synthetic stand-in scenarios are rejected by default.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ScenarioInput:
    demand_kl: np.ndarray
    probabilities: np.ndarray
    provenance: str
    source: str
    is_synthetic: bool


def validate_demand_scenarios(
    demand_kl: np.ndarray,
    probabilities: np.ndarray,
    *,
    expected_talukas: int,
    source: str,
    provenance: str,
    is_synthetic: bool = False,
    allow_synthetic: bool = False,
) -> ScenarioInput:
    """Validate an (S, T) scenario-demand matrix and its probabilities.

    Demand units are kL per planning period. The caller is responsible
    for ensuring that the source data genuinely represents demand,
    rather than physical soil-moisture or VPD forecast summaries.
    """
    demand = np.asarray(demand_kl, dtype=float)
    probs = np.asarray(probabilities, dtype=float)

    if demand.ndim != 2:
        raise ValueError("demand_kl must have shape (scenarios, talukas)")
    if demand.shape[0] < 1:
        raise ValueError("At least one scenario is required")
    if demand.shape[1] != expected_talukas:
        raise ValueError(
            f"Expected {expected_talukas} talukas; got {demand.shape[1]}"
        )
    if not np.all(np.isfinite(demand)):
        raise ValueError("Scenario demand must contain only finite values")
    if np.any(demand < 0):
        raise ValueError("Scenario demand cannot be negative")

    if probs.shape != (demand.shape[0],):
        raise ValueError("probabilities must have shape (number of scenarios,)")
    if not np.all(np.isfinite(probs)) or np.any(probs < 0):
        raise ValueError("Scenario probabilities must be finite and non-negative")
    if not np.isclose(probs.sum(), 1.0, rtol=0.0, atol=1e-9):
        raise ValueError("Scenario probabilities must sum to 1")

    if not isinstance(source, str) or not source.strip():
        raise ValueError("A non-empty scenario source identifier is required")
    if not isinstance(provenance, str) or not provenance.strip():
        raise ValueError("A non-empty provenance description is required")

    if is_synthetic and not allow_synthetic:
        raise ValueError(
            "Synthetic scenarios are blocked for operational use. "
            "Set allow_synthetic=True only for tests or benchmarks."
        )

    demand = demand.copy()
    probs = probs.copy()
    demand.setflags(write=False)
    probs.setflags(write=False)

    return ScenarioInput(
        demand_kl=demand,
        probabilities=probs,
        provenance=provenance.strip(),
        source=source.strip(),
        is_synthetic=bool(is_synthetic),
    )
