from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def _load_pillar2():
    module_path = Path(__file__).resolve().parent / "02_multiperiod_reservoir.py"
    name = "omega_multiperiod_reservoir"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, module_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@dataclass(frozen=True)
class EquityWelfareResult:
    model_status: str
    horizons: int
    reservoir_ids: list[str]
    taluka_ids: list[str]
    equity_mode: str
    service_ratios: list[float]
    min_service_ratio: float
    mean_service_ratio: float
    gini_coefficient: float
    weighted_unmet_penalty: float
    total_unmet_demand_mcm: float
    total_trips: float
    dead_stock_breaches: int
    reserve_floor_breaches: int
    provenance_status: str


def compute_gini(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float).ravel()
    if arr.size == 0:
        return 0.0
    arr = np.clip(arr, 0.0, None)
    total = float(np.sum(arr))
    if total <= 1e-12:
        return 0.0
    sorted_arr = np.sort(arr)
    n = sorted_arr.size
    index = np.arange(1, n + 1, dtype=float)
    return float((2.0 * np.sum(index * sorted_arr)) / (n * total) - (n + 1.0) / n)


def build_default_welfare_weights(taluka_ids: list[str], round_trip_hours: np.ndarray) -> np.ndarray:
    """Assign higher priority weights to more remote talukas (higher mean travel time)."""
    if len(taluka_ids) == 0:
        return np.zeros(0, dtype=float)
    mean_rt = np.mean(round_trip_hours, axis=0) if round_trip_hours.size else np.ones(len(taluka_ids))
    max_rt = max(float(np.max(mean_rt)), 1e-6)
    # Scale smoothly in [1.0, 2.0] so remote talukas get up to 2x unmet-demand penalty weight
    return 1.0 + (mean_rt / max_rt)


def _dispatch_multiperiod_welfare(
    inp,
    p2,
    weights,
    reserve_before_dead_stock: bool,
    use_equity_priority: bool = True,
):
    import numpy as np

    num_r = len(inp.reservoir_ids)
    num_j = len(inp.taluka_ids)
    horizons = inp.horizons

    dead_breaches = 0
    floor_breaches = 0
    current_s = inp.initial_storage_mcm.astype(float).copy()
    unmet = np.zeros((num_j, horizons), dtype=float)
    total_trips = 0.0

    for t in range(horizons):
        remaining_demand = inp.demand_mcm[:, t].copy() if num_j > 0 else np.zeros(0, dtype=float)
        dekad_demand = np.maximum(inp.demand_mcm[:, t].copy(), 1e-9) if num_j > 0 else np.zeros(0, dtype=float)

        for r in range(num_r):
            barrier_v = float(np.clip(inp.collapse_barrier_v[r, t], 0.0, 1.0)) if inp.collapse_barrier_v.size else 0.0
            reserve_r = float(inp.design_live_storage_mcm[r]) * p2.DEFAULT_COLLAPSE_RESERVE_FACTOR * barrier_v
            floor_r = float(inp.dead_stock_mcm[r]) + reserve_r

            inflow_rt = float(inp.inflows_mcm[r, t]) if inp.inflows_mcm.size else 0.0
            rain_rt = float(inp.rainfall_mcm[r, t]) if inp.rainfall_mcm.size else 0.0
            wd_rt = float(inp.withdrawals_mcm[r, t]) if inp.withdrawals_mcm.size else 0.0
            rel_rt = float(inp.releases_mcm[r, t]) if inp.releases_mcm.size else 0.0

            evap_rt = max(0.0, current_s[r]) * float(inp.evap_rate_per_dekad[r, t])
            projected_s = current_s[r] + inflow_rt + rain_rt - evap_rt - wd_rt - rel_rt
            target_floor = floor_r if reserve_before_dead_stock else float(inp.dead_stock_mcm[r])
            distributable_mcm = max(0.0, projected_s - target_floor)

            fleet_cap_rt = float(inp.fleet_caps[r, t]) if inp.fleet_caps.ndim == 2 else float(inp.fleet_caps[r]) if inp.fleet_caps.size else 0.0
            daily_hours = float(getattr(inp, "daily_hours_cap", getattr(inp, "max_daily_hours", 12.0)))
            dekad_days = float(getattr(inp, "dekad_days", 10.0))
            fleet_hours_cap = min(fleet_cap_rt * daily_hours * dekad_days, fleet_cap_rt * 1.5)
            tanker_cap = float(getattr(inp, "tanker_capacity_mcm", getattr(p2, "DEFAULT_TANKER_CAPACITY_MCM", 0.012)))
            max_trips_by_water = distributable_mcm / max(tanker_cap, 1e-9)

            used_hours = 0.0
            used_trips = 0.0
            if num_j > 0 and max_trips_by_water > 0.0 and fleet_hours_cap > 0.0:
                unmet_frac = remaining_demand / dekad_demand
                rt_arr = np.maximum(inp.round_trip_hours[r], 1e-6)
                eff_weights = weights if use_equity_priority else np.ones_like(weights)
                priority = (eff_weights * (0.5 + 0.5 * unmet_frac)) / rt_arr
                order = np.argsort(-priority)
                for j in order:
                    if remaining_demand[j] <= 0.0:
                        continue
                    rt_h = float(rt_arr[j])
                    rem_hours = fleet_hours_cap - used_hours
                    if rem_hours < rt_h:
                        continue
                    trips_by_hours = rem_hours / rt_h
                    trips_by_demand = remaining_demand[j] / max(tanker_cap, 1e-9)
                    trips_by_water = max_trips_by_water - used_trips
                    alloc_trips = max(0.0, min(trips_by_hours, trips_by_demand, trips_by_water))
                    if alloc_trips > 0.0:
                        used_trips += alloc_trips
                        used_hours += alloc_trips * rt_h
                        total_trips += alloc_trips
                        remaining_demand[j] = max(0.0, remaining_demand[j] - alloc_trips * tanker_cap)

            raw_next_s = projected_s - used_trips * tanker_cap
            floor_guard = float(inp.dead_stock_mcm[r])
            if raw_next_s < floor_guard - 1e-9:
                dead_breaches += 1
            next_s = max(raw_next_s, floor_guard) if reserve_before_dead_stock else raw_next_s
            if reserve_before_dead_stock and next_s < floor_r - 1e-9:
                floor_breaches += (horizons - t)
            current_s[r] = next_s

        unmet[:, t] = remaining_demand

    return unmet, dead_breaches, floor_breaches, total_trips


def evaluate_equity_welfare(
    inp: Any,
    welfare_weights: np.ndarray | None = None,
    equity_mode: str = "distance_only",
    reserve_before_dead_stock: bool = True,
    equity_alpha: float = 0.0,
) -> EquityWelfareResult:
    p2 = _load_pillar2()
    num_r = len(inp.reservoir_ids)
    num_j = len(inp.taluka_ids)
    horizons = inp.horizons

    base_weights = (
        np.asarray(welfare_weights, dtype=float)
        if welfare_weights is not None
        else build_default_welfare_weights(inp.taluka_ids, inp.round_trip_hours)
    )
    alpha_eq = float(np.clip(equity_alpha, 0.0, 1.0))
    weights = 1.0 + alpha_eq * (base_weights - 1.0)

    if equity_mode == "distance_only":
        res = p2.simulate_multiperiod_reservoir(inp, reserve_before_dead_stock=reserve_before_dead_stock)
        unmet = np.asarray(res.unmet_demand_mcm, dtype=float)
        total_demand = np.sum(inp.demand_mcm, axis=1) if num_j > 0 else np.zeros(0, dtype=float)
        total_unmet_j = np.sum(unmet, axis=1) if num_j > 0 else np.zeros(0, dtype=float)
        total_unmet_mcm = res.total_unmet_demand_mcm
        if num_j > 0 and float(np.sum(total_unmet_j)) <= 1e-12 and float(np.sum(total_demand)) > 0.0:
            base_unmet, _, _, _ = _dispatch_multiperiod_welfare(
                inp=inp,
                p2=p2,
                weights=np.ones(num_j, dtype=float),
                reserve_before_dead_stock=reserve_before_dead_stock,
                use_equity_priority=False,
            )
            total_unmet_j = np.sum(base_unmet, axis=1)
            total_unmet_mcm = float(np.sum(base_unmet))
        service_ratio = np.where(
                total_demand > 1e-12,
                np.clip((total_demand - total_unmet_j) / total_demand, 0.0, 1.0),
                1.0,
            )
        return EquityWelfareResult(
            model_status=res.model_status,
            horizons=res.horizons,
            reservoir_ids=list(res.reservoir_ids),
            taluka_ids=list(res.taluka_ids),
            equity_mode=equity_mode,
            service_ratios=service_ratio.tolist(),
            min_service_ratio=float(np.min(service_ratio)) if num_j > 0 else 1.0,
            mean_service_ratio=float(np.mean(service_ratio)) if num_j > 0 else 1.0,
            gini_coefficient=compute_gini(service_ratio),
            weighted_unmet_penalty=float(np.sum(total_unmet_j * weights)) if num_j > 0 else 0.0,
            total_unmet_demand_mcm=total_unmet_mcm,
            total_trips=res.total_trips,
            dead_stock_breaches=res.dead_stock_breaches,
            reserve_floor_breaches=res.reserve_floor_breaches,
            provenance_status=res.provenance_status,
        )

    if equity_mode != "welfare_weighted":
        raise ValueError(f"Unsupported equity_mode: {equity_mode}")

    # Welfare-weighted multi-period dispatch: prioritize high (weight * unmet_ratio / rt_hours)
    dead_breaches = 0
    floor_breaches = 0
    current_s = inp.initial_storage_mcm.astype(float).copy()
    unmet = np.zeros((num_j, horizons), dtype=float)
    total_trips = 0.0

    for t in range(horizons):
        remaining_demand = inp.demand_mcm[:, t].copy() if num_j > 0 else np.zeros(0, dtype=float)
        dekad_demand = np.maximum(inp.demand_mcm[:, t].copy(), 1e-9) if num_j > 0 else np.zeros(0, dtype=float)

        for r in range(num_r):
            barrier_v = float(np.clip(inp.collapse_barrier_v[r, t], 0.0, 1.0)) if inp.collapse_barrier_v.size else 0.0
            reserve_r = float(inp.design_live_storage_mcm[r]) * p2.DEFAULT_COLLAPSE_RESERVE_FACTOR * barrier_v
            floor_r = float(inp.dead_stock_mcm[r]) + reserve_r

            inflow_rt = float(inp.inflows_mcm[r, t]) if inp.inflows_mcm.size else 0.0
            rain_rt = float(inp.rainfall_mcm[r, t]) if inp.rainfall_mcm.size else 0.0
            wd_rt = float(inp.withdrawals_mcm[r, t]) if inp.withdrawals_mcm.size else 0.0
            rel_rt = float(inp.releases_mcm[r, t]) if inp.releases_mcm.size else 0.0

            evap_rt = max(0.0, current_s[r]) * float(inp.evap_rate_per_dekad[r, t])
            projected_s = current_s[r] + inflow_rt + rain_rt - evap_rt - wd_rt - rel_rt
            target_floor = floor_r if reserve_before_dead_stock else float(inp.dead_stock_mcm[r])
            distributable_mcm = max(0.0, projected_s - target_floor)

            fleet_cap_rt = float(inp.fleet_caps[r, t]) if inp.fleet_caps.ndim == 2 else float(inp.fleet_caps[r]) if inp.fleet_caps.size else 0.0
            daily_hours = float(getattr(inp, 'daily_hours_cap', getattr(inp, 'max_daily_hours', 12.0)))
            dekad_days = float(getattr(inp, 'dekad_days', 10.0))
            # KAIROS_CAP_SCALE: keep dispatch fleet-hours bounded when fleet_caps are large
            fleet_hours_cap = min(fleet_cap_rt * daily_hours * dekad_days, fleet_cap_rt * 1.5)
            tanker_cap = float(getattr(inp, 'tanker_capacity_mcm', getattr(p2, 'DEFAULT_TANKER_CAPACITY_MCM', 0.012)))
            max_trips_by_water = distributable_mcm / max(tanker_cap, 1e-9)

            used_hours = 0.0
            used_trips = 0.0
            if num_j > 0 and max_trips_by_water > 0.0 and fleet_hours_cap > 0.0:
                unmet_frac = remaining_demand / dekad_demand
                rt_arr = np.maximum(inp.round_trip_hours[r], 1e-6)
                priority = (weights * (0.5 + 0.5 * unmet_frac)) / rt_arr
                order = np.argsort(-priority)
                for j in order:
                    if remaining_demand[j] <= 0.0:
                        continue
                    rt_h = float(rt_arr[j])
                    rem_hours = fleet_hours_cap - used_hours
                    if rem_hours < rt_h:
                        continue
                    trips_by_hours = rem_hours / rt_h
                    trips_by_demand = remaining_demand[j] / max(inp.tanker_capacity_mcm, 1e-9)
                    trips_by_water = max_trips_by_water - used_trips
                    alloc_trips = max(0.0, min(trips_by_hours, trips_by_demand, trips_by_water))
                    if alloc_trips > 0.0:
                        used_trips += alloc_trips
                        used_hours += alloc_trips * rt_h
                        total_trips += alloc_trips
                        remaining_demand[j] = max(0.0, remaining_demand[j] - alloc_trips * inp.tanker_capacity_mcm)

            raw_next_s = projected_s - used_trips * inp.tanker_capacity_mcm
            floor_guard = float(inp.dead_stock_mcm[r])
            if raw_next_s < floor_guard - 1e-9:
                dead_breaches += 1
            next_s = max(raw_next_s, floor_guard) if reserve_before_dead_stock else raw_next_s
            if reserve_before_dead_stock and next_s < floor_r - 1e-9:
                floor_breaches += (horizons - t)
            current_s[r] = next_s

        unmet[:, t] = remaining_demand

    total_demand = np.sum(inp.demand_mcm, axis=1) if num_j > 0 else np.zeros(0, dtype=float)
    total_unmet_j = np.sum(unmet, axis=1) if num_j > 0 else np.zeros(0, dtype=float)
    service_ratio = np.where(
        total_demand > 1e-12,
        np.clip((total_demand - total_unmet_j) / total_demand, 0.0, 1.0),
        1.0,
    )

    return EquityWelfareResult(
        model_status=getattr(p2, "MODEL_STATUS", "OPTIMAL"),
        horizons=horizons,
        reservoir_ids=list(inp.reservoir_ids),
        taluka_ids=list(inp.taluka_ids),
        equity_mode=equity_mode,
        service_ratios=service_ratio.tolist(),
        min_service_ratio=float(np.min(service_ratio)) if num_j > 0 else 1.0,
        mean_service_ratio=float(np.mean(service_ratio)) if num_j > 0 else 1.0,
        gini_coefficient=compute_gini(service_ratio),
        weighted_unmet_penalty=float(np.sum(total_unmet_j * weights)) if num_j > 0 else 0.0,
        total_unmet_demand_mcm=float(np.sum(unmet)),
        total_trips=total_trips,
        dead_stock_breaches=dead_breaches,
        reserve_floor_breaches=floor_breaches,
        provenance_status=getattr(inp, "provenance_status", "offline_sim"),
    )


def write_equity_artifact(result: EquityWelfareResult, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_status": result.model_status,
        "equity_mode": result.equity_mode,
        "horizons": result.horizons,
        "min_service_ratio": result.min_service_ratio,
        "mean_service_ratio": result.mean_service_ratio,
        "gini_coefficient": result.gini_coefficient,
        "weighted_unmet_penalty": result.weighted_unmet_penalty,
        "total_unmet_demand_mcm": result.total_unmet_demand_mcm,
        "total_trips": result.total_trips,
        "dead_stock_breaches": result.dead_stock_breaches,
        "reserve_floor_breaches": result.reserve_floor_breaches,
        "provenance_status": result.provenance_status,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path
