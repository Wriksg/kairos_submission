from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np


@dataclass(frozen=True)
class ReservoirHorizonConfig:
    horizons: int = 6
    tanker_capacity_mcm: float = 0.012
    daily_operating_hours: float = 12.0
    days_per_dekad: float = 10.0
    load_time_hours: float = 1.5
    base_evap_rate_per_dekad: float = 0.015
    vpd_evap_sensitivity: float = 0.008
    collapse_reserve_coeff: float = 0.10


@dataclass
class MultiPeriodReservoirResult:
    storage_mcm: np.ndarray          # shape: (R, T + 1)
    dispatch_trips: np.ndarray       # shape: (R, J, T)
    unserved_demand_mcm: np.ndarray  # shape: (J, T)
    evaporation_mcm: np.ndarray      # shape: (R, T)
    dead_stock_breaches: int
    total_fleet_hours_used: float


def simulate_multiperiod_reservoir_dispatch(
    initial_storage_mcm: Sequence[float],
    dead_stock_mcm: Sequence[float],
    inflows_mcm: np.ndarray,            # (R, T)
    irrigation_release_mcm: np.ndarray, # (R, T)
    vpd_forecast: np.ndarray,           # (R, T) or (T,)
    collapse_barrier: np.ndarray,       # (R, T) in [0, 1]
    demand_mcm: np.ndarray,             # (J, T)
    travel_time_hours: np.ndarray,      # (R, J) one-way OSRM hours
    fleet_cap_per_dekad: float,
    config: ReservoirHorizonConfig = ReservoirHorizonConfig(),
) -> MultiPeriodReservoirResult:
    s0 = np.asarray(initial_storage_mcm, dtype=float)
    dead = np.asarray(dead_stock_mcm, dtype=float)
    inflows = np.asarray(inflows_mcm, dtype=float)
    irr = np.asarray(irrigation_release_mcm, dtype=float)
    demand = np.asarray(demand_mcm, dtype=float)
    tau = np.asarray(travel_time_hours, dtype=float)

    num_r, num_t = inflows.shape
    num_j = demand.shape[0]

    vpd = np.asarray(vpd_forecast, dtype=float)
    if vpd.ndim == 1:
        vpd = np.broadcast_to(vpd[None, :], (num_r, num_t))
    barrier = np.clip(np.asarray(collapse_barrier, dtype=float), 0.0, 1.0)

    storage = np.zeros((num_r, num_t + 1), dtype=float)
    storage[:, 0] = s0
    evap_hist = np.zeros((num_r, num_t), dtype=float)
    trips = np.zeros((num_r, num_j, num_t), dtype=float)
    unserved = np.zeros((num_j, num_t), dtype=float)

    round_trip_hours = np.maximum(2.0 * tau + config.load_time_hours, 1e-6)
    total_hours_budget = fleet_cap_per_dekad * config.daily_operating_hours * config.days_per_dekad
    breaches = 0
    total_hours_used = 0.0

    for t in range(num_t):
        rem_demand = np.maximum(demand[:, t], 0.0).copy()
        avail_hours = total_hours_budget

        for r in range(num_r):
            evap_rate = np.clip(
                config.base_evap_rate_per_dekad + config.vpd_evap_sensitivity * max(vpd[r, t], 0.0),
                0.0,
                0.25,
            )
            evap = storage[r, t] * evap_rate
            evap_hist[r, t] = evap

            reserve_floor = dead[r] + config.collapse_reserve_coeff * barrier[r, t] * max(s0[r] - dead[r], 0.0)
            projected = storage[r, t] + inflows[r, t] - evap - irr[r, t]
            if projected < dead[r] - 1e-9:
                breaches += 1

            releasable_mcm = max(projected - reserve_floor, 0.0)
            order = np.argsort(round_trip_hours[r])

            for j in order:
                if rem_demand[j] <= 0.0 or releasable_mcm <= 0.0 or avail_hours <= 0.0:
                    continue
                max_trips_water = releasable_mcm / config.tanker_capacity_mcm
                max_trips_demand = rem_demand[j] / config.tanker_capacity_mcm
                max_trips_time = avail_hours / round_trip_hours[r, j]
                x_rj = min(max_trips_water, max_trips_demand, max_trips_time)
                if x_rj > 0.0:
                    trips[r, j, t] = x_rj
                    used_mcm = x_rj * config.tanker_capacity_mcm
                    releasable_mcm -= used_mcm
                    rem_demand[j] -= used_mcm
                    avail_hours -= x_rj * round_trip_hours[r, j]
                    total_hours_used += x_rj * round_trip_hours[r, j]

            dispatched_mcm = float(np.sum(trips[r, :, t]) * config.tanker_capacity_mcm)
            storage[r, t + 1] = max(projected - dispatched_mcm, 0.0)
            if storage[r, t + 1] < dead[r] - 1e-9:
                breaches += 1

        unserved[:, t] = rem_demand

    return MultiPeriodReservoirResult(
        storage_mcm=storage,
        dispatch_trips=trips,
        unserved_demand_mcm=unserved,
        evaporation_mcm=evap_hist,
        dead_stock_breaches=breaches,
        total_fleet_hours_used=total_hours_used,
    )
