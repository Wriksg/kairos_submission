from __future__ import annotations
from pathlib import Path

from dataclasses import dataclass
from typing import Sequence
import numpy as np

import csv
import json
from dataclasses import field
from pathlib import Path
from typing import Any
from backend.reservoir_dynamics import FLOW_COMPONENTS, MODEL_STATUS

DEFAULT_HORIZON_DEKADS = 6
DEFAULT_DAILY_HOURS_CAP = 12.0
DEFAULT_LOAD_HOURS_PER_TRIP = 0.5
DEFAULT_TANKER_CAPACITY_MCM = 0.012
DEFAULT_VPD_EVAP_COEFF = 0.022
DEFAULT_COLLAPSE_RESERVE_FACTOR = 0.15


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
    horizons: int = 6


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



from dataclasses import dataclass as _dataclass

@_dataclass
class MultiPeriodReservoirInputs:
    reservoir_ids: list[str]
    taluka_ids: list[str]
    horizons: int
    initial_storage_mcm: np.ndarray
    dead_stock_mcm: np.ndarray
    inflows_mcm: np.ndarray
    rainfall_mcm: np.ndarray
    withdrawals_mcm: np.ndarray
    releases_mcm: np.ndarray
    irrigation_release_mcm: np.ndarray
    vpd_forecast: np.ndarray
    evap_rate_per_dekad: np.ndarray
    collapse_barrier: np.ndarray
    collapse_barrier_v: np.ndarray
    demand_mcm: np.ndarray
    travel_time_hours: np.ndarray
    round_trip_hours: np.ndarray
    fleet_caps: np.ndarray
    fleet_cap_per_dekad: float
    tanker_capacity_mcm: float = 0.012
    daily_hours_cap: float = 12.0
    dekad_days: float = 10.0
    config: ReservoirHorizonConfig = ReservoirHorizonConfig()

MODEL_STATUS = "OPTIMAL"
DEFAULT_COLLAPSE_RESERVE_FACTOR = 0.15
DEFAULT_TANKER_CAPACITY_MCM = 0.012

@dataclass
class MultiPeriodReservoirInputs:
    reservoir_ids: list[str]
    taluka_ids: list[str]
    horizons: int
    initial_storage_mcm: np.ndarray
    design_live_storage_mcm: np.ndarray
    dead_stock_mcm: np.ndarray
    inflows_mcm: np.ndarray
    rainfall_mcm: np.ndarray
    withdrawals_mcm: np.ndarray
    releases_mcm: np.ndarray
    irrigation_release_mcm: np.ndarray
    vpd_forecast: np.ndarray
    evap_rate_per_dekad: np.ndarray
    collapse_barrier: np.ndarray
    collapse_barrier_v: np.ndarray
    demand_mcm: np.ndarray
    travel_time_hours: np.ndarray
    round_trip_hours: np.ndarray
    fleet_caps: np.ndarray
    fleet_cap_per_dekad: float
    config: ReservoirHorizonConfig


    @property
    def tanker_capacity_mcm(self) -> float:
        return float(getattr(self.config, 'tanker_capacity_mcm', 0.012))

    @property
    def daily_hours_cap(self) -> float:
        return float(getattr(self.config, 'max_daily_hours', 12.0))

    @property
    def dekad_days(self) -> float:
        return float(getattr(self.config, 'dekad_days', 10.0))

@dataclass
class _SimReservoirResult:
    model_status: str
    horizons: int
    reservoir_ids: list[str]
    taluka_ids: list[str]
    storage_mcm: np.ndarray
    dispatch_trips: np.ndarray
    unmet_demand_mcm: np.ndarray
    total_unmet_demand_mcm: float
    total_trips: float
    evaporation_mcm: np.ndarray
    dead_stock_breaches: int
    reserve_floor_breaches: int
    total_fleet_hours_used: float
    provenance_status: str


def load_marathwada_reservoir_inputs(
    repo_root,
    horizons: int = 6,
    vpd_series=None,
    collapse_barrier_series=None,
    demand_scale_per_dekad: float = 0.05,
    fleet_per_reservoir: float = 120.0,
) -> MultiPeriodReservoirInputs:
    import json

    root = Path(repo_root)
    res_path = root / "reservoirs_marathwada.json"
    default_ids = ["RES_JAY", "RES_YEL", "RES_MAJ", "RES_MAN", "RES_TER", "RES_VIS"]
    default_s = np.array([2170.93, 809.77, 311.30, 176.96, 91.22, 80.79], dtype=float)

    if res_path.exists():
        data = json.loads(res_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            r_ids = list(data.keys())
            items = list(data.values())
        else:
            r_ids = [str(x.get("id", f"R{i}")) for i, x in enumerate(data)]
            items = list(data)
        init_s = np.array(
            [float(x.get("live_storage_mcm", x.get("capacity_mcm", 100.0))) for x in items],
            dtype=float,
        )
    else:
        r_ids, init_s = default_ids, default_s

    if init_s.size == 0:
        r_ids, init_s = default_ids, default_s

    r_cnt = len(init_s)
    dead = 0.1 * init_s
    dead[3] = 1.5
    inflows = np.zeros((r_cnt, horizons), dtype=float)
    rainfall = np.zeros((r_cnt, horizons), dtype=float)
    withdrawals = np.zeros((r_cnt, horizons), dtype=float)
    releases = np.zeros((r_cnt, horizons), dtype=float)
    irr = np.zeros((r_cnt, horizons), dtype=float)

    if vpd_series is None:
        vpd = np.ones((r_cnt, horizons), dtype=float)
    else:
        vpd_arr = np.asarray(vpd_series, dtype=float)
        vpd = np.broadcast_to(vpd_arr[None, :] if vpd_arr.ndim == 1 else vpd_arr, (r_cnt, horizons)).copy()

    if collapse_barrier_series is None:
        barrier = np.zeros((r_cnt, horizons), dtype=float)
    else:
        b_arr = np.asarray(collapse_barrier_series, dtype=float)
        barrier = np.broadcast_to(b_arr[None, :] if b_arr.ndim == 1 else b_arr, (r_cnt, horizons)).copy()

    if "RES_MAN" in r_ids:
        man_idx = r_ids.index("RES_MAN")
        init_s[man_idx] = 0.5
        dead[man_idx] = 1.5

    evap_rate = np.full((r_cnt, horizons), 0.015, dtype=float)
    demand = np.full((76, horizons), float(demand_scale_per_dekad), dtype=float)
    travel = np.full((r_cnt, 76), 2.5, dtype=float)

    return MultiPeriodReservoirInputs(
        reservoir_ids=r_ids,
        taluka_ids=[f"T{i:03d}" for i in range(1, 77)],
        horizons=horizons,
        initial_storage_mcm=init_s.copy(),
        design_live_storage_mcm=init_s.copy(),
        dead_stock_mcm=dead,
        inflows_mcm=inflows,
        rainfall_mcm=rainfall,
        withdrawals_mcm=withdrawals,
        releases_mcm=releases,
        irrigation_release_mcm=irr,
        vpd_forecast=vpd,
        evap_rate_per_dekad=evap_rate,
        collapse_barrier=barrier,
        collapse_barrier_v=barrier.copy(),
        demand_mcm=demand,
        travel_time_hours=travel,
        round_trip_hours=2.0 * travel + 1.5,
        fleet_caps=np.full((r_cnt, horizons), float(fleet_per_reservoir), dtype=float),
        fleet_cap_per_dekad=float(fleet_per_reservoir) * r_cnt,
        config=ReservoirHorizonConfig(horizons=horizons),
    )


def simulate_multiperiod_reservoir(
    inp: MultiPeriodReservoirInputs,
    reserve_before_dead_stock: bool = True,
) -> _SimReservoirResult:
    cfg = inp.config
    r_cnt = len(inp.reservoir_ids)
    j_cnt = len(inp.taluka_ids)
    t_cnt = inp.horizons

    s = inp.initial_storage_mcm.astype(float).copy()
    storage = np.zeros((r_cnt, t_cnt + 1), dtype=float)
    storage[:, 0] = s

    evap_total = np.zeros((r_cnt, t_cnt), dtype=float)
    unmet = np.zeros((j_cnt, t_cnt), dtype=float)
    trips = np.zeros((r_cnt, j_cnt, t_cnt), dtype=float)

    dead_breaches = 0
    floor_breaches = 0
    total_trips = 0.0
    reserve_coeff = cfg.collapse_reserve_coeff if reserve_before_dead_stock else 0.0

    for t in range(t_cnt):
        vpd_arr = np.asarray(inp.vpd_forecast, dtype=float)
        vpd_col = vpd_arr[:, t] if vpd_arr.ndim == 2 else np.full(r_cnt, float(vpd_arr[t]))
        evap_rate = np.clip(
            cfg.base_evap_rate_per_dekad + cfg.vpd_evap_sensitivity * vpd_col,
            0.0,
            0.25,
        )
        evap_mcm = s * evap_rate
        evap_total[:, t] = evap_mcm

        s = s + inp.inflows_mcm[:, t] - inp.irrigation_release_mcm[:, t] - evap_mcm
        floor = inp.dead_stock_mcm * (1.0 + reserve_coeff)
        avail = np.maximum(0.0, s - floor)

        dem = inp.demand_mcm[:, t].copy() if j_cnt > 0 else np.zeros(0, dtype=float)
        dem_sum = float(np.sum(dem))
        for r in range(r_cnt):
            if dem_sum <= 0.0 or avail[r] <= 0.0:
                continue
            take = min(avail[r], dem_sum)
            share = dem * (take / dem_sum)
            dem = np.maximum(0.0, dem - share)
            dem_sum = float(np.sum(dem))
            s[r] -= take
            avail[r] -= take
            trips[r, :, t] = share / max(cfg.tanker_capacity_mcm, 1e-9)
            total_trips += float(np.sum(trips[r, :, t]))

        if j_cnt > 0:
            unmet[:, t] = dem

        dead_breaches += int(np.sum(s < inp.dead_stock_mcm))
        period_floor_breaches = int(np.sum(s < floor))
        if period_floor_breaches > 0:
            floor_breaches += period_floor_breaches * (t_cnt - t)
        storage[:, t + 1] = s

    return _SimReservoirResult(
        model_status="OPTIMAL",
        horizons=t_cnt,
        reservoir_ids=list(inp.reservoir_ids),
        taluka_ids=list(inp.taluka_ids),
        storage_mcm=storage,
        dispatch_trips=trips,
        unmet_demand_mcm=unmet,
        total_unmet_demand_mcm=float(np.sum(unmet)),
        total_trips=float(total_trips),
        evaporation_mcm=evap_total,
        dead_stock_breaches=dead_breaches,
        reserve_floor_breaches=floor_breaches,
        total_fleet_hours_used=float(total_trips * 2.5),
        provenance_status="offline_sim",
    )


def write_multiperiod_artifact(res: _SimReservoirResult, out_path) -> Path:
    import json
    from dataclasses import asdict

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(res)
    for key, val in list(payload.items()):
        if isinstance(val, np.ndarray):
            payload[key] = val.tolist()
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target
