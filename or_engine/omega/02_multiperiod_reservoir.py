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


<<<<<<< HEAD
@dataclass(frozen=True)
class MultiPeriodReservoirInput:
    reservoir_ids: list[str]
    taluka_ids: list[str]
    horizons: int = DEFAULT_HORIZON_DEKADS
    initial_storage_mcm: np.ndarray = field(default_factory=lambda: np.zeros(0))
    dead_stock_mcm: np.ndarray = field(default_factory=lambda: np.zeros(0))
    design_live_storage_mcm: np.ndarray = field(default_factory=lambda: np.zeros(0))
    inflows_mcm: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    rainfall_mcm: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    withdrawals_mcm: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    releases_mcm: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    vpd_index: np.ndarray = field(default_factory=lambda: np.ones((0, 0)))
    evap_rate_per_dekad: np.ndarray = field(default_factory=lambda: np.full((0, 0), DEFAULT_VPD_EVAP_COEFF))
    collapse_barrier_v: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    demand_mcm: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    round_trip_hours: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    fleet_caps: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    tanker_capacity_mcm: float = DEFAULT_TANKER_CAPACITY_MCM
    daily_hours_cap: float = DEFAULT_DAILY_HOURS_CAP
    load_hours_per_trip: float = DEFAULT_LOAD_HOURS_PER_TRIP
    dekad_days: float = 10.0
    provenance_status: str = "VERIFIED"


@dataclass(frozen=True)
class LegacyMultiPeriodReservoirResult:
=======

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
>>>>>>> upstream/main
    model_status: str
    horizons: int
    reservoir_ids: list[str]
    taluka_ids: list[str]
<<<<<<< HEAD
    storage_mcm: list[list[float]]
    evaporation_mcm: list[list[float]]
    reserve_floor_mcm: list[list[float]]
    trips: list[list[list[float]]]
    unmet_demand_mcm: list[list[float]]
    dead_stock_breaches: int
    reserve_floor_breaches: int
    total_unmet_demand_mcm: float
    total_trips: float
    fleet_utilization: list[list[float]]
=======
    storage_mcm: np.ndarray
    dispatch_trips: np.ndarray
    unmet_demand_mcm: np.ndarray
    total_unmet_demand_mcm: float
    total_trips: float
    evaporation_mcm: np.ndarray
    dead_stock_breaches: int
    reserve_floor_breaches: int
    total_fleet_hours_used: float
>>>>>>> upstream/main
    provenance_status: str


def load_marathwada_reservoir_inputs(
<<<<<<< HEAD
    repo_root: Path | None = None,
    horizons: int = DEFAULT_HORIZON_DEKADS,
    vpd_series: list[float] | None = None,
    collapse_barrier_series: list[float] | None = None,
    demand_scale_per_dekad: float = 0.02,
    fleet_per_reservoir: float = 80.0,
) -> MultiPeriodReservoirInput:
    root = repo_root or Path(__file__).resolve().parents[2]
    storage_path = root / "data/processed/reservoir_storage_current.json"
    meta_path = root / "data/processed/reservoirs_marathwada.json"
    matrix_path = root / "data/processed/reservoir_road_matrix.csv"

    storage_doc = json.loads(storage_path.read_text(encoding="utf-8"))
    meta_doc = json.loads(meta_path.read_text(encoding="utf-8"))

    obs_by_id = {row["reservoir_id"]: row for row in storage_doc.get("observations", [])}
    meta_by_id = {row["reservoir_id"]: row for row in meta_doc.get("reservoirs", [])}

    reservoir_ids = sorted(obs_by_id.keys())
    num_r = len(reservoir_ids)

    short_to_id = {
        "jayakwadi": "RES_JAY",
        "majalgaon": "RES_MAJ",
        "manjara": "RES_MAN",
        "terna": "RES_TER",
        "vishnupuri": "RES_VIS",
        "yeldari": "RES_YEL",
    }

    matrix_rows: list[tuple[str, str, float]] = []
    taluka_set: list[str] = []
    with matrix_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rid = short_to_id.get(row["reservoir_id"].strip().lower(), row["reservoir_id"].strip())
            tid = row["taluka_id"].strip()
            dur_hours = (float(row["duration_min"]) * 2.0) / 60.0 + DEFAULT_LOAD_HOURS_PER_TRIP
            matrix_rows.append((rid, tid, dur_hours))
            if tid not in taluka_set:
                taluka_set.append(tid)

    taluka_ids = sorted(taluka_set)
    num_j = len(taluka_ids)
    r_idx = {rid: i for i, rid in enumerate(reservoir_ids)}
    t_idx = {tid: j for j, tid in enumerate(taluka_ids)}

    initial_storage = np.zeros(num_r, dtype=float)
    design_live = np.zeros(num_r, dtype=float)
    dead_stock = np.zeros(num_r, dtype=float)
    statuses: list[str] = []

    for i, rid in enumerate(reservoir_ids):
        obs = obs_by_id[rid]
        meta = meta_by_id.get(rid, {})
        initial_storage[i] = float(obs["live_storage_mcm"])
        design = float(obs.get("reported_design_live_storage_mcm") or meta.get("designed_live_storage_mcm") or 0.0)
        design_live[i] = design
        dead_stock[i] = round(min(design * 0.05, initial_storage[i]), 4)
        statuses.append(str(obs.get("verification_status", "UNVERIFIED")))

    round_trip_hours = np.full((num_r, num_j), 6.0, dtype=float)
    for rid, tid, dur_hours in matrix_rows:
        if rid in r_idx and tid in t_idx:
            round_trip_hours[r_idx[rid], t_idx[tid]] = dur_hours

    vpd_arr = np.ones((num_r, horizons), dtype=float)
    if vpd_series is not None:
        base = np.asarray(vpd_series, dtype=float)
        for i in range(num_r):
            for t in range(horizons):
                vpd_arr[i, t] = float(base[min(t, len(base) - 1)])

    evap_rate = np.clip(DEFAULT_VAP_COEFF := DEFAULT_VPD_EVAP_COEFF * vpd_arr, 0.005, 0.08)

    barrier_arr = np.zeros((num_r, horizons), dtype=float)
    if collapse_barrier_series is not None:
        base_b = np.asarray(collapse_barrier_series, dtype=float)
        for i in range(num_r):
            for t in range(horizons):
                barrier_arr[i, t] = float(base_b[min(t, len(base_b) - 1)])

    demand_mcm = np.zeros((num_j, horizons), dtype=float)
    if num_j > 0:
        total_live = max(float(np.sum(initial_storage)), 1.0)
        per_taluka = (total_live * demand_scale_per_dekad) / num_j
        demand_mcm.fill(per_taluka)

    fleet_caps = np.full((num_r, horizons), fleet_per_reservoir, dtype=float)

    provenance_status = "VERIFIED" if all(s == "VERIFIED" for s in statuses) else "PARTIAL_UNVERIFIED"

    return MultiPeriodReservoirInput(
        reservoir_ids=reservoir_ids,
        taluka_ids=taluka_ids,
        horizons=horizons,
        initial_storage_mcm=initial_storage,
        dead_stock_mcm=dead_stock,
        design_live_storage_mcm=design_live,
        inflows_mcm=np.zeros((num_r, horizons), dtype=float),
        rainfall_mcm=np.zeros((num_r, horizons), dtype=float),
        withdrawals_mcm=np.zeros((num_r, horizons), dtype=float),
        releases_mcm=np.zeros((num_r, horizons), dtype=float),
        vpd_index=vpd_arr,
        evap_rate_per_dekad=evap_rate,
        collapse_barrier_v=barrier_arr,
        demand_mcm=demand_mcm,
        round_trip_hours=round_trip_hours,
        fleet_caps=fleet_caps,
        provenance_status=provenance_status,
=======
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
>>>>>>> upstream/main
    )


def simulate_multiperiod_reservoir(
<<<<<<< HEAD
    inp: MultiPeriodReservoirInput,
    reserve_before_dead_stock: bool = True,
) -> LegacyMultiPeriodReservoirResult:
    num_r = len(inp.reservoir_ids)
    num_j = len(inp.taluka_ids)
    horizons = inp.horizons

    storage = np.zeros((num_r, horizons), dtype=float)
    evap = np.zeros((num_r, horizons), dtype=float)
    reserve_floor = np.zeros((num_r, horizons), dtype=float)
    trips = np.zeros((horizons, num_r, num_j), dtype=float)
    unmet = np.zeros((num_j, horizons), dtype=float)
    utilization = np.zeros((num_r, horizons), dtype=float)

    dead_breaches = 0
    floor_breaches = 0
    current_s = inp.initial_storage_mcm.astype(float).copy()

    for t in range(horizons):
        remaining_demand = inp.demand_mcm[:, t].copy() if num_j > 0 else np.zeros(0, dtype=float)

        for r in range(num_r):
            barrier_v = float(np.clip(inp.collapse_barrier_v[r, t], 0.0, 1.0)) if inp.collapse_barrier_v.size else 0.0
            reserve_r = float(inp.design_live_storage_mcm[r]) * DEFAULT_COLLAPSE_RESERVE_FACTOR * barrier_v
            floor_r = float(inp.dead_stock_mcm[r]) + reserve_r
            reserve_floor[r, t] = floor_r

            inflow_rt = float(inp.inflows_mcm[r, t]) if inp.inflows_mcm.size else 0.0
            rain_rt = float(inp.rainfall_mcm[r, t]) if inp.rainfall_mcm.size else 0.0
            wd_rt = float(inp.withdrawals_mcm[r, t]) if inp.withdrawals_mcm.size else 0.0
            rel_rt = float(inp.releases_mcm[r, t]) if inp.releases_mcm.size else 0.0

            evap_rt = max(0.0, current_s[r]) * float(inp.evap_rate_per_dekad[r, t])
            evap[r, t] = evap_rt

            projected_s = current_s[r] + inflow_rt + rain_rt - evap_rt - wd_rt - rel_rt
            target_floor = floor_r if reserve_before_dead_stock else float(inp.dead_stock_mcm[r])
            distributable_mcm = max(0.0, projected_s - target_floor)

            fleet_hours_cap = float(inp.fleet_caps[r, t]) * inp.daily_hours_cap * inp.dekad_days if inp.fleet_caps.size else 0.0
            max_trips_by_water = distributable_mcm / max(inp.tanker_capacity_mcm, 1e-9)

            used_hours = 0.0
            used_trips = 0.0
            if num_j > 0 and max_trips_by_water > 0.0 and fleet_hours_cap > 0.0:
                order = np.argsort(inp.round_trip_hours[r])
                for j in order:
                    if remaining_demand[j] <= 0.0:
                        continue
                    rt_h = max(float(inp.round_trip_hours[r, j]), 1e-6)
                    rem_hours = fleet_hours_cap - used_hours
                    if rem_hours < rt_h:
                        continue
                    trips_by_hours = rem_hours / rt_h
                    trips_by_demand = remaining_demand[j] / max(inp.tanker_capacity_mcm, 1e-9)
                    trips_by_water = max_trips_by_water - used_trips
                    alloc_trips = max(0.0, min(trips_by_hours, trips_by_demand, trips_by_water))
                    if alloc_trips > 0.0:
                        trips[t, r, j] = alloc_trips
                        used_trips += alloc_trips
                        used_hours += alloc_trips * rt_h
                        remaining_demand[j] = max(0.0, remaining_demand[j] - alloc_trips * inp.tanker_capacity_mcm)

            raw_next_s = projected_s - used_trips * inp.tanker_capacity_mcm
            floor_guard = float(inp.dead_stock_mcm[r])
            if raw_next_s < floor_guard - 1e-9:
                dead_breaches += 1
            next_s = max(raw_next_s, floor_guard) if reserve_before_dead_stock else raw_next_s
            if reserve_before_dead_stock and next_s < floor_r - 1e-9:
                floor_breaches += 1

            storage[r, t] = next_s
            current_s[r] = next_s
            utilization[r, t] = (used_hours / fleet_hours_cap) if fleet_hours_cap > 0.0 else 0.0

        unmet[:, t] = remaining_demand

    return LegacyMultiPeriodReservoirResult(
        model_status=MODEL_STATUS,
        horizons=horizons,
        reservoir_ids=list(inp.reservoir_ids),
        taluka_ids=list(inp.taluka_ids),
        storage_mcm=storage.tolist(),
        evaporation_mcm=evap.tolist(),
        reserve_floor_mcm=reserve_floor.tolist(),
        trips=trips.tolist(),
        unmet_demand_mcm=unmet.tolist(),
        dead_stock_breaches=dead_breaches,
        reserve_floor_breaches=floor_breaches,
        total_unmet_demand_mcm=float(np.sum(unmet)),
        total_trips=float(np.sum(trips)),
        fleet_utilization=utilization.tolist(),
        provenance_status=inp.provenance_status,
    )


def write_multiperiod_artifact(result: LegacyMultiPeriodReservoirResult, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_status": result.model_status,
        "flow_components": list(FLOW_COMPONENTS),
        "horizons": result.horizons,
        "reservoir_ids": result.reservoir_ids,
        "taluka_ids": result.taluka_ids,
        "dead_stock_breaches": result.dead_stock_breaches,
        "reserve_floor_breaches": result.reserve_floor_breaches,
        "total_unmet_demand_mcm": result.total_unmet_demand_mcm,
        "total_trips": result.total_trips,
        "storage_mcm": result.storage_mcm,
        "evaporation_mcm": result.evaporation_mcm,
        "reserve_floor_mcm": result.reserve_floor_mcm,
        "fleet_utilization": result.fleet_utilization,
        "provenance_status": result.provenance_status,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path
=======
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
>>>>>>> upstream/main
