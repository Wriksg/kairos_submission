"""Production adapter wiring KairosWorldModel + verified metadata/OSRM/WRD into DispatchProblem."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from backend.milp_optimizer import (
    DispatchProblem,
    load_verified_live_storage_mcm,
    normalize_reservoir_id,
)
from backend.world_model import KairosWorldModel
from or_engine.omega.routing_inputs import load_osrm_routing_matrix

try:
    import kairos_physics as _kp
    _USING_RUST = True
except ImportError:
    _kp = None
    _USING_RUST = False

REPO_ROOT = Path(__file__).resolve().parent.parent
SEASONAL_HORIZONS = {"seasonal_1m", "seasonal_3m"}


def _apply_wasserstein_dro(
    p_nom: np.ndarray,
    aci_width: np.ndarray,
    kappa1: float = 0.05,
    lipschitz_l: float = 2.0,
) -> np.ndarray:
    """Apply closed-form 1-Wasserstein DRO penalty (barrier neutralized: kappa2=0.0)."""
    if _USING_RUST and hasattr(_kp, "wasserstein_dro_risk_batch"):
        v_neutral = [1.0] * len(p_nom)
        return np.asarray(
            _kp.wasserstein_dro_risk_batch(
                p_nom.tolist(), aci_width.tolist(), v_neutral,
                float(kappa1), 0.0, 1.0, float(lipschitz_l),
            ),
            dtype=float,
        )
    return np.clip(p_nom + float(lipschitz_l) * float(kappa1) * aci_width, 0.0, 1.0)


def build_production_dispatch_problem(
    *,
    world_model: KairosWorldModel | None = None,
    horizon: str = "flash_20d",
    base_year: int = 2023,
    base_dekad: int | None = None,
    rain_delta: float = 0.0,
    temp_delta: float = 0.0,
    n_ensemble: int = 500,
    use_dro: bool = False,
    allow_seasonal_dro: bool = False,
    dro_kappa1: float = 0.05,
    dro_lipschitz_l: float = 2.0,
    fleet_max_trips: int = 120,
    budget_inr: float = 1.2e7,
    fuel_rate_inr_per_km: float = 35.0,
    tanker_volume_kl: float = 12.0,
    drought_risk_gate: float = 0.35,
    lpcd: float = 55.0,
    rural_share: float = 1.0,
    allocation_fraction: float = 0.05,
    min_reserve_mcm: float = 0.0,
    live_storage_override_mcm: dict[str, float] | None = None,
    metadata_csv_path: str | Path = REPO_ROOT / "data" / "processed" / "taluka_static_metadata.csv",
    road_matrix_csv_path: str | Path = REPO_ROOT / "data" / "processed" / "reservoir_road_matrix.csv",
    reservoirs_json_path: str | Path = REPO_ROOT / "data" / "processed" / "reservoirs_marathwada.json",
    storage_snapshot_path: str | Path = REPO_ROOT / "data" / "processed" / "reservoir_storage_current.json",
) -> DispatchProblem:
    if horizon not in {"flash_20d", "seasonal_1m", "seasonal_3m"}:
        raise ValueError(f"Unsupported horizon: {horizon!r}")
    if use_dro and horizon in SEASONAL_HORIZONS and not allow_seasonal_dro:
        raise ValueError(
            f"use_dro=True is blocked by default on {horizon} (ml/08_dro_tail_eval.py showed "
            "seasonal CVaR90 degradation). Keep use_dro=False or pass allow_seasonal_dro=True."
        )

    wm = world_model or KairosWorldModel(default_base_year=base_year)
    sim = wm.simulate_shock(
        rain_delta=rain_delta,
        temp_delta=temp_delta,
        base_year=base_year,
        n_ensemble=n_ensemble,
        base_dekad=base_dekad,
    )
    h_out: dict[str, Any] = sim[horizon]
    wm_ids = [str(tid) for tid in sim["taluka_ids"]]
    wm_index = {tid: idx for idx, tid in enumerate(wm_ids)}

    with Path(metadata_csv_path).open("r", encoding="utf-8", newline="") as handle:
        meta_rows = sorted(csv.DictReader(handle), key=lambda r: r["taluka_id"].strip())

    taluka_ids = [row["taluka_id"].strip() for row in meta_rows]
    if set(taluka_ids) != set(wm_ids) or len(taluka_ids) != 76:
        raise ValueError("76-taluka MH_* mismatch between taluka_static_metadata.csv and world_model")

    order = [wm_index[tid] for tid in taluka_ids]
    p_mod = np.asarray(h_out["prob_mod"], dtype=float)[order]
    p_sev = np.asarray(h_out["prob_sev"], dtype=float)[order]

    if use_dro:
        aci_width = (np.asarray(h_out["aci_hi"], dtype=float) - np.asarray(h_out["aci_lo"], dtype=float))[order]
        p_mod = _apply_wasserstein_dro(p_mod, aci_width, kappa1=dro_kappa1, lipschitz_l=dro_lipschitz_l)
        p_sev = _apply_wasserstein_dro(p_sev, aci_width, kappa1=dro_kappa1, lipschitz_l=dro_lipschitz_l)

    pop_total = np.asarray([float(row["population_total"]) for row in meta_rows], dtype=float)
    cropland_km2 = np.asarray([float(row["cropland_km2"]) for row in meta_rows], dtype=float)

    stressed_frac = np.where(
        p_mod >= drought_risk_gate,
        np.clip(0.5 * p_mod + 0.5 * p_sev, 0.0, 1.0),
        0.0,
    )
    demand_kl = (pop_total * float(rural_share) * stressed_frac * float(lpcd)) / 1000.0

    reservoirs_payload = json.loads(Path(reservoirs_json_path).read_text(encoding="utf-8"))
    reservoir_records = reservoirs_payload["reservoirs"]
    reservoir_ids = [normalize_reservoir_id(rec["reservoir_id"]) for rec in reservoir_records]
    design_mcm = np.asarray([float(rec["designed_live_storage_mcm"]) for rec in reservoir_records], dtype=float)

    if live_storage_override_mcm is not None:
        live_map = {normalize_reservoir_id(k): float(v) for k, v in live_storage_override_mcm.items()}
    else:
        live_map = load_verified_live_storage_mcm(storage_snapshot_path)
    live_mcm = np.asarray([float(live_map[rid]) for rid in reservoir_ids], dtype=float)

    usable_mcm = np.maximum(0.0, live_mcm - float(min_reserve_mcm))
    v_daily_avail_kl = np.minimum(float(allocation_fraction) * design_mcm, usable_mcm) * 1e6

    routing = load_osrm_routing_matrix(road_matrix_csv_path, reservoir_ids, taluka_ids)

    return DispatchProblem(
        reservoir_ids=reservoir_ids,
        taluka_ids=taluka_ids,
        reservoir_cap_kl=v_daily_avail_kl,
        demand_kl=demand_kl,
        road_dist_km=np.asarray(routing.distance_km, dtype=float),
        fuel_rate_inr_per_km=float(fuel_rate_inr_per_km),
        p_sev_synthetic=p_sev,
        p_mod_synthetic=p_mod,
        fleet_max_trips=int(fleet_max_trips),
        budget_inr=float(budget_inr),
        tanker_volume_kl=float(tanker_volume_kl),
        drought_risk_gate=float(drought_risk_gate),
        allocation_fraction=float(allocation_fraction),
        v_daily_avail_kl=v_daily_avail_kl,
        current_live_storage_mcm=live_mcm,
        reservoir_design_storage_mcm=design_mcm,
        min_reserve_mcm=float(min_reserve_mcm),
        rainfed_cropland_km2_standin=cropland_km2,
        provenance=(
            f"PRODUCTION_ADAPTER: world_model({horizon}, base={base_year}-d{base_dekad}, "
            f"use_dro={use_dro}) + taluka_static_metadata.csv (WorldPop/WorldCover) + "
            "OSRM road matrix + WRD live storage"
        ),
    )
