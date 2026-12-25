from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.milp_optimizer import solve_relief_dispatch, verify_hard_constraints
from backend.milp_production_adapter import build_production_dispatch_problem
from backend.talukas import TALUKAS
from backend.world_model import KairosWorldModel

router = APIRouter(prefix="/api/v1", tags=["v3.1"])

_WORLD_MODEL: KairosWorldModel | None = None


def _get_world_model(base_year: int = 2023) -> KairosWorldModel:
    global _WORLD_MODEL
    if _WORLD_MODEL is None:
        _WORLD_MODEL = KairosWorldModel(default_base_year=base_year)
    return _WORLD_MODEL


class SimulateWhatIfRequest(BaseModel):
    rain_delta: float = 0.0
    temp_delta: float = 0.0
    base_year: int = 2023
    base_dekad: int | None = 36
    n_ensemble: int = Field(default=200, ge=10, le=2000)


class ExplainRequest(BaseModel):
    taluka_id: str
    horizon: str = "flash_20d"
    base_year: int = 2023
    base_dekad: int | None = 36
    rain_delta: float = 0.0
    temp_delta: float = 0.0


class OptimizeDispatchRequest(BaseModel):
    horizon: str = "flash_20d"
    base_year: int = 2023
    base_dekad: int | None = 36
    rain_delta: float = 0.0
    temp_delta: float = 0.0
    use_dro: bool = False
    allow_seasonal_dro: bool = False
    fleet_max_trips: int = 120
    budget_inr: float = 1.2e7


class ExportBriefingRequest(BaseModel):
    horizon: str = "flash_20d"
    base_year: int = 2023
    base_dekad: int | None = 36
    rain_delta: float = 0.0
    temp_delta: float = 0.0
    use_dro: bool = False


def _json_safe(obj: Any) -> Any:
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


@router.get("/map-state")
def map_state(base_year: int = 2023, base_dekad: int | None = 36) -> dict[str, Any]:
    wm = _get_world_model(base_year=base_year)
    sim = wm.simulate_shock(
        rain_delta=0.0,
        temp_delta=0.0,
        base_year=base_year,
        n_ensemble=100,
        base_dekad=base_dekad,
    )
    return {
        "base_year": base_year,
        "base_dekad": base_dekad,
        "taluka_count": len(TALUKAS),
        "talukas": TALUKAS,
        "simulation": _json_safe(sim),
    }


@router.post("/simulate-what-if")
def simulate_what_if(req: SimulateWhatIfRequest) -> dict[str, Any]:
    wm = _get_world_model(base_year=req.base_year)
    sim = wm.simulate_shock(
        rain_delta=req.rain_delta,
        temp_delta=req.temp_delta,
        base_year=req.base_year,
        n_ensemble=req.n_ensemble,
        base_dekad=req.base_dekad,
    )
    return _json_safe(sim)


@router.post("/explain")
def explain(req: ExplainRequest) -> dict[str, Any]:
    wm = _get_world_model(base_year=req.base_year)
    sim = wm.simulate_shock(
        rain_delta=req.rain_delta,
        temp_delta=req.temp_delta,
        base_year=req.base_year,
        n_ensemble=200,
        base_dekad=req.base_dekad,
    )
    taluka_ids = [str(x) for x in sim.get("taluka_ids", [])]
    if req.taluka_id not in taluka_ids:
        raise HTTPException(status_code=404, detail=f"Unknown taluka_id: {req.taluka_id}")
    idx = taluka_ids.index(req.taluka_id)
    horizon_data = sim.get(req.horizon, {})
    drivers = {
        k: (_json_safe(v[idx]) if hasattr(v, "__len__") and len(v) > idx else _json_safe(v))
        for k, v in horizon_data.items()
    }
    return {
        "taluka_id": req.taluka_id,
        "horizon": req.horizon,
        "rain_delta": req.rain_delta,
        "temp_delta": req.temp_delta,
        "drivers": drivers,
    }


@router.post("/optimize-dispatch")
def optimize_dispatch(req: OptimizeDispatchRequest) -> dict[str, Any]:
    wm = _get_world_model(base_year=req.base_year)
    try:
        prob = build_production_dispatch_problem(
            world_model=wm,
            horizon=req.horizon,
            base_year=req.base_year,
            base_dekad=req.base_dekad,
            rain_delta=req.rain_delta,
            temp_delta=req.temp_delta,
            use_dro=req.use_dro,
            allow_seasonal_dro=req.allow_seasonal_dro,
            fleet_max_trips=req.fleet_max_trips,
            budget_inr=req.budget_inr,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    sol = solve_relief_dispatch(prob)
    constraints = verify_hard_constraints(prob, sol)
    return {
        "provenance": prob.provenance,
        "constraints_ok": constraints,
        "solution": _json_safe(sol),
    }


@router.post("/export-briefing")
def export_briefing(req: ExportBriefingRequest) -> dict[str, Any]:
    wm = _get_world_model(base_year=req.base_year)
    try:
        prob = build_production_dispatch_problem(
            world_model=wm,
            horizon=req.horizon,
            base_year=req.base_year,
            base_dekad=req.base_dekad,
            rain_delta=req.rain_delta,
            temp_delta=req.temp_delta,
            use_dro=req.use_dro,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    sol = solve_relief_dispatch(prob)
    return {
        "title": f"Kairos v3.1 Briefing ({req.horizon}, {req.base_year}-d{req.base_dekad})",
        "provenance": prob.provenance,
        "constraints_ok": verify_hard_constraints(prob, sol),
        "summary": _json_safe({k: v for k, v in sol.items() if not k.endswith("_matrix")}),
    }
