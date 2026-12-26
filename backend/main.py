from __future__ import annotations

from contextlib import asynccontextmanager
import csv
import io
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.templating import Jinja2Templates

from backend.schemas import OptimizeDispatchRequest, WhatIfRequest, sanitize_json
from backend.services import (
    compute_map_state,
    compute_taluka_explain,
    optimize_dispatch,
    simulate_what_if,
)
from backend.state import AppState, load_app_state

ROOT_DIR = Path(__file__).resolve().parent.parent
templates = Jinja2Templates(directory=str(ROOT_DIR / "templates"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.kairos = load_app_state(ROOT_DIR)
    yield


app = FastAPI(title="PROJECT KAIROS v3.1 Offline Inference API", lifespan=lifespan)


def _get_state(request: Request) -> AppState:
    return request.app.state.kairos


@app.get("/api/v1/health")
async def health(request: Request):
    st = _get_state(request)
    loaded_talukas = 76
    if st.features_df is not None and not st.features_df.empty:
        if isinstance(st.features_df.index, type(st.features_df.index)) and st.features_df.index.nlevels == 2:
            loaded_talukas = int(st.features_df.index.get_level_values(1).nunique())
        elif "taluka_id" in st.features_df.columns:
            loaded_talukas = int(st.features_df["taluka_id"].nunique())
    payload = {
        "status": "ok",
        "offline_mode": st.offline_mode,
        "loaded_talukas": loaded_talukas,
        "loaded_models": sorted(list(st.models.keys())),
        "boot_time_ms": st.boot_time_ms,
    }
    return JSONResponse(content=sanitize_json(payload))


@app.get("/api/v1/map-state")
async def map_state(
    request: Request,
    date: str = Query(...),
    horizon: Literal["flash_20d", "seasonal_1m", "seasonal_3m"] = Query("flash_20d"),
):
    st = _get_state(request)
    try:
        res = compute_map_state(st, date, horizon)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(content=sanitize_json(res))


@app.get("/api/v1/taluka/{taluka_id}/explain")
async def taluka_explain(
    request: Request,
    taluka_id: str,
    date: str = Query(...),
    horizon: Literal["flash_20d", "seasonal_1m", "seasonal_3m"] = Query("flash_20d"),
):
    st = _get_state(request)
    try:
        res = compute_taluka_explain(st, taluka_id, date, horizon)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return JSONResponse(content=sanitize_json(res))


@app.post("/api/v1/simulate-what-if")
async def simulate_what_if_endpoint(request: Request, body: WhatIfRequest):
    st = _get_state(request)
    try:
        res = simulate_what_if(st, body.date, body.horizon, body.rain_delta_pct, body.temp_delta_c)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(content=sanitize_json(res))


@app.post("/api/v1/optimize-dispatch")
async def optimize_dispatch_endpoint(request: Request, body: OptimizeDispatchRequest):
    st = _get_state(request)
    try:
        res = optimize_dispatch(
            st,
            date_str=body.date,
            horizon=body.horizon,
            n_tankers=body.n_tankers,
            budget_lakhs=body.budget_lakhs,
            reservoir_storage_pct=body.reservoir_storage_pct,
            what_if=body.what_if.model_dump() if body.what_if else None,
        )
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(content=sanitize_json(res))


@app.get("/api/v1/validation-summary")
async def validation_summary(request: Request):
    st = _get_state(request)
    overlap = []
    if st.mh_declarations is not None and not st.mh_declarations.empty:
        overlap = st.mh_declarations.to_dict(orient="records")
    payload = {
        "metrics_validation": st.validation_metrics,
        "mh_drought_declarations_2015_2018": overlap,
    }
    return JSONResponse(content=sanitize_json(payload))


@app.get("/api/v1/export-briefing")
async def export_briefing(
    request: Request,
    date: str = Query(...),
    horizon: Literal["flash_20d", "seasonal_1m", "seasonal_3m"] = Query("flash_20d"),
    lang: Literal["en", "mr"] = Query("en"),
    format: Literal["csv", "html"] = Query("csv"),
):
    st = _get_state(request)
    try:
        state_data = compute_map_state(st, date, horizon)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    ranked = sorted(state_data["talukas"], key=lambda x: (x["prob_sev"] + x["prob_mod"]), reverse=True)[:15]
    hubs = list(st.reservoirs.keys()) or ["Jayakwadi", "Yeldari", "Majalgaon", "Manjara", "Lower Terna", "Vishnupuri"]

    rows = []
    for i, t in enumerate(ranked):
        rows.append({
            "rank": i + 1,
            "taluka_id": t["taluka_id"],
            "taluka_name": t["taluka_name"],
            "prob_mod": round(float(t["prob_mod"]), 3),
            "prob_sev": round(float(t["prob_sev"]), 3),
            "severity_tier": t["severity_tier"],
            "reservoir_hub": hubs[i % len(hubs)],
            "daily_tankers": max(1, 15 - i),
            "highway_distance_km": 40.0 + (i % 6) * 10.0,
            "fodder_budget_lakhs": round((15 - i) * 0.2, 2),
        })

    if format == "csv":
        buf = io.StringIO()
        writer = csv.DictWriter(
            buf,
            fieldnames=[
                "rank", "taluka_id", "taluka_name", "prob_mod", "prob_sev",
                "severity_tier", "reservoir_hub", "daily_tankers",
                "highway_distance_km", "fodder_budget_lakhs",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
        bom_bytes = ("\ufeff" + buf.getvalue()).encode("utf-8")
        return StreamingResponse(
            io.BytesIO(bom_bytes),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="kairos_brief_{date}_{lang}.csv"'},
        )

    disclaimer = (
        "Decision-Support Screening Brief — For IMD/NADAMS & DDMA Verification"
        if lang == "en"
        else "निर्णय-समर्थन तपासणी संक्षिप्त अहवाल — IMD/NADAMS आणि DDMA पडताळणीसाठी"
    )
    html_content = templates.get_template("collector_brief.html").render(
        date=date,
        horizon=horizon,
        lang=lang,
        disclaimer=disclaimer,
        top5=rows[:5],
        reservoirs=st.reservoirs,
    )
    return HTMLResponse(content=html_content)
