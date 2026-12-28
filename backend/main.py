from __future__ import annotations

import csv
import io
import logging
import math
import os
from contextlib import asynccontextmanager
from datetime import date as _dt_date
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
import pandas as pd
from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, StreamingResponse
from jinja2 import Environment, FileSystemLoader, select_autoescape

from backend.schemas import (
    HealthResponse,
    HorizonType,
    OptimizeDispatchRequest,
    WhatIfRequest,
    sanitize_json,
)
from backend.routers.v3_1 import router as v3_1_router
from backend.state import AppState, load_app_state

logger = logging.getLogger("kairos.api")
ROOT_DIR = Path(os.environ.get("KAIROS_ROOT_DIR", ".")).resolve()
TEMPLATES_ENV = Environment(
    loader=FileSystemLoader(str(Path(__file__).resolve().parent / "templates")),
    autoescape=select_autoescape(["html", "xml"]),
)



def _category_from_spei(spei: Optional[float]) -> str:
    if spei is None:
        return "Normal"
    if spei <= -2.0:
        return "Extreme"
    if spei <= -1.5:
        return "Severe"
    if spei <= -1.0:
        return "Moderate"
    if spei <= -0.5:
        return "Watch"
    return "Normal"


def _slice_date(state: AppState, date_str: str) -> pd.DataFrame:
    if date_str in state.date_slices:
        return state.date_slices[date_str]
    df = state.features_df
    if df is None or df.empty:
        raise HTTPException(status_code=503, detail="Features dataset not loaded in RAM.")
    if isinstance(df.index, pd.MultiIndex):
        dates = df.index.get_level_values(0).astype(str)
        if date_str not in set(dates):
            raise HTTPException(status_code=400, detail=f"Date '{date_str}' not found in dataset.")
        return df.xs(date_str, level=0, drop_level=False).reset_index()
    if "date" in df.columns:
        sub = df[df["date"].astype(str) == date_str]
        if sub.empty:
            raise HTTPException(status_code=400, detail=f"Date '{date_str}' not found in dataset.")
        return sub.copy()
    raise HTTPException(status_code=500, detail="Unsupported features_df index layout.")



_META_LOOKUP_LOADED = True
_TALUKA_META_CACHE: dict[str, tuple[str, str]] | None = None

def _taluka_meta_lookup() -> dict[str, tuple[str, str]]:
    global _TALUKA_META_CACHE
    if _TALUKA_META_CACHE is not None:
        return _TALUKA_META_CACHE
    p = Path(os.environ.get("KAIROS_ROOT_DIR", ".")) / "data" / "validation" / "mh_drought_declarations_2015_2018.csv"
    out: dict[str, tuple[str, str]] = {}
    if p.exists():
        import csv
        with p.open("r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                tid = (r.get("taluka_id") or "").strip()
                if tid:
                    out[tid] = ((r.get("taluka_name") or tid).strip(), (r.get("district_name") or "").strip())
    _TALUKA_META_CACHE = out
    return out


_SCORED_TALUKAS_CACHE={}
def _score_talukas_cached(state, slice_df, horizon):
 k=(id(state),str(getattr(state,"root_dir","")),str(horizon),str(slice_df.attrs.get("date","") if hasattr(slice_df,"attrs") else ""),len(slice_df))
 c=_SCORED_TALUKAS_CACHE.get(k)
 if c is not None: return [dict(r) for r in c]
 r=_score_talukas(state,slice_df,horizon); _SCORED_TALUKAS_CACHE[k]=[dict(x) for x in r]; return [dict(x) for x in r]

def _score_talukas(state: AppState, slice_df: pd.DataFrame, horizon: HorizonType) -> list[dict[str, Any]]:
    q_half = float(state.aci_state.get("q_half_width", 0.25) or 0.25)
    booster = state.models.get(horizon)
    preds: Optional[np.ndarray] = None

    if booster is not None:
        expected = booster.feature_names or [c for c in state.feature_cols if c in slice_df.columns]
        if expected:
            import xgboost as xgb
            X = pd.DataFrame(index=slice_df.index)
            for col in expected:
                if col in slice_df.columns:
                    X[col] = pd.to_numeric(slice_df[col], errors="coerce")
                elif col == "cropland_pct" and "cropland_km2" in slice_df.columns:
                    X[col] = pd.to_numeric(slice_df["cropland_km2"], errors="coerce")
                else:
                    X[col] = np.nan
            dmat = xgb.DMatrix(X, feature_names=list(expected))
            raw = np.asarray(booster.predict(dmat), dtype=float)
            preds = raw[:, raw.shape[1] // 2] if raw.ndim == 2 else raw

    records: list[dict[str, Any]] = []
    for idx, row in slice_df.iterrows():
        tid = str(row.get("taluka_id", idx))
        spei_obs = float(row["spei_1m"]) if "spei_1m" in row and pd.notna(row["spei_1m"]) else None
        median = float(preds[idx]) if preds is not None and idx < len(preds) else (spei_obs if spei_obs is not None else 0.0)
        ci_low = median - q_half
        ci_high = median + q_half
        prob_mod = float(np.clip(1.0 / (1.0 + np.exp(2.2 * (median + 1.0))), 0.0, 1.0))
        prob_sev = float(np.clip(1.0 / (1.0 + np.exp(2.5 * (median + 1.5))), 0.0, 1.0))
        modis_miss = float(row["modis_missing_pct"]) if "modis_missing_pct" in row and pd.notna(row["modis_missing_pct"]) else 0.0
        sar_active = bool(modis_miss > 30.0)

        records.append({
            "taluka_id": tid,
            "taluka_name": _taluka_meta_lookup().get(tid, (tid, ""))[0] if "tid" in locals() else str(row.get("taluka_name", tid)),
            "district_name": (
                _taluka_meta_lookup().get(tid, ("", ""))[1]
                if (row.get("district_name") is None or pd.isna(row.get("district_name")) or str(row.get("district_name")).strip().lower() in ("", "nan", "none"))
                else str(row.get("district_name")).strip()
            ),
            "spi_1m": float(row["spi_1m"]) if "spi_1m" in row and pd.notna(row["spi_1m"]) else None,
            "spei_1m": spei_obs,
            "sma_z": float(row["sma_t"]) if "sma_t" in row and pd.notna(row["sma_t"]) else None,
            "vpd_z": float(row["vpd_z_t"]) if "vpd_z_t" in row and pd.notna(row["vpd_z_t"]) else None,
            "vci_pct": float(row["vci_t"]) if "vci_t" in row and pd.notna(row["vci_t"]) else None,
            "median_forecast": median,
            "ci_90": [ci_low, ci_high],
            "prob_mod": prob_mod,
            "prob_sev": prob_sev,
            "category": _category_from_spei(median),
            "modis_missing_pct": modis_miss,
            "sar_failover_active": sar_active,
            "population_total": float(row["population_total"]) if "population_total" in row and pd.notna(row["population_total"]) else 100000.0,
        })
    return records


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.kairos = load_app_state(ROOT_DIR)
    yield


app = FastAPI(title="PROJECT KAIROS v3.1 API", version="3.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)



def _state() -> AppState:
    st = getattr(app.state, "kairos", None)
    if st is None:
        st = load_app_state(ROOT_DIR)
        app.state.kairos = st
    return st


@app.get("/api/v1/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    st = _state()
    taluka_count = 76
    if st.features_df is not None and not st.features_df.empty:
        if isinstance(st.features_df.index, pd.MultiIndex) and "taluka_id" in st.features_df.index.names:
            taluka_count = int(st.features_df.index.get_level_values("taluka_id").nunique())
        elif "taluka_id" in st.features_df.columns:
            taluka_count = int(st.features_df["taluka_id"].nunique())
    return HealthResponse(
        status="ok",
        offline_mode=st.offline_mode,
        loaded_talukas=taluka_count,
        loaded_models=sorted(st.models.keys()),
        boot_time_ms=st.boot_time_ms,
    )


@app.get("/api/v1/map-state")
async def map_state(
    date: str = Query(..., pattern=r"^\d{4}-\d{2}-\d{2}$"),
    horizon: HorizonType = "flash_20d",
) -> dict[str, Any]:
    st = _state()
    slice_df = _slice_date(st, date)
    talukas = _score_talukas_cached(st, slice_df, horizon)
    return sanitize_json({
        "date": date,
        "horizon": horizon,
        "count": len(talukas),
        "talukas": talukas,
    })


@app.get("/api/v1/taluka/{taluka_id}/explain")
async def explain_taluka(
    taluka_id: str,
    date: str = Query(..., pattern=r"^\d{4}-\d{2}-\d{2}$"),
    horizon: HorizonType = "flash_20d",
) -> dict[str, Any]:
    st = _state()
    df = st.features_df
    if df is None or df.empty:
        raise HTTPException(status_code=503, detail="Features dataset not loaded.")

    flat = df.reset_index() if isinstance(df.index, pd.MultiIndex) else df.copy()
    sub = flat[flat["taluka_id"].astype(str) == taluka_id].sort_values("date")
    if sub.empty:
        raise HTTPException(status_code=404, detail=f"Taluka '{taluka_id}' not found.")

    hist = sub[sub["date"].astype(str) <= date].tail(12)
    current = sub[sub["date"].astype(str) == date]
    if current.empty:
        raise HTTPException(status_code=400, detail=f"Date '{date}' not available for taluka '{taluka_id}'.")
    cur_row = current.iloc[-1]

    groups = {
        "soil_moisture_memory": ["sma_t", "sma_lag1", "sma_lag2", "sma_lag3", "sma_slope_3d", "sm_deficit_x_vpd"],
        "heat_vpd": ["vpd_z_t", "vpd_z_lag1", "vpd_z_delta", "tmax_anom_t", "pet_anom_t"],
        "rainfall_dry_spells": ["spi_1m", "spi_3m", "spei_1m", "spei_3m", "dry_days_t", "max_dry_spell_t"],
        "optical_canopy": ["vci_t", "vci_lag1", "delta_vci"],
        "ocean_teleconnections": ["oni_t", "oni_lag3", "oni_delta_9d", "iod_t", "iod_lag3"],
    }
    shap_groups = {k: 0.0 for k in groups}
    explainer = st.explainers.get(horizon)
    cols = [c for c in st.feature_cols if c in cur_row.index]
    if explainer is not None and cols:
        try:
            X_one = pd.DataFrame([cur_row[cols].apply(pd.to_numeric, errors="coerce")])
            sv = np.asarray(explainer.shap_values(X_one))
            vals = sv[0] if sv.ndim == 2 else sv[0, :, 0]
            col_to_val = dict(zip(cols, vals))
            for gname, gcols in groups.items():
                shap_groups[gname] = float(sum(col_to_val.get(c, 0.0) for c in gcols))
        except Exception:
            pass

    modis_miss = float(cur_row["modis_missing_pct"]) if "modis_missing_pct" in cur_row and pd.notna(cur_row["modis_missing_pct"]) else 0.0
    sar_rvi = float(cur_row["sar_rvi_cropland"]) if "sar_rvi_cropland" in cur_row and pd.notna(cur_row["sar_rvi_cropland"]) else None
    overlay_path = ROOT_DIR / f"assets/sar_10m/{taluka_id}_{date}.png"

    return sanitize_json({
        "taluka_id": taluka_id,
        "date": date,
        "horizon": horizon,
        "history_12_dekads": hist[["date", "spei_1m", "sma_t", "vpd_z_t", "vci_t"]].to_dict(orient="records"),
        "shap_5_groups": shap_groups,
        "sensor_audit": {
            "modis_missing_pct": modis_miss,
            "sar_rvi_cropland": sar_rvi,
            "sar_failover_active": bool(modis_miss > 30.0),
            "sar_10m_overlay_url": f"/assets/sar_10m/{taluka_id}_{date}.png" if overlay_path.exists() else None,
        },
    })


def _run_world_model_shock(st: AppState, req: WhatIfRequest) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    root_key = str(st.root_dir)
    s_key = (
        root_key,
        str(req.date),
        str(req.horizon),
        round(float(req.rain_delta_pct), 4),
        round(float(req.temp_delta_c), 4),
    )
    pair_cache = getattr(st, "_shock_pair_cache", None)
    if pair_cache is None:
        pair_cache = {}
        setattr(st, "_shock_pair_cache", pair_cache)
    cached_pair = pair_cache.get(s_key)
    if cached_pair is not None:
        setattr(st, "_wm_cache_hits", getattr(st, "_wm_cache_hits", 0) + 1)
        return cached_pair

    slice_df = _slice_date(st, req.date)
    baseline = _score_talukas_cached(st, slice_df, req.horizon)

    try:
        from backend.world_model import KairosWorldModel
        wm_cache = getattr(st, "_world_model_cache", None)
        if wm_cache is None:
            wm_cache = {}
            setattr(st, "_world_model_cache", wm_cache)
        wm = wm_cache.get(root_key)
        if wm is None:
            root_path = Path(st.root_dir)
            wm = KairosWorldModel(
                raw_path=root_path / "data" / "processed" / "kairos_raw_dekadal.parquet",
                feature_path=root_path / "data" / "processed" / "kairos_features_2002_2024.parquet",
                climatology_path=root_path / "ml" / "artifacts" / "climatology_params_1981_2013.json",
                artifacts_dir=root_path / "ml" / "artifacts" / "stage1_v31_real",
            )
            wm_cache[root_key] = wm

        parsed_dt = _dt_date.fromisoformat(str(req.date)[:10])
        base_year = parsed_dt.year
        dekad_in_month = 1 if parsed_dt.day <= 10 else (2 if parsed_dt.day <= 20 else 3)
        base_dekad = (parsed_dt.month - 1) * 3 + dekad_in_month

        shocked = wm.simulate_shock(
            rain_delta=req.rain_delta_pct,
            temp_delta=req.temp_delta_c,
            base_year=base_year,
            base_dekad=base_dekad,
        )
        if not isinstance(shocked, dict):
            raise RuntimeError(f"Expected dict from simulate_shock, got {type(shocked).__name__}")

        horizon_out = shocked.get(str(req.horizon))
        if not isinstance(horizon_out, dict):
            raise RuntimeError(f"Missing horizon {req.horizon!r} in world model output")

        q50 = horizon_out.get("q50")
        aci_lo = horizon_out.get("aci_lo")
        aci_hi = horizon_out.get("aci_hi")
        prob_mod = horizon_out.get("prob_mod")
        prob_sev = horizon_out.get("prob_sev")
        raw_tids = shocked.get("taluka_ids")
        tids = [str(t) for t in raw_tids] if raw_tids is not None else []
        if q50 is None or len(q50) != len(baseline):
            raise RuntimeError(
                f"World model length mismatch for horizon={req.horizon!r}: "
                f"got {len(q50) if q50 is not None else None}, expected {len(baseline)}"
            )

        def _by_tid(arr):
            if arr is None or len(arr) != len(tids):
                return {}
            return {t: float(v) for t, v in zip(tids, arr)}

        q50_map = _by_tid(q50)
        lo_map = _by_tid(aci_lo)
        hi_map = _by_tid(aci_hi)
        pmod_map = _by_tid(prob_mod)
        psev_map = _by_tid(prob_sev)

        adapted = []
        for idx, item in enumerate(baseline):
            row = dict(item)
            tid = str(row.get("taluka_id", ""))
            val = q50_map.get(tid, float(q50[idx]))
            row["median_forecast"] = val
            if aci_lo is not None and aci_hi is not None:
                row["ci_90"] = [lo_map.get(tid, float(aci_lo[idx])), hi_map.get(tid, float(aci_hi[idx]))]
            if prob_mod is not None:
                row["prob_mod"] = pmod_map.get(tid, float(prob_mod[idx]))
            if prob_sev is not None:
                row["prob_sev"] = psev_map.get(tid, float(prob_sev[idx]))
            row["category"] = _category_from_spei(val)
            adapted.append(row)

        pair = (baseline, adapted)
        pair_cache[s_key] = pair
        return pair
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception(
            "World model shock simulation failed (date=%s, horizon=%s, rain=%.2f, temp=%.2f)",
            req.date,
            req.horizon,
            req.rain_delta_pct,
            req.temp_delta_c,
        )
        raise HTTPException(
            status_code=503,
            detail=f"World model simulation failed: {exc}",
        ) from exc


@app.post("/api/v1/simulate-what-if")
async def simulate_what_if(req: WhatIfRequest) -> dict[str, Any]:
    st = _state()
    baseline, shocked = _run_world_model_shock(st, req)
    rank = {"Normal": 0, "Watch": 1, "Moderate": 2, "Severe": 3, "Extreme": 4}
    flipped = []
    for b, s in zip(baseline, shocked):
        if rank.get(s["category"], 0) > rank.get(b["category"], 0):
            flipped.append({
                "taluka_id": b["taluka_id"],
                "taluka_name": _taluka_meta_lookup().get(b["taluka_id"], (b["taluka_name"], ""))[0],
                "from": b["category"],
                "to": s["category"],
            })

    def counts(rows: list[dict[str, Any]]) -> dict[str, int]:
        out = {k: 0 for k in rank}
        for r in rows:
            out[r["category"]] = out.get(r["category"], 0) + 1
        return out

    return sanitize_json({
        "date": req.date,
        "horizon": req.horizon,
        "rain_delta_pct": req.rain_delta_pct,
        "temp_delta_c": req.temp_delta_c,
        "baseline_counts": counts(baseline),
        "shocked_counts": counts(shocked),
        "flipped_talukas": flipped,
        "talukas": shocked,
    })


@app.post("/api/v1/optimize-dispatch")
async def optimize_dispatch(req: OptimizeDispatchRequest) -> dict[str, Any]:
    st = _state()
    if req.what_if is not None:
        _, talukas = _run_world_model_shock(st, req.what_if)
    else:
        slice_df = _slice_date(st, req.date)
        talukas = _score_talukas_cached(st, slice_df, req.horizon)

    try:
        from backend.dispatch_adapter import build_dispatch_problem
        from backend.milp_optimizer import solve_relief_dispatch, solve_naive_greedy_baseline
        prob = build_dispatch_problem(
            talukas=talukas,
            reservoirs=st.reservoirs,
            road_matrix=st.road_matrix,
            n_tankers=req.n_tankers,
            budget_lakhs=req.budget_lakhs,
            reservoir_storage_pct=req.reservoir_storage_pct,
        )
        sol = solve_relief_dispatch(prob)
        greedy = solve_naive_greedy_baseline(prob)

        raw_m = sol.get("weighted_score", 0.0) if isinstance(sol, dict) else 0.0
        raw_g = greedy.get("weighted_score", 0.0) if isinstance(greedy, dict) else 0.0
        milp_score = float(raw_m) if raw_m is not None and math.isfinite(float(raw_m)) else 0.0
        greedy_score = float(raw_g) if raw_g is not None and math.isfinite(float(raw_g)) else 0.0
        gain_pct = ((milp_score - greedy_score) / abs(greedy_score) * 100.0) if abs(greedy_score) > 1e-12 else 0.0
        if not math.isfinite(gain_pct):
            gain_pct = 0.0

        payload = sanitize_json({
            "solver_status": "MILP_OK",
            "dispatch": sol,
            "naive_greedy": greedy,
            "benchmark_vs_naive_greedy": {
                "milp_weighted_score": milp_score,
                "greedy_weighted_score": greedy_score,
                "gain_pct": gain_pct,
            },
        })
        if isinstance(payload, dict):
            return payload
    except Exception:
        pass

    eligible = [t for t in talukas if t["prob_mod"] >= 0.35]
    eligible.sort(key=lambda t: t["prob_sev"] * t["population_total"], reverse=True)
    allocations = []
    remaining = req.n_tankers
    for t in eligible:
        if remaining <= 0:
            break
        take = min(remaining, 10)
        remaining -= take
        allocations.append({
            "taluka_id": t["taluka_id"],
            "taluka_name": _taluka_meta_lookup().get(t["taluka_id"], (t["taluka_name"], ""))[0],
            "tankers": take,
            "prob_sev": t["prob_sev"],
        })
    fallback = sanitize_json({
        "solver_status": "FALLBACK_GREEDY",
        "n_tankers_requested": req.n_tankers,
        "n_tankers_assigned": req.n_tankers - remaining,
        "allocations": allocations,
        "routes_geojson": st.routes_geojson,
        "benchmark_vs_naive_greedy": {"note": "Fallback greedy dispatch active."},
    })
    return fallback if isinstance(fallback, dict) else {"solver_status": "FALLBACK_GREEDY", "allocations": []}

@app.get("/api/v1/validation-summary")
async def validation_summary() -> dict[str, Any]:
    st = _state()
    decl_rows = st.mh_declarations.to_dict(orient="records") if st.mh_declarations is not None else []
    return sanitize_json({
        "metrics": st.validation_metrics,
        "mh_declarations_count": len(decl_rows),
        "mh_declarations_sample": decl_rows[:25],
    })


@app.get("/api/v1/export-briefing")
async def export_briefing(
    date: str = Query(..., pattern=r"^\d{4}-\d{2}-\d{2}$"),
    horizon: HorizonType = "flash_20d",
    lang: Literal["en", "mr"] = "en",
    fmt: Literal["csv", "html"] = "html",
):
    st = _state()
    slice_df = _slice_date(st, date)
    scored = sorted(_score_talukas_cached(st, slice_df, horizon), key=lambda x: x["prob_sev"], reverse=True)[:15]

    if fmt == "csv":
        buf = io.StringIO()
        buf.write("\ufeff")
        writer = csv.DictWriter(
            buf,
            fieldnames=["taluka_id", "taluka_name", "district_name", "category", "prob_sev", "spei_1m", "sar_failover_active"],
        )
        writer.writeheader()
        for r in scored:
            writer.writerow({k: r.get(k) for k in writer.fieldnames})
        buf.seek(0)
        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="kairos_brief_{date}_{lang}.csv"'},
        )

    tpl = TEMPLATES_ENV.get_template("briefing.html")
    if lang == "mr":
        ctx = {
            "lang": "mr",
            "title": "प्रोजेक्ट कायरोस — जिल्हाधिकारी दुष्काळ सज्जता अहवाल",
            "disclaimer": "निर्णय-सहाय्य तपासणी अहवाल — IMD, NADAMS आणि जिल्हा आपत्ती व्यवस्थापन पडताळणीसाठी.",
            "top_heading": "सर्वाधिक जोखमीचे १५ तालुके",
            "sign_left": "तयार केले: आपत्ती व्यवस्थापन कक्ष",
            "sign_right": "स्वाक्षरी: जिल्हाधिकारी",
        }
    else:
        ctx = {
            "lang": "en",
            "title": "PROJECT KAIROS — District Collector Drought Situation Brief",
            "disclaimer": "Decision-Support Screening Brief — For IMD, NADAMS & DDMA Verification.",
            "top_heading": "Top 15 Priority Talukas",
            "sign_left": "Prepared by: Disaster Operations Cell",
            "sign_right": "Signature: District Collector",
        }

    html = tpl.render(date=date, horizon=horizon, rows=scored, **ctx)
    return HTMLResponse(content=html)

app.include_router(v3_1_router)

from fastapi.staticfiles import StaticFiles
from pathlib import Path as _Path
_FRONTEND_DIST = _Path(__file__).resolve().parent.parent / "frontend" / "dist"
if _FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(_FRONTEND_DIST), html=True), name="frontend")
