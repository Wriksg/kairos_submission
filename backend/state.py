from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional
import numpy as np
import pandas as pd


@dataclass
class AppState:
    root_dir: Path
    boot_time_ms: float = 0.0
    offline_mode: bool = True
    features_df: Optional[pd.DataFrame] = None
    talukas_geojson: dict[str, Any] = field(default_factory=dict)
    routes_geojson: dict[str, Any] = field(default_factory=dict)
    reservoirs: dict[str, Any] = field(default_factory=dict)
    road_matrix: Optional[pd.DataFrame] = None
    climatology: dict[str, Any] = field(default_factory=dict)
    aci_state: dict[str, Any] = field(default_factory=dict)
    models: dict[str, Any] = field(default_factory=dict)
    explainers: dict[str, Any] = field(default_factory=dict)
    validation_metrics: dict[str, Any] = field(default_factory=dict)
    mh_declarations: Optional[pd.DataFrame] = None
    feature_cols: list[str] = field(default_factory=list)


def _read_json_if_exists(path: Path, default: Any) -> Any:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return default


def load_app_state(root_dir: Path) -> AppState:
    t0 = time.perf_counter()
    state = AppState(root_dir=root_dir)

    parquet_path = root_dir / "kairos_features_2002_2024.parquet"
    if parquet_path.exists():
        df = pd.read_parquet(parquet_path)
        if isinstance(df.index, pd.MultiIndex) and list(df.index.names) == ["date", "taluka_id"]:
            state.features_df = df.sort_index()
        elif {"date", "taluka_id"}.issubset(df.columns):
            df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            state.features_df = df.set_index(["date", "taluka_id"]).sort_index()
        else:
            state.features_df = df

    state.talukas_geojson = _read_json_if_exists(root_dir / "marathwada_talukas_web.geojson", {"type": "FeatureCollection", "features": []})
    state.routes_geojson = _read_json_if_exists(root_dir / "reservoir_routes.geojson", {"type": "FeatureCollection", "features": []})
    state.reservoirs = _read_json_if_exists(root_dir / "reservoirs_marathwada.json", {})

    road_path = root_dir / "reservoir_road_matrix.csv"
    if road_path.exists():
        state.road_matrix = pd.read_csv(road_path)

    state.climatology = _read_json_if_exists(root_dir / "climatology_params_1981_2013.json", {})
    state.aci_state = _read_json_if_exists(root_dir / "aci_state.json", {"alpha": 0.10, "q_half_width": 0.25})
    state.validation_metrics = _read_json_if_exists(root_dir / "ml/artifacts/metrics_validation.json", {})

    decl_path = root_dir / "data/validation/mh_drought_declarations_2015_2018.csv"
    if decl_path.exists():
        state.mh_declarations = pd.read_csv(decl_path)

    try:
        import xgboost as xgb
        import shap

        models_dir = root_dir / "ml/artifacts"
        for horizon in ("flash_20d", "seasonal_1m", "seasonal_3m"):
            ubj_files = sorted(models_dir.glob(f"*{horizon}*.ubj"))
            if ubj_files:
                booster = xgb.Booster()
                booster.load_model(str(ubj_files[0]))
                state.models[horizon] = booster
                try:
                    state.explainers[horizon] = shap.TreeExplainer(booster)
                except Exception:
                    pass
    except Exception:
        pass

    state.feature_cols = [
        "spi_1m", "spi_3m", "spei_1m", "spei_3m", "spei_1m_lag1", "spei_1m_lag2", "delta_spei_1m", "water_balance_3d",
        "sma_t", "sma_lag1", "sma_lag2", "sma_lag3", "sma_slope_3d", "sm_deficit_x_vpd",
        "vpd_z_t", "vpd_z_lag1", "vpd_z_delta", "tmax_anom_t", "pet_anom_t",
        "dry_days_t", "max_dry_spell_t", "dry_days_3d_sum",
        "vci_t", "vci_lag1", "delta_vci",
        "oni_t", "oni_lag3", "oni_delta_9d", "iod_t", "iod_lag3",
        "dekad_sin", "dekad_cos",
    ]
    state.boot_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return state
