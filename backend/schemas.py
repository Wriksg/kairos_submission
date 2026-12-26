from __future__ import annotations

import math
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field

HorizonType = Literal["flash_20d", "seasonal_1m", "seasonal_3m"]


def sanitize_json(obj: Any) -> Any:
    """Recursively convert NaN/Inf, numpy arrays, and numpy scalars into JSON-safe values."""
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if hasattr(obj, "tolist") and not isinstance(obj, (str, bytes)):
        return sanitize_json(obj.tolist())
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if hasattr(obj, "item"):
        return sanitize_json(obj.item())
    return obj


class WhatIfRequest(BaseModel):
    date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    horizon: HorizonType = "flash_20d"
    rain_delta_pct: float = Field(0.0, ge=-60.0, le=60.0)
    temp_delta_c: float = Field(0.0, ge=-2.0, le=5.0)


class OptimizeDispatchRequest(BaseModel):
    date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    horizon: HorizonType = "flash_20d"
    n_tankers: int = Field(120, ge=0, le=1000)
    budget_lakhs: float = Field(1200.0, ge=0.0, le=10000.0)
    reservoir_storage_pct: dict[str, float] = Field(default_factory=dict)
    what_if: Optional[WhatIfRequest] = None


class HealthResponse(BaseModel):
    status: str
    offline_mode: bool
    loaded_talukas: int
    loaded_models: list[str]
    boot_time_ms: float
