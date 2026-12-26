from __future__ import annotations

import math
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


def sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    try:
        import numpy as np
        if isinstance(obj, (np.floating, np.integer)):
            val = float(obj) if isinstance(obj, np.floating) else int(obj)
            if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
                return None
            return val
        if isinstance(obj, np.ndarray):
            return sanitize_json(obj.tolist())
    except Exception:
        pass
    return obj


class WhatIfRequest(BaseModel):
    date: str
    horizon: Literal["flash_20d", "seasonal_1m", "seasonal_3m"] = "flash_20d"
    rain_delta_pct: float = Field(ge=-60.0, le=60.0)
    temp_delta_c: float = Field(ge=-2.0, le=5.0)


class OptimizeDispatchRequest(BaseModel):
    date: str
    horizon: Literal["flash_20d", "seasonal_1m", "seasonal_3m"] = "flash_20d"
    n_tankers: int = Field(ge=0, le=1000)
    budget_lakhs: float = Field(ge=0.0, le=10000.0)
    reservoir_storage_pct: dict[str, float]
    what_if: Optional[WhatIfRequest] = None
