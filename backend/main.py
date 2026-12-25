import time

from fastapi import FastAPI

from backend.config import API_PREFIX, HORIZONS
from backend.talukas import TALUKAS

_T0 = time.perf_counter()

app = FastAPI(title="PROJECT KAIROS - Backend API")

BOOT_MS = round((time.perf_counter() - _T0) * 1000, 1)


@app.get(f"{API_PREFIX}/health")
def health():
    return {
        "status": "ok",
        "offline_mode": True,
        "loaded_talukas": len(TALUKAS),
        "horizons": list(HORIZONS),
        "boot_time_ms": BOOT_MS,
    }
from backend.routers.v3_1 import router as v3_1_router

app.include_router(v3_1_router)
