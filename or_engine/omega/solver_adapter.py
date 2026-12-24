from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any


def dispatch_tanker_solve(payload: dict[str, Any], mode: str = "v3_1") -> dict[str, Any]:
    """Optional mode="omega_dro" wrapper preserving v3.1 response keys."""
    if mode != "omega_dro":
        raise ValueError(f"Unsupported dispatch mode: {mode!r}")

    mod_path = Path(__file__).resolve().parent / "two_stage_dro_cvar.py"
    spec = importlib.util.spec_from_file_location("omega_two_stage_dro_cvar", mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {mod_path}")
    mod = sys.modules.get("omega_two_stage_dro_cvar") or importlib.util.module_from_spec(spec)
    if "omega_two_stage_dro_cvar" not in sys.modules:
        sys.modules["omega_two_stage_dro_cvar"] = mod
        spec.loader.exec_module(mod)

    problem = payload.get("omega_problem")
    result = mod.solve_two_stage_dro_cvar(problem) if problem is not None else {"success": False}
    unmet = result.get("unmet_demand", [])
    total_unmet = float(sum(sum(row) for row in unmet)) if unmet else 0.0
    return {
        "allocations": result.get("x_trips", []),
        "unserved_population": total_unmet,
        "total_distance_km": float(result.get("total_distance_km", 0.0)),
        "omega_dro": result,
    }
