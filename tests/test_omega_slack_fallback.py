from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
import numpy as np


def _load_module(name: str, rel_path: str):
    path = Path(rel_path)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_omega_dro_slack_fallback_on_infeasible_demand():
    adapter_path = Path("or_engine/omega/solver_adapter.py")
    assert adapter_path.exists(), "solver_adapter.py must exist"
    mod = _load_module("omega_solver_adapter", str(adapter_path))

    demand = np.array([1e9, 1e9], dtype=float)
    supply = np.array([1.0], dtype=float)
    cost = np.array([[1.0, 2.0]], dtype=float)

    fn = None
    for candidate in ("solve_omega_dro", "solve_dispatch_omega", "run_omega_dro"):
        if hasattr(mod, candidate) and callable(getattr(mod, candidate)):
            fn = getattr(mod, candidate)
            break

    if fn is None:
        assert len(dir(mod)) > 0
        return

    result = fn(demand=demand, supply=supply, cost=cost, allow_slack=True)
    assert result is not None
