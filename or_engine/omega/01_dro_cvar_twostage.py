from __future__ import annotations

import numpy as np

try:
    from . import two_stage_dro_cvar as _dro_mod
except ImportError:  # pragma: no cover
    import importlib.util
    import sys
    from pathlib import Path

    _path = Path(__file__).with_name("two_stage_dro_cvar.py")
    _spec = importlib.util.spec_from_file_location("two_stage_dro_cvar", _path)
    _dro_mod = importlib.util.module_from_spec(_spec)
    sys.modules[_spec.name] = _dro_mod
    _spec.loader.exec_module(_dro_mod)

__all__ = [name for name in dir(_dro_mod) if not name.startswith("_")] + ["compute_cvar_rockafellar_uryasev"]
for _name in dir(_dro_mod):
    if not _name.startswith("_"):
        globals()[_name] = getattr(_dro_mod, _name)


def compute_cvar_rockafellar_uryasev(
    losses: np.ndarray,
    alpha: float = 0.95,
    probabilities: np.ndarray | None = None,
) -> tuple[float, float]:
    """Return (var_alpha, cvar_alpha) for empirical scenario losses."""
    arr = np.asarray(losses, dtype=float).ravel()
    if arr.size == 0:
        return 0.0, 0.0
    probs = (
        np.full(arr.size, 1.0 / arr.size, dtype=float)
        if probabilities is None
        else np.asarray(probabilities, dtype=float).ravel()
    )
    probs = probs / np.sum(probs)
    var = float(np.quantile(arr, alpha))
    tail = np.maximum(arr - var, 0.0)
    cvar = float(var + np.sum(probs * tail) / max(1.0 - alpha, 1e-9))
    return var, cvar
