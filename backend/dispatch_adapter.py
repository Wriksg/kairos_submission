from __future__ import annotations

from typing import Any, Optional
import numpy as np
import pandas as pd

from backend.milp_optimizer import DispatchProblem


def build_dispatch_problem(
    talukas: list[dict[str, Any]],
    reservoirs: dict[str, Any],
    road_matrix: Optional[pd.DataFrame],
    n_tankers: int,
    budget_lakhs: float,
    reservoir_storage_pct: dict[str, float],
) -> DispatchProblem:
    n_t = max(len(talukas), 1)
    taluka_ids = [str(t.get("taluka_id", f"T{i+1:03d}")) for i, t in enumerate(talukas)] or ["T001"]

    if isinstance(reservoirs, dict) and reservoirs:
        reservoir_ids = list(reservoirs.keys())
    else:
        reservoir_ids = ["JAYAKWADI", "YELDARI", "MAJALGAON", "MANJARA", "LOWER_TERNA", "VISHNUPURI"]
    n_r = len(reservoir_ids)

    p_sev = np.array([float(np.clip(t.get("prob_sev", 0.0) or 0.0, 0.0, 1.0)) for t in talukas], dtype=float)
    p_mod = np.array([float(np.clip(t.get("prob_mod", 0.0) or 0.0, 0.0, 1.0)) for t in talukas], dtype=float)
    pops = np.array([float(t.get("population_total", 100000.0) or 100000.0) for t in talukas], dtype=float)

    tanker_volume_kl = 12.0
    demand_kl = np.maximum(tanker_volume_kl, pops * 0.0005 * np.maximum(p_mod, 0.1))

    reservoir_cap_kl = np.zeros(n_r, dtype=float)
    for i, rid in enumerate(reservoir_ids):
        pct = float(reservoir_storage_pct.get(rid, 50.0))
        cap_mcm = 200.0
        if isinstance(reservoirs, dict) and isinstance(reservoirs.get(rid), dict):
            rec = reservoirs[rid]
            cap_mcm = float(
                rec.get("live_storage_mcm")
                or rec.get("designed_live_storage_mcm")
                or rec.get("capacity_mcm")
                or 200.0
            )
        reservoir_cap_kl[i] = max(tanker_volume_kl * 5.0, cap_mcm * (pct / 100.0) * 1000.0)

    road_dist_km = np.full((n_r, n_t), 45.0, dtype=float)
    if road_matrix is not None and not road_matrix.empty:
        cols = {c.lower(): c for c in road_matrix.columns}
        r_col = cols.get("reservoir_id") or cols.get("reservoir") or cols.get("hub_id")
        t_col = cols.get("taluka_id")
        d_col = cols.get("distance_km") or cols.get("road_distance_km") or cols.get("dist_km")
        if r_col and t_col and d_col:
            r_idx = {str(r): i for i, r in enumerate(reservoir_ids)}
            t_idx = {str(t): i for i, t in enumerate(taluka_ids)}
            for _, row in road_matrix.iterrows():
                ri = r_idx.get(str(row[r_col]))
                ti = t_idx.get(str(row[t_col]))
                if ri is not None and ti is not None:
                    try:
                        val = float(row[d_col])
                        if np.isfinite(val) and val > 0:
                            road_dist_km[ri, ti] = val
                    except (TypeError, ValueError):
                        pass

    live_mcm = reservoir_cap_kl / 1000.0
    daily_avail_kl = np.maximum(tanker_volume_kl * float(n_tankers), reservoir_cap_kl * 0.05)

    return DispatchProblem(
        reservoir_ids=reservoir_ids,
        taluka_ids=taluka_ids,
        reservoir_cap_kl=reservoir_cap_kl,
        demand_kl=demand_kl,
        road_dist_km=road_dist_km,
        fuel_rate_inr_per_km=85.0,
        p_sev_synthetic=p_sev,
        p_mod_synthetic=p_mod,
        fleet_max_trips=int(n_tankers),
        budget_inr=float(budget_lakhs) * 100000.0,
        tanker_volume_kl=tanker_volume_kl,
        v_daily_avail_kl=daily_avail_kl,
        current_live_storage_mcm=live_mcm,
        min_reserve_mcm=0.0,
        rural_population_standin=pops,
    )
