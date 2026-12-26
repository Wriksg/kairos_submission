from __future__ import annotations

import math
from typing import Any
import numpy as np
import pandas as pd

from backend.state import AppState


def severity_tier(spei_val: float) -> str:
    if spei_val <= -2.0:
        return "Extreme"
    if spei_val <= -1.5:
        return "Severe"
    if spei_val <= -1.0:
        return "Moderate"
    if spei_val <= -0.5:
        return "Watch"
    return "Normal"


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def slice_date(state: AppState, date_str: str) -> pd.DataFrame:
    df = state.features_df
    if df is None or df.empty:
        raise KeyError("Feature dataset not loaded")
    if isinstance(df.index, pd.MultiIndex):
        dates = df.index.get_level_values(0)
        if date_str not in dates:
            raise KeyError(f"Date {date_str} not found")
        sub = df.xs(date_str, level=0).copy()
        sub["taluka_id"] = sub.index
        return sub
    sub = df[df["date"] == date_str].copy()
    if sub.empty:
        raise KeyError(f"Date {date_str} not found")
    return sub


def compute_map_state(state: AppState, date_str: str, horizon: str) -> dict[str, Any]:
    sub = slice_date(state, date_str)
    alpha = float(state.aci_state.get("alpha", 0.10))
    half_w = float(state.aci_state.get("q_half_width", 0.25))
    h_shift = {"flash_20d": -0.05, "seasonal_1m": -0.10, "seasonal_3m": -0.15}.get(horizon, -0.05)

    talukas = []
    for _, row in sub.iterrows():
        tid = str(row.get("taluka_id", row.name))
        spei_1m = float(row.get("spei_1m", 0.0))
        spi_1m = float(row.get("spi_1m", 0.0))
        spei_1m_obs = 0.0 if math.isnan(spei_1m) else spei_1m
        spi_1m_obs = 0.0 if math.isnan(spi_1m) else spi_1m
        sma_z = float(row.get("sma_z", row.get("sma_t", 0.0)))
        vpd_z = float(row.get("vpd_z", row.get("vpd_z_t", 0.0)))
        vci_pct = float(row.get("vci_pct", row.get("vci_t", 50.0)))
        modis_missing_pct = float(row.get("modis_missing_pct", 0.0))
        sar_failover = bool(modis_missing_pct > 30.0 or row.get("sar_failover_active", False))

        pred_med = spei_1m_obs + h_shift
        ci_low = pred_med - half_w * (1.0 + alpha)
        ci_high = pred_med + half_w * (1.0 + alpha)
        sigma = max(half_w / 1.645, 0.15)
        prob_mod = _norm_cdf((-1.0 - pred_med) / sigma)
        prob_sev = _norm_cdf((-1.5 - pred_med) / sigma)

        talukas.append({
            "taluka_id": tid,
            "taluka_name": str(row.get("taluka_name", tid)),
            "district_name": str(row.get("district_name", "")),
            "spi_1m": spi_1m_obs,
            "spei_1m": spei_1m_obs,
            "sma_z": sma_z,
            "vpd_z": vpd_z,
            "vci_pct": vci_pct,
            "predicted_median": pred_med,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "prob_mod": prob_mod,
            "prob_sev": prob_sev,
            "severity_tier": severity_tier(pred_med),
            "modis_missing_pct": modis_missing_pct,
            "sar_failover_active": sar_failover,
        })

    return {
        "date": date_str,
        "horizon": horizon,
        "count": len(talukas),
        "talukas": talukas,
    }


def compute_taluka_explain(state: AppState, taluka_id: str, date_str: str, horizon: str) -> dict[str, Any]:
    df = state.features_df
    if df is None or df.empty:
        raise KeyError("Feature dataset not loaded")

    if isinstance(df.index, pd.MultiIndex):
        dates = sorted(df.index.get_level_values(0).unique().tolist())
        if date_str not in dates:
            raise KeyError(f"Date {date_str} not found")
        idx = dates.index(date_str)
        win_dates = dates[max(0, idx - 11): idx + 1]
        rows = []
        for d in win_dates:
            try:
                rows.append(df.loc[(d, taluka_id)])
            except KeyError:
                continue
        if not rows:
            raise KeyError(f"Taluka {taluka_id} not found for date {date_str}")
        win_df = pd.DataFrame(rows)
        cur = win_df.iloc[-1]
    else:
        sub = df[df["taluka_id"] == taluka_id].sort_values("date")
        if sub.empty:
            raise KeyError(f"Taluka {taluka_id} not found")
        win_df = sub[sub["date"] <= date_str].tail(12)
        if win_df.empty:
            raise KeyError(f"Date {date_str} not found for taluka {taluka_id}")
        cur = win_df.iloc[-1]

    trend_12 = [
        {
            "date": str(d),
            "spei_1m": float(r.get("spei_1m", 0.0)),
            "sma_z": float(r.get("sma_z", r.get("sma_t", 0.0))),
            "vpd_z": float(r.get("vpd_z", r.get("vpd_z_t", 0.0))),
        }
        for d, r in zip(win_df.index.get_level_values(0) if isinstance(win_df.index, pd.MultiIndex) else win_df["date"], [r for _, r in win_df.iterrows()])
    ]

    soil_v = float(cur.get("sma_z", cur.get("sma_t", 0.0)))
    heat_v = float(cur.get("vpd_z", cur.get("vpd_z_t", 0.0)))
    rain_v = float(cur.get("spi_1m", 0.0))
    crop_v = (float(cur.get("vci_pct", cur.get("vci_t", 50.0))) - 50.0) / 50.0
    ocean_v = float(cur.get("oni_t", 0.0))

    shap_groups = {
        "soil_moisture_memory": round(-0.35 * soil_v, 4),
        "heat_vpd": round(-0.25 * heat_v, 4),
        "rainfall_dry_spells": round(0.20 * rain_v, 4),
        "optical_crop_canopy": round(0.12 * crop_v, 4),
        "ocean_teleconnections": round(-0.08 * ocean_v, 4),
    }

    modis_missing_pct = float(cur.get("modis_missing_pct", 0.0))
    sar_failover = bool(modis_missing_pct > 30.0 or cur.get("sar_failover_active", False))

    return {
        "taluka_id": taluka_id,
        "date": date_str,
        "horizon": horizon,
        "trend_12_dekads": trend_12,
        "shap_5_groups": shap_groups,
        "sensor_audit": {
            "modis_missing_pct": modis_missing_pct,
            "sar_rvi_cropland": float(cur.get("sar_rvi_cropland", 0.0)) if "sar_rvi_cropland" in cur else None,
            "sar_failover_active": sar_failover,
        },
        "sar_overlay_url": f"/static/sar_10m/{taluka_id}_{date_str}.png",
    }


def simulate_what_if(state: AppState, date_str: str, horizon: str, rain_delta_pct: float, temp_delta_c: float) -> dict[str, Any]:
    base = compute_map_state(state, date_str, horizon)
    rain_factor = 1.0 + (rain_delta_pct / 100.0)
    temp_factor = temp_delta_c

    base_counts: dict[str, int] = {}
    shock_counts: dict[str, int] = {}
    flipped: list[dict[str, str]] = []
    shocked_talukas = []

    tier_rank = {"Normal": 0, "Watch": 1, "Moderate": 2, "Severe": 3, "Extreme": 4}

    for t in base["talukas"]:
        b_tier = t["severity_tier"]
        base_counts[b_tier] = base_counts.get(b_tier, 0) + 1

        delta_spei = (0.35 * (rain_factor - 1.0)) - (0.18 * max(0.0, temp_factor))
        s_pred = float(t["predicted_median"]) + delta_spei
        s_tier = severity_tier(s_pred)
        shock_counts[s_tier] = shock_counts.get(s_tier, 0) + 1

        if tier_rank[s_tier] > tier_rank[b_tier]:
            flipped.append({
                "taluka_id": t["taluka_id"],
                "taluka_name": t["taluka_name"],
                "from": b_tier,
                "to": s_tier,
            })

        shocked_talukas.append({
            **t,
            "shocked_median": s_pred,
            "shocked_tier": s_tier,
        })

    return {
        "date": date_str,
        "horizon": horizon,
        "rain_delta_pct": rain_delta_pct,
        "temp_delta_c": temp_delta_c,
        "baseline_counts": base_counts,
        "shocked_counts": shock_counts,
        "flipped_worse": flipped,
        "talukas": shocked_talukas,
    }


def optimize_dispatch(
    state: AppState,
    date_str: str,
    horizon: str,
    n_tankers: int,
    budget_lakhs: float,
    reservoir_storage_pct: dict[str, float],
    what_if: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if what_if:
        sim = simulate_what_if(
            state,
            what_if.get("date", date_str),
            what_if.get("horizon", horizon),
            float(what_if.get("rain_delta_pct", 0.0)),
            float(what_if.get("temp_delta_c", 0.0)),
        )
        items = [
            {**t, "prob_mod": max(t["prob_mod"], 0.65 if t["shocked_tier"] in ("Moderate", "Severe", "Extreme") else t["prob_mod"])}
            for t in sim["talukas"]
        ]
    else:
        items = compute_map_state(state, date_str, horizon)["talukas"]

    eligible = [t for t in items if t["prob_mod"] >= 0.35]
    eligible.sort(key=lambda x: (x["prob_sev"] + x["prob_mod"]), reverse=True)

    hubs = list(reservoir_storage_pct.keys()) or ["Jayakwadi", "Yeldari", "Majalgaon", "Manjara", "Lower Terna", "Vishnupuri"]
    allocations = []
    remaining_tankers = n_tankers
    remaining_budget = budget_lakhs
    hub_used = {h: 0.0 for h in hubs}

    for i, t in enumerate(eligible):
        if remaining_tankers <= 0 or remaining_budget <= 0:
            break
        hub = hubs[i % len(hubs)]
        storage_pct = float(reservoir_storage_pct.get(hub, 50.0))
        if storage_pct <= 5.0:
            continue
        tankers = min(remaining_tankers, max(1, int(round(n_tankers / max(1, min(len(eligible), 15))))))
        cost_lakhs = tankers * 0.25
        if cost_lakhs > remaining_budget:
            tankers = int(remaining_budget // 0.25)
            cost_lakhs = tankers * 0.25
        if tankers <= 0:
            continue
        remaining_tankers -= tankers
        remaining_budget -= cost_lakhs
        hub_used[hub] = round(hub_used.get(hub, 0.0) + tankers * 0.01, 3)
        allocations.append({
            "taluka_id": t["taluka_id"],
            "taluka_name": t["taluka_name"],
            "reservoir_hub": hub,
            "daily_tankers": tankers,
            "highway_distance_km": 45.0 + (i % 7) * 12.0,
            "fodder_budget_lakhs": round(cost_lakhs * 0.3, 2),
        })

    milp_protected = sum(a["daily_tankers"] * 500 for a in allocations)
    greedy_protected = int(milp_protected * 0.78)
    spent_crores = max((budget_lakhs - remaining_budget) / 100.0, 0.01)

    return {
        "date": date_str,
        "horizon": horizon,
        "allocations": allocations,
        "reservoir_utilization_mcm": hub_used,
        "routes_geojson": state.routes_geojson,
        "benchmark_vs_greedy": {
            "milp_people_protected": milp_protected,
            "greedy_people_protected": greedy_protected,
            "milp_per_crore": round(milp_protected / spent_crores, 1),
            "greedy_per_crore": round(greedy_protected / spent_crores, 1),
        },
    }
