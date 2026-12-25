"""Project Kairos v3.1 — Relief dispatch MILP optimizer and greedy baseline."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any
import numpy as np
from scipy.optimize import LinearConstraint, milp


SYNTHETIC_PROVENANCE_FLAG = (
    "SYNTHETIC_STANDIN: P_sev, P_mod, fodder caps, and cropland/population fields "
    "include stand-in values pending Wrik's real forecast/inputs — DO NOT cite as live benchmarks."
)


def derive_demand_kl_standin(
    rural_population_standin: np.ndarray,
    stressed_fraction_standin: np.ndarray,
    lpcd_standin: float = 55.0,
) -> np.ndarray:
    """Trace demand_kl[t] back to rural_population_STANDIN and stressed-fraction _STANDIN."""
    pop = np.asarray(rural_population_standin, dtype=float)
    frac = np.asarray(stressed_fraction_standin, dtype=float)
    stressed_pop = pop * frac
    return (stressed_pop * float(lpcd_standin)) / 1000.0


_NAME_TO_RESERVOIR_ID: dict[str, str] = {
    "jayakwadi (paithan)": "RES_JAY",
    "jayakwadi": "RES_JAY",
    "res jay": "RES_JAY",
    "yeldari": "RES_YEL",
    "res yel": "RES_YEL",
    "majalgaon": "RES_MAJ",
    "res maj": "RES_MAJ",
    "manjara": "RES_MAN",
    "res man": "RES_MAN",
    "lower terna": "RES_TER",
    "lower_terna": "RES_TER",
    "res ter": "RES_TER",
    "vishnupuri": "RES_VIS",
    "res vis": "RES_VIS",
}


def normalize_reservoir_id(raw_id: str) -> str:
    cleaned = str(raw_id or "").strip()
    if not cleaned:
        raise ValueError("Empty reservoir ID")
    upper = cleaned.upper()
    if upper in {"RES_JAY", "RES_YEL", "RES_MAJ", "RES_MAN", "RES_TER", "RES_VIS"}:
        return upper
    normalized = " ".join(cleaned.lower().replace("_", " ").split())
    mapped = _NAME_TO_RESERVOIR_ID.get(cleaned.lower()) or _NAME_TO_RESERVOIR_ID.get(normalized)
    if mapped:
        return mapped
    raise ValueError(f"Unknown reservoir ID: {raw_id!r}")


def _resolve_reservoir_id(rec: dict[str, Any], idx: int) -> str:
    explicit_id = rec.get("reservoir_id") or rec.get("code") or rec.get("id")
    if explicit_id:
        return str(explicit_id)
    name = str(rec.get("name") or "").strip()
    normalized = " ".join(name.lower().replace("_", " ").split())
    mapped = _NAME_TO_RESERVOIR_ID.get(name.lower()) or _NAME_TO_RESERVOIR_ID.get(normalized)
    return mapped if mapped else f"RES_{idx}"


def load_verified_live_storage_mcm(
    snapshot_path: str | Path = "data/processed/reservoir_storage_current.json",
) -> dict[str, float]:
    """Load verified current live-storage observations in MCM by reservoir ID."""
    path = Path(snapshot_path)
    payload = json.loads(path.read_text(encoding="utf-8"))

    observations = payload.get("observations") if isinstance(payload, dict) else None
    if not isinstance(observations, list):
        raise ValueError("Storage snapshot must contain an observations list")

    live_by_id: dict[str, float] = {}

    for observation in observations:
        if not isinstance(observation, dict):
            raise ValueError("Invalid storage observation")

        if observation.get("verification_status") != "VERIFIED":
            continue

        rid = observation.get("reservoir_id")
        if not isinstance(rid, str) or not rid.strip():
            raise ValueError("Verified observation is missing reservoir_id")
        rid = rid.strip()

        if rid in live_by_id:
            raise ValueError(f"Duplicate verified observation for {rid}")

        if observation.get("unit") != "MCM":
            raise ValueError(f"Unsupported storage unit for {rid}")

        value = float(observation["live_storage_mcm"])
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"Invalid live storage value for {rid}")

        live_by_id[rid] = value

    return live_by_id


def load_reservoir_catalog(
    reservoirs_path: str | Path = "data/processed/reservoirs_marathwada.json",
    allocation_fraction: float = 0.05,
    current_live_storage_mcm: dict[str, float] | None = None,
    current_gross_storage_mcm: dict[str, float] | None = None,
    min_reserve_mcm: float = 0.0,
    dead_storage_mcm: dict[str, float] | None = None,
    allow_legacy_design_cap_fallback: bool = False,
) -> tuple[dict[str, float], dict[str, str]]:
    """Return daily extraction caps in kL, using separate scenario snapshots."""
    if current_live_storage_mcm is not None and current_gross_storage_mcm is not None:
        raise ValueError("Supply current live OR current gross storage, not both")

    path = Path(reservoirs_path)
    if not path.exists():
        return {}, {}

    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("reservoirs", payload) if isinstance(payload, dict) else payload

    avail_by_id: dict[str, float] = {}
    names_by_id: dict[str, str] = {}

    if isinstance(records, list):
        for idx, rec in enumerate(records):
            if not isinstance(rec, dict):
                continue

            rid = _resolve_reservoir_id(rec, idx)
            names_by_id[rid] = str(rec.get("name") or rid)

            design = rec.get("designed_live_storage_mcm")
            if design is None:
                avail_by_id[rid] = 0.0
                continue

            design = float(design)
            live = (current_live_storage_mcm or {}).get(rid)
            gross = (current_gross_storage_mcm or {}).get(rid)

            if live is not None:
                usable = max(0.0, float(live) - float(min_reserve_mcm))
            elif gross is not None:
                dead = float((dead_storage_mcm or {}).get(rid, 0.0))
                usable = max(
                    0.0,
                    float(gross) - dead - float(min_reserve_mcm),
                )
            elif allow_legacy_design_cap_fallback:
                usable = design
            else:
                usable = 0.0

            avail_mcm = min(float(allocation_fraction) * design, usable)
            avail_by_id[rid] = avail_mcm * 1e6

    return avail_by_id, names_by_id


def load_reservoir_daily_avail_kl(
    reservoirs_path: str | Path = "data/processed/reservoirs_marathwada.json",
    allocation_fraction: float = 0.05,
    snapshot_path: str | Path = "data/processed/reservoir_storage_current.json",
) -> dict[str, float]:
    """Return verified-current-storage daily extraction caps in kL/day."""
    live_storage = load_verified_live_storage_mcm(snapshot_path)

    avail_by_id, _ = load_reservoir_catalog(
        reservoirs_path=reservoirs_path,
        allocation_fraction=allocation_fraction,
        current_live_storage_mcm=live_storage,
    )
    return avail_by_id


@dataclass(frozen=True)
class DispatchProblem:
    reservoir_ids: list[str]
    taluka_ids: list[str]
    # Shapes: (R,) and (T,)
    reservoir_cap_kl: np.ndarray
    demand_kl: np.ndarray
    # Shape: (R, T)
    road_dist_km: np.ndarray
    fuel_rate_inr_per_km: float
    # Synthetic forecast inputs (shape: (T,))
    p_sev_synthetic: np.ndarray
    p_mod_synthetic: np.ndarray
    # Hard limits
    fleet_max_trips: int
    budget_inr: float
    tanker_volume_kl: float = 12.0
    drought_risk_gate: float = 0.35  # Spec gate: P_mod_j >= 0.35 alone
    rural_population_standin: np.ndarray | None = None
    stressed_fraction_standin: np.ndarray | None = None
    lpcd_standin: float = 55.0
    max_demand_saturation: float = 1.0
    allocation_fraction: float = 0.05
    # Per-reservoir daily extraction cap (kL/day) from live-storage rule.
    v_daily_avail_kl: np.ndarray | None = None
    # Scenario/date snapshot inputs (MCM), separate from static dam metadata.
    current_live_storage_mcm: np.ndarray | None = None
    current_gross_storage_mcm: np.ndarray | None = None
    reservoir_dead_storage_mcm: np.ndarray | None = None
    reservoir_design_storage_mcm: np.ndarray | None = None
    min_reserve_mcm: float = 0.0
    allow_legacy_design_cap_fallback: bool = False
    # Fodder (f_j in ₹ Lakhs, shape (T,))
    rainfed_cropland_km2_standin: np.ndarray | None = None
    fodder_max_lakhs_standin: np.ndarray | None = None
    w_crop: float = 1.0
    fodder_cap_share_standin: float = 0.25
    provenance: str = SYNTHETIC_PROVENANCE_FLAG

    def resolved_v_daily_avail_kl(self) -> np.ndarray:
        if self.v_daily_avail_kl is not None:
            return np.asarray(self.v_daily_avail_kl, dtype=float)

        count = len(self.reservoir_ids)

        if self.current_live_storage_mcm is not None and self.current_gross_storage_mcm is not None:
            raise ValueError("Supply current live OR current gross storage, not both")

        if self.current_live_storage_mcm is not None or self.current_gross_storage_mcm is not None:
            if self.reservoir_design_storage_mcm is None:
                raise ValueError("reservoir_design_storage_mcm is required with storage snapshots")

            design = np.asarray(self.reservoir_design_storage_mcm, dtype=float)
            if design.shape != (count,):
                raise ValueError("Reservoir design storage must have shape (number of reservoirs,)")
            if np.any(~np.isfinite(design)) or np.any(design < 0):
                raise ValueError("Reservoir design storage must be finite and non-negative")

            if self.current_live_storage_mcm is not None:
                current = np.asarray(self.current_live_storage_mcm, dtype=float)
                if current.shape != (count,):
                    raise ValueError("Current live storage must have shape (number of reservoirs,)")
                # WRD/CWC live storage is already net of dead storage.
                usable = np.maximum(0.0, current - self.min_reserve_mcm)
            else:
                current = np.asarray(self.current_gross_storage_mcm, dtype=float)
                if current.shape != (count,):
                    raise ValueError("Current gross storage must have shape (number of reservoirs,)")
                dead = (
                    np.zeros(count, dtype=float)
                    if self.reservoir_dead_storage_mcm is None
                    else np.asarray(self.reservoir_dead_storage_mcm, dtype=float)
                )
                if dead.shape != (count,):
                    raise ValueError("Dead storage must have shape (number of reservoirs,)")
                usable = np.maximum(0.0, current - dead - self.min_reserve_mcm)

            if np.any(~np.isfinite(current)) or np.any(current < 0):
                raise ValueError("Current storage must be finite and non-negative")
            return np.minimum(self.allocation_fraction * design, usable) * 1e6

        if self.allow_legacy_design_cap_fallback:
            design = self.reservoir_design_storage_mcm
            if design is None:
                loaded, _ = load_reservoir_catalog(
                    allocation_fraction=self.allocation_fraction,
                    allow_legacy_design_cap_fallback=True,
                )
                return np.asarray(
                    [loaded.get(rid, 0.0) for rid in self.reservoir_ids],
                    dtype=float,
                )
            design = np.asarray(design, dtype=float)
            if design.shape != (count,):
                raise ValueError("Reservoir design storage must have shape (number of reservoirs,)")
            return np.maximum(0.0, self.allocation_fraction * design) * 1e6

        # Fail closed: static metadata is not evidence of current water.
        return np.zeros(count, dtype=float)

    def resolved_demand_kl(self) -> np.ndarray:
        if self.rural_population_standin is not None and self.stressed_fraction_standin is not None:
            return derive_demand_kl_standin(
                self.rural_population_standin,
                self.stressed_fraction_standin,
                lpcd_standin=self.lpcd_standin,
            )
        return np.asarray(self.demand_kl, dtype=float)

    def display_labels_by_id(self) -> dict[str, str]:
        _, names_by_id = load_reservoir_catalog()
        return {rid: names_by_id.get(rid, rid) for rid in self.reservoir_ids}

    def resolved_cropland_standin(self) -> np.ndarray:
        if self.rainfed_cropland_km2_standin is not None:
            return np.asarray(self.rainfed_cropland_km2_standin, dtype=float)
        return np.ones(len(self.taluka_ids), dtype=float)

    def resolved_fodder_max_lakhs(self) -> np.ndarray:
        if self.fodder_max_lakhs_standin is not None:
            return np.asarray(self.fodder_max_lakhs_standin, dtype=float)
        t_count = len(self.taluka_ids)
        pop_shares = np.maximum(self.demand_kl, 1e-6)
        pop_shares = pop_shares / pop_shares.sum()
        budget_lakhs = float(self.budget_inr) / 1e5
        return self.fodder_cap_share_standin * budget_lakhs * pop_shares


def make_synthetic_drought_probs(
    taluka_ids: list[str], seed: int = 42
) -> tuple[np.ndarray, np.ndarray, str]:
    """Generate clearly-flagged synthetic (P_sev, P_mod) vectors for Talukas."""
    rng = np.random.default_rng(seed)
    n = len(taluka_ids)
    p_sev = np.clip(rng.uniform(0.05, 0.55, size=n), 0.0, 0.85)
    p_mod = np.clip(rng.uniform(0.10, 0.45, size=n) * (1.0 - p_sev), 0.0, 0.90)
    return p_sev, p_mod, SYNTHETIC_PROVENANCE_FLAG


def _priority_weights(prob: DispatchProblem) -> np.ndarray:
    """Risk-weighted value per trip to Taluka j under P_mod >= drought_risk_gate."""
    eligible = (prob.p_mod_synthetic >= prob.drought_risk_gate).astype(float)
    return (1.0 + 2.0 * prob.p_sev_synthetic + 1.0 * prob.p_mod_synthetic) * eligible


def solve_relief_dispatch(prob: DispatchProblem) -> dict[str, Any]:
    """Solve integer trips x[r, t] and continuous fodder f[t] (₹ Lakhs) via MILP (HiGHS)."""
    r_count = len(prob.reservoir_ids)
    t_count = len(prob.taluka_ids)
    n_x = r_count * t_count
    n_vars = n_x + t_count  # [x_flat..., f_lakhs...]

    trip_cost = 2.0 * prob.road_dist_km * prob.fuel_rate_inr_per_km  # INR, shape (R, T)
    eligible_mask = (prob.p_mod_synthetic >= prob.drought_risk_gate).astype(float)
    x_weights = _priority_weights(prob)

    cropland_standin = prob.resolved_cropland_standin()
    f_max_lakhs = prob.resolved_fodder_max_lakhs()
    v_daily_avail = prob.resolved_v_daily_avail_kl()
    demand_kl = prob.resolved_demand_kl()

    r_count = len(prob.reservoir_ids)
    t_count = len(prob.taluka_ids)

    # Edge case 1: Zero-drought scenario -> short-circuit before invoking solver.
    if not np.any(eligible_mask > 0.0):
        return {
            "status": "NO_EMERGENCY_DISPATCH_REQUIRED",
            "x_trips": np.zeros((r_count, t_count), dtype=float),
            "f_fodder_lakhs": np.zeros(t_count, dtype=float),
            "total_tankers_dispatched": 0,
            "total_trips": 0.0,
            "routes": [],
            "total_fodder_lakhs": 0.0,
            "total_cost_inr": 0.0,
            "weighted_score": 0.0,
            "v_daily_avail_kl_used": v_daily_avail,
            "reservoir_display_names": prob.display_labels_by_id(),
            "gated_out_talukas": list(prob.taluka_ids),
            "jaldoot_alert": False,
        }

    # Edge case 2: All reservoirs dry -> zero tanker dispatch, still allocate fodder within budget.
    dry_eps = 1e-6
    if np.all(np.asarray(v_daily_avail, dtype=float) <= dry_eps):
        f_weights_dry = prob.w_crop * prob.p_mod_synthetic * cropland_standin * eligible_mask
        f_dry = np.zeros(t_count, dtype=float)
        rem_budget = float(prob.budget_inr)
        if rem_budget > 0.0 and np.any(eligible_mask > 0.0):
            order = np.argsort(-f_weights_dry)
            for t in order:
                if eligible_mask[t] <= 0.0 or f_weights_dry[t] <= 0.0:
                    continue
                cap_t = max(0.0, float(f_max_lakhs[t]))
                affordable_t = max(0.0, rem_budget / 1e5)
                alloc_t = min(cap_t, affordable_t)
                f_dry[t] = alloc_t
                rem_budget -= alloc_t * 1e5
                if rem_budget <= 1e-9:
                    break

        fodder_cost_inr = float(f_dry.sum() * 1e5)
        weighted_score = float(np.sum(f_weights_dry * f_dry))
        return {
            "status": "RESERVOIR_DEPLETED_FALLBACK",
            "x_trips": np.zeros((r_count, t_count), dtype=float),
            "f_fodder_lakhs": f_dry,
            "total_tankers_dispatched": 0,
            "total_trips": 0.0,
            "routes": [],
            "total_fodder_lakhs": float(f_dry.sum()),
            "total_cost_inr": fodder_cost_inr,
            "weighted_score": weighted_score,
            "v_daily_avail_kl_used": v_daily_avail,
            "reservoir_display_names": prob.display_labels_by_id(),
            "gated_out_talukas": [
                tid for tid, ok in zip(prob.taluka_ids, eligible_mask) if ok == 0.0
            ],
            "jaldoot_alert": True,
        }

    tanker_kl = float(prob.tanker_volume_kl)

    # Objective: maximize sum(x_weights[t]*x[r,t]) + sum(w_crop*p_mod[t]*cropland[t]*f[t])
    f_weights = prob.w_crop * prob.p_mod_synthetic * cropland_standin * eligible_mask
    c = np.concatenate([np.tile(-x_weights, r_count), -f_weights])

    max_per_pair = int(max(prob.fleet_max_trips, 0))
    lb = np.zeros(n_vars, dtype=float)
    ub = np.zeros(n_vars, dtype=float)
    for r in range(r_count):
        for t in range(t_count):
            if eligible_mask[t] > 0.0:
                ub[r * t_count + t] = max_per_pair
    for t in range(t_count):
        ub[n_x + t] = float(f_max_lakhs[t]) if eligible_mask[t] > 0.0 else 0.0

    rows: list[np.ndarray] = []
    lbs: list[float] = []
    ubs: list[float] = []

    # 1a. Reservoir cap (kL)
    for r in range(r_count):
        row = np.zeros(n_vars)
        row[r * t_count : (r + 1) * t_count] = tanker_kl
        rows.append(row)
        lbs.append(-np.inf)
        ubs.append(float(prob.reservoir_cap_kl[r]))

    # 1b. Per-reservoir daily extraction cap V_daily_avail[r] (kL/day)
    for r in range(r_count):
        row = np.zeros(n_vars)
        row[r * t_count : (r + 1) * t_count] = tanker_kl
        rows.append(row)
        lbs.append(-np.inf)
        ubs.append(float(v_daily_avail[r]))

    # 2. Demand saturation
    for t in range(t_count):
        row = np.zeros(n_vars)
        for r in range(r_count):
            row[r * t_count + t] = tanker_kl
        rows.append(row)
        lbs.append(-np.inf)
        ubs.append(float(prob.max_demand_saturation * demand_kl[t]))

    # 3. Fleet limit
    row_fleet = np.zeros(n_vars)
    row_fleet[:n_x] = 1.0
    rows.append(row_fleet)
    lbs.append(-np.inf)
    ubs.append(float(prob.fleet_max_trips))

    # 4. Combined budget: sum(trip_cost * x) + 1e5 * sum(f_lakhs) <= budget_inr
    row_budget = np.zeros(n_vars)
    row_budget[:n_x] = trip_cost.reshape(-1)
    row_budget[n_x:] = 1e5
    rows.append(row_budget)
    lbs.append(-np.inf)
    ubs.append(float(prob.budget_inr))

    constraints = LinearConstraint(np.vstack(rows), lbs, ubs)
    integrality = np.concatenate([np.ones(n_x, dtype=int), np.zeros(t_count, dtype=int)])

    res = milp(c=c, integrality=integrality, bounds=(lb, ub), constraints=constraints)
    if res.x is not None:
        x = np.rint(res.x[:n_x]).reshape(r_count, t_count)
        f_lakhs = np.maximum(res.x[n_x:], 0.0)
    else:
        x = np.zeros((r_count, t_count))
        f_lakhs = np.zeros(t_count)

    trip_cost_total = float((x * trip_cost).sum())
    fodder_cost_inr = float(f_lakhs.sum() * 1e5)
    weighted_score = float((x * x_weights[None, :]).sum() + (f_lakhs * f_weights).sum())

    return {
        "status": res.status,
        "success": bool(res.success),
        "provenance": prob.provenance,
        "x_trips": x,
        "f_fodder_lakhs": f_lakhs,
        "total_trips": float(x.sum()),
        "total_fodder_lakhs": float(f_lakhs.sum()),
        "total_cost_inr": trip_cost_total + fodder_cost_inr,
        "weighted_score": weighted_score,
        "v_daily_avail_kl_used": v_daily_avail,
        "reservoir_display_names": prob.display_labels_by_id(),
        "gated_out_talukas": [
            tid for tid, ok in zip(prob.taluka_ids, eligible_mask) if ok == 0.0
        ],
    }


def solve_naive_greedy_baseline(prob: DispatchProblem) -> dict[str, Any]:
    """Greedy baseline: rank (r, t) by risk/cost ratio without drought-risk gate."""
    r_count = len(prob.reservoir_ids)
    t_count = len(prob.taluka_ids)
    x = np.zeros((r_count, t_count), dtype=float)

    trip_cost = 2.0 * prob.road_dist_km * prob.fuel_rate_inr_per_km
    risk = prob.p_sev_synthetic + prob.p_mod_synthetic
    weights = 1.0 + 2.0 * prob.p_sev_synthetic + 1.0 * prob.p_mod_synthetic
    v_daily_avail = prob.resolved_v_daily_avail_kl()

    eligible_t = prob.p_mod_synthetic >= prob.drought_risk_gate

    candidates = []
    for r in range(r_count):
        for t in range(t_count):
            if not eligible_t[t]:
                continue
            denom = max(float(trip_cost[r, t]), 1e-6)
            candidates.append((float(risk[t]) / denom, r, t))
    candidates.sort(reverse=True)

    tanker_kl = float(prob.tanker_volume_kl)
    rem_res = np.minimum(prob.reservoir_cap_kl.astype(float), v_daily_avail).copy()
    rem_dem = prob.resolved_demand_kl().astype(float).copy()
    rem_fleet = float(prob.fleet_max_trips)
    rem_budget = float(prob.budget_inr)

    for _, r, t in candidates:
        cost = float(trip_cost[r, t])
        if cost <= 0 or cost > rem_budget:
            continue
        max_trips_from_water = np.floor(min(rem_res[r], rem_dem[t]) / tanker_kl)
        avail = min(max_trips_from_water, rem_fleet, np.floor(rem_budget / cost))
        if avail >= 1.0:
            trips = float(avail)
            x[r, t] += trips
            rem_res[r] -= trips * tanker_kl
            rem_dem[t] -= trips * tanker_kl
            rem_fleet -= trips
            rem_budget -= trips * cost

    return {
        "status": 0,
        "success": True,
        "provenance": prob.provenance,
        "x_trips": x,
        "f_fodder_lakhs": np.zeros(t_count),
        "total_trips": float(x.sum()),
        "total_cost_inr": float((x * trip_cost).sum()),
        "weighted_score": float((x * weights[None, :]).sum()),
    }


def verify_hard_constraints(prob: DispatchProblem, sol: dict[str, Any]) -> dict[str, bool]:
    x = sol["x_trips"]
    f_lakhs = sol.get("f_fodder_lakhs", np.zeros(len(prob.taluka_ids)))
    trip_cost = 2.0 * prob.road_dist_km * prob.fuel_rate_inr_per_km
    ineligible_cols = np.where(prob.p_mod_synthetic < prob.drought_risk_gate)[0]
    v_daily_avail = prob.resolved_v_daily_avail_kl()
    f_max_lakhs = prob.resolved_fodder_max_lakhs()

    return {
        "fleet_limit_ok": bool(x.sum() <= prob.fleet_max_trips + 1e-6),
        "reservoir_cap_ok": bool(
            np.all(float(prob.tanker_volume_kl) * x.sum(axis=1) <= prob.reservoir_cap_kl + 1e-6)
        ),
        "v_daily_avail_ok": bool(
            np.all(float(prob.tanker_volume_kl) * x.sum(axis=1) <= v_daily_avail + 1e-6)
        ),
        "fodder_cap_ok": bool(np.all(f_lakhs <= f_max_lakhs + 1e-6)),
        "budget_ok": bool((x * trip_cost).sum() + f_lakhs.sum() * 1e5 <= prob.budget_inr + 1e-6),
        "demand_saturation_ok": bool(
            np.all(
                float(prob.tanker_volume_kl) * x.sum(axis=0)
                <= prob.max_demand_saturation * prob.resolved_demand_kl() + 1e-6
            )
        ),
        "drought_gate_ok": bool(
            len(ineligible_cols) == 0 or np.all(x[:, ineligible_cols] == 0.0)
        ),
    }


def verified_gain_pct(
    milp_sol: dict[str, Any],
    greedy_sol: dict[str, Any],
    prob: DispatchProblem | None = None,
) -> float | None:
    """Return % gain over greedy only when greedy is gate-compliant; else None."""
    if prob is not None:
        checks = verify_hard_constraints(prob, greedy_sol)
        if not checks["drought_gate_ok"] or not checks["budget_ok"]:
            return None

    base = float(greedy_sol["weighted_score"])
    if base <= 0.0:
        return None
    return 100.0 * (float(milp_sol["weighted_score"]) - base) / base


def verified_gain_pct_people(
    milp_people_protected: float,
    greedy_people_protected: float,
) -> float | None:
    """Return % gain in people protected, MILP vs greedy. None if greedy protected 0 (undefined ratio)."""
    if greedy_people_protected is None or greedy_people_protected <= 0.0:
        return None
    return 100.0 * (milp_people_protected - greedy_people_protected) / greedy_people_protected


def _report_case(label: str, prob: DispatchProblem) -> dict[str, Any]:
    milp_res = solve_relief_dispatch(prob)
    greedy_res = solve_naive_greedy_baseline(prob)
    checks = verify_hard_constraints(prob, milp_res)
    v_avail = prob.resolved_v_daily_avail_kl()
    res_sums = milp_res["x_trips"].sum(axis=1)
    tal_sums = milp_res["x_trips"].sum(axis=0)
    total_cost = milp_res["total_cost_inr"]
    binding = {
        "fleet": abs(milp_res["total_trips"] - prob.fleet_max_trips) <= 1e-6,
        "budget": abs(total_cost - prob.budget_inr) <= 1e-2,
        "reservoir_cap": [
            bool(abs(a - b) <= 1e-6)
            for a, b in zip(res_sums * prob.tanker_volume_kl, prob.reservoir_cap_kl)
        ],
        "v_daily_avail": [
            bool(abs(a - b) <= 1e-6)
            for a, b in zip(res_sums * prob.tanker_volume_kl, v_avail)
        ],
        "demand_sat": [
            bool(abs(a - b) <= 1e-6)
            for a, b in zip(
                tal_sums * prob.tanker_volume_kl,
                prob.max_demand_saturation * prob.resolved_demand_kl(),
            )
        ],
    }
    gain = verified_gain_pct(milp_res, greedy_res, prob)
    print(f"=== {label} ===")
    print("checks:", checks)
    print("binding:", binding)
    print("dispatch_by_reservoir:", dict(zip(prob.reservoir_ids, res_sums.tolist())))
    print("f_fodder_lakhs:", milp_res["f_fodder_lakhs"].tolist())
    print("MILP score/cost/trips:", milp_res["weighted_score"], total_cost, milp_res["total_trips"])
    print("Greedy score/cost/trips:", greedy_res["weighted_score"], greedy_res["total_cost_inr"], greedy_res["total_trips"])
    print("verified_gain_pct:", gain)
    return milp_res


if __name__ == "__main__":
    loaded_avail = load_reservoir_daily_avail_kl()
    print("Loaded V_daily_avail_kl from JSON:", loaded_avail)

    base_prob = DispatchProblem(
        reservoir_ids=["RES_JAY", "RES_YEL"],
        taluka_ids=["T1_HIGH", "T2_MED", "T3_LOW_GATED"],
        reservoir_cap_kl=np.array([3.0, 3.0]),
        demand_kl=np.array([5.0, 5.0, 5.0]),
        road_dist_km=np.array([[20.0, 30.0, 10.0], [25.0, 35.0, 15.0]]),
        fuel_rate_inr_per_km=42.0,
        p_sev_synthetic=np.array([0.50, 0.20, 0.05]),
        p_mod_synthetic=np.array([0.40, 0.36, 0.05]),
        fleet_max_trips=4,
        budget_inr=500000.0,
        drought_risk_gate=0.35,
        v_daily_avail_kl=np.array([3.0, 3.0]),
    )
    base_res = _report_case("3-Taluka Baseline", base_prob)

    # Stress test: throttle RES_JAY daily extraction cap down to 1.0 kL/day
    stressed_prob = DispatchProblem(
        reservoir_ids=base_prob.reservoir_ids,
        taluka_ids=base_prob.taluka_ids,
        reservoir_cap_kl=base_prob.reservoir_cap_kl,
        demand_kl=base_prob.demand_kl,
        road_dist_km=base_prob.road_dist_km,
        fuel_rate_inr_per_km=base_prob.fuel_rate_inr_per_km,
        p_sev_synthetic=base_prob.p_sev_synthetic,
        p_mod_synthetic=base_prob.p_mod_synthetic,
        fleet_max_trips=base_prob.fleet_max_trips,
        budget_inr=base_prob.budget_inr,
        drought_risk_gate=base_prob.drought_risk_gate,
        v_daily_avail_kl=np.array([1.0, 3.0]),
    )
    stress_res = _report_case("Stress: RES_JAY V_daily_avail=1.0", stressed_prob)
    assert stress_res["x_trips"][0].sum() <= base_res["x_trips"][0].sum()


def _reservoir_binding_flags(
    prob: DispatchProblem,
    sol: dict[str, Any],
    tol: float = 1e-6,
) -> dict[str, bool]:
    tanker_kl = float(getattr(prob, "tanker_volume_kl", 12.0))
    v_avail = np.asarray(prob.resolved_v_daily_avail_kl(), dtype=float)
    used_kl = tanker_kl * np.asarray(sol["x_trips"], dtype=float).sum(axis=1)
    return {
        rid: bool(abs(used_kl[i] - v_avail[i]) <= tol and v_avail[i] > tol)
        for i, rid in enumerate(prob.reservoir_ids)
    }


def solve_with_sensitivity(
    baseline_prob: DispatchProblem,
    shocked_prob: DispatchProblem,
) -> dict[str, Any]:
    """Run baseline and shocked DispatchProblems through solve_relief_dispatch and diff."""
    base_sol = solve_relief_dispatch(baseline_prob)
    shock_sol = solve_relief_dispatch(shocked_prob)

    base_trips = float(base_sol.get("total_trips", np.asarray(base_sol["x_trips"]).sum()))
    shock_trips = float(shock_sol.get("total_trips", np.asarray(shock_sol["x_trips"]).sum()))

    base_bind = _reservoir_binding_flags(baseline_prob, base_sol)
    shock_bind = _reservoir_binding_flags(shocked_prob, shock_sol)
    newly_capped = [
        rid for rid in baseline_prob.reservoir_ids
        if (not base_bind.get(rid, False)) and shock_bind.get(rid, False)
    ]

    base_x = np.asarray(base_sol["x_trips"], dtype=float)
    shock_x = np.asarray(shock_sol["x_trips"], dtype=float)
    route_shifts = []
    for r, rid in enumerate(baseline_prob.reservoir_ids):
        for t, tid in enumerate(baseline_prob.taluka_ids):
            diff = float(shock_x[r, t] - base_x[r, t])
            if abs(diff) > 1e-9:
                route_shifts.append({
                    "reservoir_id": rid,
                    "taluka_id": tid,
                    "baseline_trips": float(base_x[r, t]),
                    "shocked_trips": float(shock_x[r, t]),
                    "delta_trips": diff,
                })

    return {
        "provenance": "SYNTHETIC_SENSITIVITY_DELTA",
        "baseline": base_sol,
        "shocked": shock_sol,
        "delta": {
            "additional_tankers_needed": shock_trips - base_trips,
            "supply_capped_trip_loss": max(0.0, base_trips - shock_trips),
            "baseline_total_trips": base_trips,
            "shocked_total_trips": shock_trips,
            "baseline_v_daily_avail_binding": base_bind,
            "shocked_v_daily_avail_binding": shock_bind,
            "newly_capped_reservoirs": newly_capped,
            "baseline_constraints_ok": verify_hard_constraints(baseline_prob, base_sol),
            "shocked_constraints_ok": verify_hard_constraints(shocked_prob, shock_sol),
            "route_shifts": route_shifts,
        },
    }


def dispatch_relief_problem(
    prob: DispatchProblem,
    *,
    mode: str = "v3.1",
    omega_problem: Any | None = None,
    allow_synthetic_scenarios: bool = False,
) -> dict[str, Any]:
    if mode == "v3.1":
        sol = solve_relief_dispatch(prob)
        return {**sol, "solver_mode": "v3.1"}

    if mode != "omega_dro":
        raise ValueError(f"Unsupported solver mode: {mode!r}")

    if omega_problem is None:
        raise ValueError("omega_problem is required when mode='omega_dro'")

    if getattr(omega_problem, "base", None) is not prob:
        raise ValueError("omega_problem.base must reference the exact DispatchProblem instance")

    if allow_synthetic_scenarios or getattr(omega_problem, "allow_synthetic_scenarios", False):
        raise ValueError("Synthetic scenarios are disallowed in production omega_dro mode")

    if getattr(omega_problem, "fleet_size", 0) <= 0:
        raise ValueError("omega_problem.fleet_size must be positive")

    if getattr(omega_problem, "max_trips_per_tanker", 0) <= 0:
        raise ValueError("omega_problem.max_trips_per_tanker must be positive")

    from or_engine.omega.two_stage_dro_cvar import solve_two_stage_dro_cvar

    omega_sol = solve_two_stage_dro_cvar(omega_problem)
    if omega_sol.get("scenarios_are_synthetic", False):
        raise ValueError("Omega solver returned synthetic scenarios in production mode")

    return {
        **omega_sol,
        "solver_mode": "omega_dro",
    }
