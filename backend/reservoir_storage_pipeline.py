"""Validated current reservoir storage snapshots.

Static reservoir design metadata and current observations are deliberately
stored separately. Only fresh, verified WRD live-storage observations are
returned to the optimizer.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


DEFAULT_CATALOG = Path("data/processed/reservoirs_marathwada.json")
DEFAULT_SNAPSHOT = Path("data/processed/reservoir_storage_current.json")
WRD_SOURCE_NAME = "Maharashtra WRD Pravah-AI daily storage report"
WRD_SOURCE_URL = "https://mwrdpravah.in/damsafety/control/pdfLatestReportEng"
CAPACITY_TOLERANCE_MCM = 0.1


def _parse_aware_datetime(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return parsed.astimezone(timezone.utc)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_verified_current_live_storage(
    catalog_path: str | Path = DEFAULT_CATALOG,
    snapshot_path: str | Path = DEFAULT_SNAPSHOT,
    *,
    now: datetime | None = None,
    max_age: timedelta = timedelta(hours=36),
) -> tuple[dict[str, float], dict[str, Any]]:
    """Return {reservoir_id: live_storage_mcm} for valid fresh observations.

    Invalid, missing, duplicate, stale, and unverified records are excluded.
    The optimizer therefore receives no value for those reservoirs and its
    existing fail-closed behavior resolves their available storage to zero.
    """
    now_utc = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    if now_utc.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    if max_age.total_seconds() <= 0:
        raise ValueError("max_age must be positive")

    catalog = _load_json(Path(catalog_path))
    catalog_rows = catalog.get("reservoirs", [])
    design_by_id: dict[str, float] = {}
    for row in catalog_rows:
        rid = row.get("reservoir_id")
        design = row.get("designed_live_storage_mcm")
        if not rid or design is None:
            continue
        try:
            design_value = float(design)
        except (TypeError, ValueError):
            continue
        if math.isfinite(design_value) and design_value >= 0:
            design_by_id[str(rid)] = design_value

    payload = _load_json(Path(snapshot_path))
    if not isinstance(payload, dict) or not isinstance(payload.get("observations"), list):
        raise ValueError("Snapshot must contain an observations array")

    observations = payload["observations"]
    counts: dict[str, int] = {}
    for row in observations:
        if isinstance(row, dict) and row.get("reservoir_id"):
            rid = str(row["reservoir_id"])
            counts[rid] = counts.get(rid, 0) + 1

    accepted: dict[str, float] = {}
    rejected: dict[str, str] = {}

    for row in observations:
        if not isinstance(row, dict):
            continue
        rid = str(row.get("reservoir_id") or "")
        if not rid:
            rejected["<missing-id>"] = "missing_reservoir_id"
            continue
        if rid not in design_by_id:
            rejected[rid] = "unknown_reservoir_id"
            continue
        if counts.get(rid, 0) != 1:
            rejected[rid] = "duplicate_reservoir_id"
            continue
        if row.get("verification_status") != "VERIFIED":
            rejected[rid] = "not_verified"
            continue
        if row.get("unit") != "MCM":
            rejected[rid] = "unsupported_unit"
            continue
        if row.get("source_name") != WRD_SOURCE_NAME:
            rejected[rid] = "unapproved_source_name"
            continue
        if row.get("source_url") != WRD_SOURCE_URL:
            rejected[rid] = "unapproved_source_url"
            continue

        value = row.get("live_storage_mcm")
        if isinstance(value, bool):
            rejected[rid] = "invalid_storage_value"
            continue
        try:
            value = float(value)
        except (TypeError, ValueError):
            rejected[rid] = "invalid_storage_value"
            continue
        if not math.isfinite(value) or value < 0:
            rejected[rid] = "invalid_storage_value"
            continue
        if value > design_by_id[rid] + CAPACITY_TOLERANCE_MCM:
            rejected[rid] = "above_design_capacity"
            continue

        observed_at = _parse_aware_datetime(row.get("observed_at"))
        retrieved_at = _parse_aware_datetime(row.get("retrieved_at"))
        if observed_at is None or retrieved_at is None:
            rejected[rid] = "missing_or_timezone_naive_timestamp"
            continue
        if observed_at > now_utc + timedelta(minutes=5):
            rejected[rid] = "observation_in_future"
            continue
        if retrieved_at > now_utc + timedelta(minutes=5):
            rejected[rid] = "retrieval_in_future"
            continue
        if observed_at - retrieved_at > timedelta(minutes=5):
            rejected[rid] = "observation_after_retrieval"
            continue
        if now_utc - observed_at > max_age:
            rejected[rid] = "stale_observation"
            continue

        accepted[rid] = value

    diagnostics = {
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "missing_reservoir_ids": sorted(set(design_by_id) - set(counts)),
        "rejected": rejected,
        "max_age_hours": max_age.total_seconds() / 3600,
    }
    return accepted, diagnostics
