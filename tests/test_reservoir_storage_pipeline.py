import json
from datetime import datetime, timedelta, timezone

import pytest

from backend.reservoir_storage_pipeline import (
    WRD_SOURCE_NAME,
    WRD_SOURCE_URL,
    load_verified_current_live_storage,
)


NOW = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def files(tmp_path):
    catalog = tmp_path / "catalog.json"
    snapshot = tmp_path / "snapshot.json"
    catalog.write_text(json.dumps({
        "reservoirs": [
            {"reservoir_id": "RES_JAY", "name": "Jayakwadi",
             "designed_live_storage_mcm": 2170.93},
            {"reservoir_id": "RES_MAN", "name": "Manjara",
             "designed_live_storage_mcm": 176.96},
        ]
    }), encoding="utf-8")
    return catalog, snapshot


def record(rid="RES_JAY", value=100.0, **overrides):
    row = {
        "reservoir_id": rid,
        "live_storage_mcm": value,
        "unit": "MCM",
        "observed_at": "2026-12-22T10:00:00+05:30",
        "retrieved_at": "2026-12-22T10:05:00+05:30",
        "source_name": WRD_SOURCE_NAME,
        "source_url": WRD_SOURCE_URL,
        "verification_status": "VERIFIED",
    }
    row.update(overrides)
    return row


def write_snapshot(path, observations):
    path.write_text(json.dumps({"observations": observations}), encoding="utf-8")


def load(files, rows):
    catalog, snapshot = files
    write_snapshot(snapshot, rows)
    return load_verified_current_live_storage(
        catalog, snapshot, now=NOW, max_age=timedelta(hours=36)
    )


def test_accepts_fresh_verified_wrd_live_storage(files):
    accepted, report = load(files, [record(value=100.25)])
    assert accepted == {"RES_JAY": 100.25}
    assert report["accepted_count"] == 1


def test_zero_live_storage_is_a_valid_observation(files):
    accepted, report = load(files, [record("RES_MAN", 0.0)])
    assert accepted == {"RES_MAN": 0.0}
    assert report["accepted_count"] == 1


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"verification_status": "UNVERIFIED"}, "not_verified"),
        ({"unit": "KL"}, "unsupported_unit"),
        ({"live_storage_mcm": -1}, "invalid_storage_value"),
        ({"live_storage_mcm": float("nan")}, "invalid_storage_value"),
        ({"live_storage_mcm": 9999}, "above_design_capacity"),
        ({"observed_at": "2026-12-22T10:00:00"}, "missing_or_timezone_naive_timestamp"),
        ({"source_url": "https://example.com/report.pdf"}, "unapproved_source_url"),
    ],
)
def test_rejects_invalid_observations(files, changes, reason):
    accepted, report = load(files, [record(**changes)])
    assert accepted == {}
    assert report["rejected"]["RES_JAY"] == reason


def test_rejects_stale_observation(files):
    old = (NOW - timedelta(hours=40)).isoformat()
    accepted, report = load(files, [record(observed_at=old)])
    assert accepted == {}
    assert report["rejected"]["RES_JAY"] == "stale_observation"


def test_rejects_unknown_reservoir_id(files):
    accepted, report = load(files, [record("RES_UNKNOWN", 10)])
    assert accepted == {}
    assert report["rejected"]["RES_UNKNOWN"] == "unknown_reservoir_id"


def test_duplicate_reservoir_ids_are_rejected(files):
    accepted, report = load(files, [record(), record(value=101)])
    assert accepted == {}
    assert report["rejected"]["RES_JAY"] == "duplicate_reservoir_id"


def test_missing_observation_is_reported_and_not_invented(files):
    accepted, report = load(files, [])
    assert accepted == {}
    assert report["missing_reservoir_ids"] == ["RES_JAY", "RES_MAN"]


def test_empty_snapshot_fails_closed(files):
    accepted, report = load(files, [])
    assert accepted == {}
    assert report["accepted_count"] == 0
    assert report["missing_reservoir_ids"] == ["RES_JAY", "RES_MAN"]
