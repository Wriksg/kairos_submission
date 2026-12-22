import json
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from backend.reservoir_storage_pipeline import (
    WRD_SOURCE_NAME,
    WRD_SOURCE_URL,
)
from backend import reservoir_storage_updater as updater


IST = ZoneInfo("Asia/Kolkata")

CATALOG_ROWS = [
    ("RES_JAY", 2170.93),
    ("RES_YEL", 809.77),
    ("RES_MAJ", 311.30),
    ("RES_MAN", 176.96),
    ("RES_TER", 91.22),
    ("RES_VIS", 80.79),
]


@pytest.fixture
def catalog(tmp_path):
    path = tmp_path / "catalog.json"
    path.write_text(
        json.dumps({
            "reservoirs": [
                {
                    "reservoir_id": rid,
                    "designed_live_storage_mcm": capacity,
                }
                for rid, capacity in CATALOG_ROWS
            ]
        }),
        encoding="utf-8",
    )
    return path


@pytest.fixture
def existing_snapshot(tmp_path):
    path = tmp_path / "snapshot.json"
    original = {
        "schema_version": 1,
        "source_system": WRD_SOURCE_NAME,
        "observations": [{"sentinel": "preserve-this"}],
    }
    path.write_text(json.dumps(original), encoding="utf-8")
    return path, path.read_bytes()


def valid_observations(retrieved_at):
    return [
        {
            "reservoir_id": rid,
            "live_storage_mcm": min(10.0, capacity),
            "unit": "MCM",
            "observed_at": retrieved_at.isoformat(),
            "retrieved_at": retrieved_at.isoformat(),
            "source_name": WRD_SOURCE_NAME,
            "source_url": WRD_SOURCE_URL,
            "verification_status": "VERIFIED",
        }
        for rid, capacity in CATALOG_ROWS
    ]


def fake_downloader(path):
    path.write_bytes(b"%PDF-1.7 simulated test document")
    return path


def test_successfully_publishes_valid_six_reservoir_snapshot(
    monkeypatch, catalog, existing_snapshot
):
    snapshot, _ = existing_snapshot

    def fake_parser(pdf_path, catalog_path, *, retrieved_at):
        return valid_observations(retrieved_at)

    monkeypatch.setattr(updater, "parse_wrd_pdf", fake_parser)

    result = updater.update_snapshot(
        catalog_path=catalog,
        snapshot_path=snapshot,
        downloader=fake_downloader,
    )

    saved = json.loads(snapshot.read_text(encoding="utf-8"))

    assert result["updated"] is True
    assert result["reservoir_count"] == 6
    assert len(saved["observations"]) == 6
    assert result["diagnostics"]["accepted_count"] == 6
    assert result["diagnostics"]["rejected_count"] == 0


def test_download_failure_preserves_existing_snapshot(
    catalog, existing_snapshot
):
    snapshot, original_bytes = existing_snapshot

    def failed_downloader(path):
        raise RuntimeError("simulated network failure")

    with pytest.raises(RuntimeError, match="simulated network failure"):
        updater.update_snapshot(
            catalog_path=catalog,
            snapshot_path=snapshot,
            downloader=failed_downloader,
        )

    assert snapshot.read_bytes() == original_bytes


def test_non_pdf_download_preserves_existing_snapshot(
    monkeypatch, catalog, existing_snapshot
):
    snapshot, original_bytes = existing_snapshot

    def invalid_downloader(path):
        path.write_bytes(b"not a PDF")
        return path

    def parser_must_not_run(*args, **kwargs):
        pytest.fail("Parser must not run on a non-PDF download")

    monkeypatch.setattr(updater, "parse_wrd_pdf", parser_must_not_run)

    with pytest.raises(ValueError, match="valid PDF"):
        updater.update_snapshot(
            catalog_path=catalog,
            snapshot_path=snapshot,
            downloader=invalid_downloader,
        )

    assert snapshot.read_bytes() == original_bytes


def test_incomplete_observations_preserve_existing_snapshot(
    monkeypatch, catalog, existing_snapshot
):
    snapshot, original_bytes = existing_snapshot

    def incomplete_parser(pdf_path, catalog_path, *, retrieved_at):
        return valid_observations(retrieved_at)[:-1]

    monkeypatch.setattr(updater, "parse_wrd_pdf", incomplete_parser)

    with pytest.raises(ValueError, match="Expected 6 observations"):
        updater.update_snapshot(
            catalog_path=catalog,
            snapshot_path=snapshot,
            downloader=fake_downloader,
        )

    assert snapshot.read_bytes() == original_bytes
