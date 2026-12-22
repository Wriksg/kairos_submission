"""Securely download, validate, and publish current WRD reservoir storage."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

from backend.reservoir_storage_pipeline import (
    DEFAULT_CATALOG,
    DEFAULT_SNAPSHOT,
    WRD_SOURCE_URL,
    load_verified_current_live_storage,
)
from backend.reservoir_storage_sources import parse_wrd_pdf

IST = ZoneInfo("Asia/Kolkata")
EXPECTED_RESERVOIR_COUNT = 6


def download_wrd_pdf(destination: str | Path) -> Path:
    """Download the official PDF using normal HTTPS certificate validation."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    if os.name == "nt":
        # Windows PowerShell uses the Windows certificate trust store.
        # TLS 1.2 is enabled explicitly; certificate checks remain enabled.
        command = (
            "$ErrorActionPreference='Stop';"
            "$ProgressPreference='SilentlyContinue';"
            "[Net.ServicePointManager]::SecurityProtocol = "
            "[Net.SecurityProtocolType]::Tls12;"
            f"Invoke-WebRequest -Uri '{WRD_SOURCE_URL}' "
            f"-OutFile '{destination}' -UseBasicParsing"
        )
        encoded = __import__("base64").b64encode(
            command.encode("utf-16le")
        ).decode("ascii")
        subprocess.run(
            [
                "powershell.exe", "-NoProfile", "-NonInteractive",
                "-EncodedCommand", encoded,
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=180,
        )
    else:
        response = requests.get(
            WRD_SOURCE_URL,
            timeout=(20, 120),
            headers={"User-Agent": "KAIROS reservoir-storage updater"},
        )
        response.raise_for_status()
        destination.write_bytes(response.content)

    if not destination.is_file() or destination.stat().st_size < 5:
        raise ValueError("WRD download is empty or incomplete")

    with destination.open("rb") as stream:
        signature = stream.read(5)

    if signature != b"%PDF-":
        raise ValueError("WRD endpoint did not return a valid PDF")

    return destination


def update_snapshot(
    *,
    catalog_path: str | Path = DEFAULT_CATALOG,
    snapshot_path: str | Path = DEFAULT_SNAPSHOT,
    downloader=download_wrd_pdf,
) -> dict:
    """Publish a new snapshot only after all six observations validate."""
    catalog_path = Path(catalog_path)
    snapshot_path = Path(snapshot_path)
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)

    temp_snapshot = None

    try:
        with tempfile.TemporaryDirectory(prefix="kairos-wrd-") as workdir:
            pdf_path = Path(workdir) / "wrd-report.pdf"
            downloader(pdf_path)

            # Enforce PDF validation here as well, independently of the
            # downloader implementation (including injected/test downloaders).
            if not pdf_path.is_file() or pdf_path.stat().st_size < 5:
                raise ValueError("WRD download is empty or incomplete")
            with pdf_path.open("rb") as stream:
                signature = stream.read(5)
            if signature != b"%PDF-":
                raise ValueError("WRD endpoint did not return a valid PDF")

            retrieved_at = datetime.now(IST)
            observations = parse_wrd_pdf(
                pdf_path,
                catalog_path,
                retrieved_at=retrieved_at,
            )

            if len(observations) != EXPECTED_RESERVOIR_COUNT:
                raise ValueError(
                    f"Expected {EXPECTED_RESERVOIR_COUNT} observations; "
                    f"parsed {len(observations)}"
                )

            payload = {
                "schema_version": 1,
                "source_system": "Maharashtra WRD Pravah-AI daily storage report",
                "observations": observations,
            }

            # Stage the JSON beside the destination so os.replace is atomic.
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                suffix=".tmp",
                prefix=".reservoir-storage-",
                dir=snapshot_path.parent,
                delete=False,
            ) as stream:
                temp_snapshot = Path(stream.name)
                json.dump(payload, stream, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())

            accepted, diagnostics = load_verified_current_live_storage(
                catalog_path,
                temp_snapshot,
                now=retrieved_at,
            )

            if (
                len(accepted) != EXPECTED_RESERVOIR_COUNT
                or diagnostics["rejected_count"] != 0
                or diagnostics["missing_reservoir_ids"]
            ):
                raise ValueError(
                    "New WRD snapshot failed validation: "
                    f"{diagnostics}"
                )

            os.replace(temp_snapshot, snapshot_path)
            temp_snapshot = None

            return {
                "updated": True,
                "retrieved_at": retrieved_at.isoformat(),
                "reservoir_count": len(accepted),
                "live_storage_mcm": accepted,
                "diagnostics": diagnostics,
                "snapshot_path": str(snapshot_path),
            }

    finally:
        if temp_snapshot is not None:
            temp_snapshot.unlink(missing_ok=True)
