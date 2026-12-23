"""Parser for Maharashtra WRD Pravah-AI daily reservoir storage PDFs."""
from __future__ import annotations

import math
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pymupdf

from backend.reservoir_storage_pipeline import (
    CAPACITY_TOLERANCE_MCM,
    WRD_SOURCE_NAME,
    WRD_SOURCE_URL,
)

IST = ZoneInfo("Asia/Kolkata")

# Exact report labels mapped to the project's stable catalog IDs.
TARGETS = {
    "RES_JAY": ("paithan jayakwadi",),
    "RES_YEL": ("yeldari",),
    "RES_MAJ": ("majalgaon",),
    "RES_MAN": ("manjara",),
    "RES_TER": ("lower terna",),
    "RES_VIS": ("vishnupuri",),
}

DATE_RE = re.compile(r"^\d{2}/\d{2}/\d{4}$")
TIME_RE = re.compile(r"^\d{2}:\d{2}$")
NUMBER_RE = re.compile(r"^\d+(?:\.\d+)?$")


def _normalise(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def _catalog_design(catalog_path: str | Path) -> dict[str, float]:
    import json

    data = json.loads(Path(catalog_path).read_text(encoding="utf-8"))
    result = {}
    for row in data["reservoirs"]:
        rid = row["reservoir_id"]
        if rid in TARGETS:
            result[rid] = float(row["designed_live_storage_mcm"])

    if set(result) != set(TARGETS):
        raise ValueError("Catalog does not contain exactly the six target reservoir IDs")
    return result


def _row_for_target(words, aliases):
    """Find exactly one visual row matching one exact target label."""
    ordered = sorted(words, key=lambda w: (w[1], w[0]))
    rows = []

    for word in ordered:
        y = word[1]
        if not rows or abs(y - rows[-1]["baseline"]) > 2.5:
            rows.append({"baseline": y, "words": [word]})
        else:
            rows[-1]["words"].append(word)
            rows[-1]["baseline"] = (
                rows[-1]["baseline"] * (len(rows[-1]["words"]) - 1) + y
            ) / len(rows[-1]["words"])

    matches = []
    for item in rows:
        row = item["words"]
        name_words = [w for w in row if 45 <= w[0] < 165]
        label = _normalise(
            " ".join(w[4] for w in sorted(name_words, key=lambda w: w[0]))
        )
        if label in aliases:
            matches.append((item["baseline"], row, label))

    if len(matches) > 1:
        raise ValueError(
            f"Duplicate report rows for {aliases}: {len(matches)}"
        )
    return matches[0] if matches else None


def _one_value(row, predicate, field):
    values = [w[4] for w in row if predicate(w)]
    if len(values) != 1:
        raise ValueError(f"Expected one {field} cell; found {values}")
    return values[0]


def parse_wrd_pdf(
    pdf_path: str | Path,
    catalog_path: str | Path = "data/processed/reservoirs_marathwada.json",
    *,
    retrieved_at: datetime | None = None,
) -> list[dict]:
    """Parse and reconcile all six target rows; return verified observations.

    No snapshot is written here. Callers should persist only after this
    function succeeds for the complete six-reservoir set.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.is_file():
        raise FileNotFoundError(pdf_path)

    design_by_id = _catalog_design(catalog_path)
    retrieved_at = retrieved_at or datetime.now(IST)
    if retrieved_at.tzinfo is None or retrieved_at.utcoffset() is None:
        raise ValueError("retrieved_at must be timezone-aware")

    with pymupdf.open(pdf_path) as doc:
        if len(doc) < 5:
            raise ValueError("WRD report is shorter than expected")

        observations = []
        seen = set()

        # These are the known Chhatrapati Sambhajinagar and Nanded/Dharashiv
        # report pages. Search the full document but require exact row labels.
        for page_no in range(len(doc)):
            words = doc[page_no].get_text("words")
            if not words:
                continue

            for rid, aliases in TARGETS.items():
                match = _row_for_target(words, aliases)
                if match is None:
                    continue
                y, row, label = match

                if rid in seen:
                    raise ValueError(f"Duplicate target reservoir row: {rid}")

                date_text = _one_value(
                    row, lambda w: 165 <= w[0] < 225 and DATE_RE.match(w[4]),
                    "observation date",
                )
                time_text = _one_value(
                    row, lambda w: 230 <= w[0] < 285 and TIME_RE.match(w[4]),
                    "observation time",
                )
                design_text = _one_value(
                    row, lambda w: 325 <= w[0] < 380 and NUMBER_RE.match(w[4]),
                    "designed live storage",
                )
                live_text = _one_value(
                    row, lambda w: 425 <= w[0] < 480 and NUMBER_RE.match(w[4]),
                    "today's live storage",
                )

                meridiem_tokens = [
                    w[4].upper()
                    for w in row
                    if 260 <= w[0] < 290 and w[4].upper() in {"AM", "PM"}
                ]
                if len(meridiem_tokens) != 1:
                    raise ValueError(
                        f"Expected exactly one AM/PM marker for {rid}; "
                        f"found {meridiem_tokens}"
                    )

                observed_at = datetime.strptime(
                    f"{date_text} {time_text} {meridiem_tokens[0]}",
                    "%d/%m/%Y %I:%M %p",
                ).replace(tzinfo=IST)

                design_reported = float(design_text)
                live_storage = float(live_text)

                if not math.isfinite(live_storage) or live_storage < 0:
                    raise ValueError(f"Invalid live storage for {rid}")
                if abs(design_reported - design_by_id[rid]) > CAPACITY_TOLERANCE_MCM:
                    raise ValueError(
                        f"Design capacity mismatch for {rid}: "
                        f"PDF={design_reported}, catalog={design_by_id[rid]}"
                    )
                if live_storage > design_by_id[rid] + CAPACITY_TOLERANCE_MCM:
                    raise ValueError(f"Live storage exceeds design capacity for {rid}")

                observations.append({
                    "reservoir_id": rid,
                    "live_storage_mcm": live_storage,
                    "unit": "MCM",
                    "observed_at": observed_at.isoformat(),
                    "retrieved_at": retrieved_at.isoformat(),
                    "source_name": WRD_SOURCE_NAME,
                    "source_url": WRD_SOURCE_URL,
                    "verification_status": "VERIFIED",
                    "source_page": page_no + 1,
                    "reported_design_live_storage_mcm": design_reported,
                })
                seen.add(rid)

        missing = sorted(set(TARGETS) - seen)
        if missing:
            raise ValueError(f"WRD PDF is missing target reservoirs: {missing}")

        if len(observations) != len(TARGETS):
            raise ValueError("Unexpected number of parsed reservoir observations")

        return sorted(observations, key=lambda item: item["reservoir_id"])
