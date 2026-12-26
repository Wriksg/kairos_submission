import asyncio
import csv
from pathlib import Path

from backend.main import health
from backend.talukas import TALUKAS, TALUKA_IDS


def test_talukas_match_canonical_metadata_ids():
    meta_path = Path("data/processed/taluka_static_metadata.csv")
    with meta_path.open("r", encoding="utf-8", newline="") as handle:
        csv_ids = {row["taluka_id"].strip() for row in csv.DictReader(handle)}

    assert len(TALUKAS) == 76
    assert TALUKA_IDS == csv_ids
    assert all("taluka_slug" in t and "-" in t["taluka_slug"] for t in TALUKAS)
    assert asyncio.run(health()).loaded_talukas == 76
