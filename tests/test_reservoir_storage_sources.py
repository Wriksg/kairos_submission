from datetime import datetime
from zoneinfo import ZoneInfo

import pymupdf
import pytest

from backend.reservoir_storage_sources import parse_wrd_pdf


IST = ZoneInfo("Asia/Kolkata")

ROWS = [
    ("RES_JAY", "Paithan (Jayakwadi)", "22/12/2026", "08:27", "AM", 2170.93, 1138.54, 3),
    ("RES_YEL", "Yeldari", "22/12/2026", "07:12", "AM", 809.77, 319.22, 3),
    ("RES_MAJ", "Majalgaon", "22/12/2026", "08:00", "AM", 311.34, 32.70, 3),
    ("RES_MAN", "Manjara", "22/12/2026", "06:00", "AM", 176.96, 0.76, 3),
    ("RES_TER", "Lower Terna", "21/12/2026", "07:50", "AM", 91.22, 10.74, 4),
    ("RES_VIS", "Vishnupuri", "22/12/2026", "07:18", "AM", 80.79, 34.63, 4),
]


@pytest.fixture
def catalog(tmp_path):
    path = tmp_path / "catalog.json"
    path.write_text(
        __import__("json").dumps({
            "reservoirs": [
                {
                    "reservoir_id": rid,
                    "name": name,
                    "designed_live_storage_mcm": design,
                }
                for rid, name, date, time, meridiem, design, live, page in ROWS
            ]
        }),
        encoding="utf-8",
    )
    return path


def make_pdf(path, rows=ROWS):
    doc = pymupdf.open()
    for _ in range(5):
        doc.new_page(width=700, height=850)

    page_row_counts = {}

    for rid, name, date, time, meridiem, design, live, page_no in rows:
        row_index = page_row_counts.get(page_no, 0)
        page_row_counts[page_no] = row_index + 1
        y = 160 + 24 * row_index

        cells = [
            (57, name),
            (173, date),
            (240, time),
            (268, meridiem),
            (341, f"{design:.2f}"),
            (445, f"{live:.2f}"),
        ]

        for x, text in cells:
            doc[page_no].insert_text((x, y), text, fontsize=9)

    doc.save(path)
    doc.close()


@pytest.fixture
def pdf(tmp_path):
    path = tmp_path / "wrd-report.pdf"
    make_pdf(path)
    return path


def test_parses_all_six_rows_and_uses_live_column(pdf, catalog):
    rows = parse_wrd_pdf(
        pdf,
        catalog,
        retrieved_at=datetime(2026, 12, 22, 12, 0, tzinfo=IST),
    )
    by_id = {row["reservoir_id"]: row for row in rows}

    assert len(rows) == 6
    assert by_id["RES_JAY"]["live_storage_mcm"] == 1138.54
    assert by_id["RES_JAY"]["reported_design_live_storage_mcm"] == 2170.93
    assert by_id["RES_MAN"]["live_storage_mcm"] == 0.76
    assert by_id["RES_TER"]["observed_at"] == "2026-12-21T07:50:00+05:30"
    assert by_id["RES_VIS"]["live_storage_mcm"] == 34.63


def test_rejects_missing_target_row(pdf, catalog, tmp_path):
    rows = [row for row in ROWS if row[0] != "RES_YEL"]
    bad_pdf = tmp_path / "missing.pdf"
    make_pdf(bad_pdf, rows)

    with pytest.raises(ValueError, match="missing target reservoirs"):
        parse_wrd_pdf(bad_pdf, catalog)


def test_rejects_duplicate_target_row(pdf, catalog, tmp_path):
    rows = ROWS + [ROWS[0]]
    bad_pdf = tmp_path / "duplicate.pdf"
    make_pdf(bad_pdf, rows)

    with pytest.raises(ValueError, match="Duplicate report rows"):
        parse_wrd_pdf(bad_pdf, catalog)


def test_rejects_design_capacity_mismatch(catalog, tmp_path):
    altered = [
        (*row[:5], row[5] + 5, *row[6:])
        if row[0] == "RES_JAY" else row
        for row in ROWS
    ]
    bad_pdf = tmp_path / "capacity-mismatch.pdf"
    make_pdf(bad_pdf, altered)

    with pytest.raises(ValueError, match="Design capacity mismatch"):
        parse_wrd_pdf(bad_pdf, catalog)


def test_rejects_naive_retrieval_timestamp(pdf, catalog):
    with pytest.raises(ValueError, match="timezone-aware"):
        parse_wrd_pdf(pdf, catalog, retrieved_at=datetime(2026, 12, 22, 12, 0))


def test_rejects_missing_meridiem_marker(catalog, tmp_path):
    rows = [
        (*row[:4], "", *row[5:]) if row[0] == "RES_JAY" else row
        for row in ROWS
    ]
    bad_pdf = tmp_path / "missing-meridiem.pdf"
    make_pdf(bad_pdf, rows)

    with pytest.raises(ValueError, match="exactly one AM/PM marker"):
        parse_wrd_pdf(bad_pdf, catalog)


def test_rejects_ambiguous_meridiem_marker(pdf, catalog, tmp_path):
    doc = pymupdf.open(pdf)
    doc[3].insert_text((276, 160), "PM", fontsize=9)
    bad_pdf = tmp_path / "ambiguous-meridiem.pdf"
    doc.save(bad_pdf)
    doc.close()

    with pytest.raises(ValueError, match="exactly one AM/PM marker"):
        parse_wrd_pdf(bad_pdf, catalog)
