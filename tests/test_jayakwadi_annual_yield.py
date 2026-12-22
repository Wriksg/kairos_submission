from pathlib import Path

import pandas as pd


CSV_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "processed"
    / "jayakwadi_annual_observed_net_yield.csv"
)


def test_jayakwadi_annual_yield_dataset_integrity():
    assert CSV_PATH.exists(), f"Dataset not found: {CSV_PATH}"

    df = pd.read_csv(CSV_PATH)

    required_columns = {
        "reservoir_id",
        "reservoir_name",
        "year",
        "annual_net_yield_mcm",
        "provenance",
        "source_document",
        "source_url",
        "data_quality_note",
    }

    assert required_columns.issubset(df.columns)
    assert len(df) == 48
    assert df["year"].nunique() == 48
    assert sorted(df["year"].tolist()) == list(range(1975, 2023))

    assert df["reservoir_id"].eq("RES_JAY").all()
    assert df["annual_net_yield_mcm"].notna().all()
    assert df["annual_net_yield_mcm"].ge(0).all()

    assert df["provenance"].eq("OFFICIAL_REPORT_TRANSCRIBED").all()
    assert df["source_url"].str.contains(
        "mwrra.maharashtra.gov.in", case=False, na=False
    ).all()

    assumed_years = df.loc[
        df["data_quality_note"].str.contains("assumed", case=False, na=False),
        "year",
    ].tolist()

    assert sorted(assumed_years) == [2018, 2019, 2020, 2021, 2022]
