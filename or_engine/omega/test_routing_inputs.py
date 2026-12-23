import csv

import numpy as np
import pytest

from or_engine.omega.routing_inputs import load_osrm_routing_matrix


REAL_MATRIX = "data/processed/reservoir_road_matrix.csv"
RESERVOIR_IDS = (
    "RES_JAY",
    "RES_TER",
    "RES_MAJ",
    "RES_MAN",
    "RES_VIS",
    "RES_YEL",
)


def write_matrix(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["reservoir_id", "taluka_id", "distance_km", "duration_min"]
        )
        writer.writerows(rows)


def test_loads_complete_real_456_pair_matrix():
    with open("data/processed/taluka_static_metadata.csv", newline="", encoding="utf-8") as handle:
        taluka_ids = [
            row["taluka_id"]
            for row in csv.DictReader(handle)
        ]

    result = load_osrm_routing_matrix(
        REAL_MATRIX,
        RESERVOIR_IDS,
        taluka_ids,
    )

    assert result.distance_km.shape == (6, 76)
    assert result.drive_time_min.shape == (6, 76)
    assert np.isfinite(result.distance_km).all()
    assert np.isfinite(result.drive_time_min).all()
    assert (result.distance_km > 0).all()
    assert (result.drive_time_min >= 0).all()
    assert not result.distance_km.flags.writeable
    assert not result.drive_time_min.flags.writeable


def test_maps_all_legacy_reservoir_aliases(tmp_path):
    aliases = [
        ("jayakwadi", "RES_JAY"),
        ("lower_terna", "RES_TER"),
        ("majalgaon", "RES_MAJ"),
        ("manjara", "RES_MAN"),
        ("vishnupuri", "RES_VIS"),
        ("yeldari", "RES_YEL"),
    ]
    path = tmp_path / "aliases.csv"
    write_matrix(
        path,
        [(alias, "T1", 10.0, 5.0) for alias, _ in aliases],
    )

    result = load_osrm_routing_matrix(
        path,
        [canonical for _, canonical in aliases],
        ["T1"],
    )

    assert result.distance_km.shape == (6, 1)
    np.testing.assert_array_equal(result.distance_km[:, 0], np.full(6, 10.0))


def test_preserves_one_way_distance_and_duration(tmp_path):
    path = tmp_path / "one_way.csv"
    write_matrix(path, [("jayakwadi", "T1", 191.29, 141.3)])

    result = load_osrm_routing_matrix(path, ["RES_JAY"], ["T1"])

    assert result.distance_km[0, 0] == pytest.approx(191.29)
    assert result.drive_time_min[0, 0] == pytest.approx(141.3)


def test_rejects_incomplete_matrix(tmp_path):
    path = tmp_path / "incomplete.csv"
    write_matrix(path, [("jayakwadi", "T1", 10.0, 5.0)])

    with pytest.raises(ValueError, match="Incomplete routing matrix"):
        load_osrm_routing_matrix(
            path,
            ["RES_JAY", "RES_YEL"],
            ["T1"],
        )


def test_rejects_duplicate_pairs(tmp_path):
    path = tmp_path / "duplicate.csv"
    write_matrix(
        path,
        [
            ("jayakwadi", "T1", 10.0, 5.0),
            ("RES_JAY", "T1", 11.0, 6.0),
        ],
    )

    with pytest.raises(ValueError, match="Duplicate routing pair"):
        load_osrm_routing_matrix(path, ["RES_JAY"], ["T1"])


@pytest.mark.parametrize(
    "distance, duration",
    [
        ("not-a-number", "5"),
        ("0", "5"),
        ("-1", "5"),
        ("10", "nan"),
        ("10", "-1"),
    ],
)
def test_rejects_invalid_route_values(tmp_path, distance, duration):
    path = tmp_path / "invalid.csv"
    write_matrix(path, [("jayakwadi", "T1", distance, duration)])

    with pytest.raises(ValueError):
        load_osrm_routing_matrix(path, ["RES_JAY"], ["T1"])


def test_rejects_unknown_taluka_id(tmp_path):
    path = tmp_path / "unknown.csv"
    write_matrix(path, [("jayakwadi", "UNKNOWN", 10.0, 5.0)])

    with pytest.raises(ValueError, match="Unknown taluka ID"):
        load_osrm_routing_matrix(path, ["RES_JAY"], ["T1"])


def test_rejects_unknown_reservoir_id(tmp_path):
    path = tmp_path / "unknown.csv"
    write_matrix(path, [("unknown_reservoir", "T1", 10.0, 5.0)])

    with pytest.raises(ValueError, match="Unknown reservoir ID"):
        load_osrm_routing_matrix(path, ["RES_JAY"], ["T1"])
