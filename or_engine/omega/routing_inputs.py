"""Validated OSRM routing matrix loader for the isolated Omega engine."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


RESERVOIR_ALIASES = {
    "jayakwadi": "RES_JAY",
    "lower_terna": "RES_TER",
    "majalgaon": "RES_MAJ",
    "manjara": "RES_MAN",
    "vishnupuri": "RES_VIS",
    "yeldari": "RES_YEL",
    "res_jay": "RES_JAY",
    "res_ter": "RES_TER",
    "res_maj": "RES_MAJ",
    "res_man": "RES_MAN",
    "res_vis": "RES_VIS",
    "res_yel": "RES_YEL",
}


@dataclass(frozen=True)
class RoutingMatrix:
    reservoir_ids: tuple[str, ...]
    taluka_ids: tuple[str, ...]
    distance_km: np.ndarray
    drive_time_min: np.ndarray
    source: str
    provenance: str


def load_osrm_routing_matrix(
    path: str | Path,
    reservoir_ids: list[str] | tuple[str, ...],
    taluka_ids: list[str] | tuple[str, ...],
) -> RoutingMatrix:
    """Load and validate a complete reservoir-by-taluka OSRM matrix.

    The CSV must contain reservoir_id, taluka_id, distance_km and
    duration_min. Distances are one-way kilometres; durations are
    one-way driving minutes. No missing pair is imputed.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Routing matrix not found: {path}")

    reservoirs = tuple(str(value) for value in reservoir_ids)
    talukas = tuple(str(value) for value in taluka_ids)

    if not reservoirs or not talukas:
        raise ValueError("Reservoir and taluka ID lists must be non-empty")
    if len(set(reservoirs)) != len(reservoirs):
        raise ValueError("Duplicate reservoir IDs supplied")
    if len(set(talukas)) != len(talukas):
        raise ValueError("Duplicate taluka IDs supplied")

    distance = np.full((len(reservoirs), len(talukas)), np.nan)
    duration = np.full_like(distance, np.nan)
    reservoir_index = {value: i for i, value in enumerate(reservoirs)}
    taluka_index = {value: i for i, value in enumerate(talukas)}

    seen: set[tuple[str, str]] = set()
    expected_columns = {
        "reservoir_id", "taluka_id", "distance_km", "duration_min"
    }

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("Routing matrix has no header")
        missing_columns = expected_columns - set(reader.fieldnames)
        if missing_columns:
            raise ValueError(
                f"Routing matrix missing columns: {sorted(missing_columns)}"
            )

        for line_number, row in enumerate(reader, start=2):
            raw_reservoir = (row.get("reservoir_id") or "").strip().lower()
            rid = RESERVOIR_ALIASES.get(raw_reservoir, raw_reservoir)
            tid = (row.get("taluka_id") or "").strip()

            if rid not in reservoir_index:
                raise ValueError(
                    f"Unknown reservoir ID {rid!r} on line {line_number}"
                )
            if tid not in taluka_index:
                raise ValueError(
                    f"Unknown taluka ID {tid!r} on line {line_number}"
                )

            pair = (rid, tid)
            if pair in seen:
                raise ValueError(f"Duplicate routing pair {pair} on line {line_number}")
            seen.add(pair)

            try:
                km = float(row["distance_km"])
                minutes = float(row["duration_min"])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid routing value on line {line_number}"
                ) from exc

            if not np.isfinite(km) or km <= 0:
                raise ValueError(f"Invalid distance on line {line_number}")
            if not np.isfinite(minutes) or minutes < 0:
                raise ValueError(f"Invalid duration on line {line_number}")

            i = reservoir_index[rid]
            j = taluka_index[tid]
            distance[i, j] = km
            duration[i, j] = minutes

    expected_pairs = len(reservoirs) * len(talukas)
    if len(seen) != expected_pairs:
        missing = [
            (rid, tid)
            for rid in reservoirs
            for tid in talukas
            if (rid, tid) not in seen
        ]
        raise ValueError(
            f"Incomplete routing matrix: {len(seen)}/{expected_pairs} pairs; "
            f"{len(missing)} missing. First missing pairs: {missing[:10]}"
        )

    distance.setflags(write=False)
    duration.setflags(write=False)

    return RoutingMatrix(
        reservoir_ids=reservoirs,
        taluka_ids=talukas,
        distance_km=distance,
        drive_time_min=duration,
        source=str(path),
        provenance=(
            "OSRM-derived routing matrix; one-way road distance and driving "
            "duration. Routing completeness validated at load time."
        ),
    )
