from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def test_omega_historical_slices_and_figures() -> None:
    root = Path(__file__).resolve().parents[1]
    artifacts = root / "or_engine/omega/artifacts"
    bench_path = artifacts / "omega_dispatch_benchmark.json"
    assert bench_path.exists(), "Missing omega_dispatch_benchmark.json"

    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    assert bench.get("provenance", {}).get("historical_slices_loaded") is True

    policies = bench.get("policies", {})
    for key in ("historical_2015_2016", "historical_2018"):
        assert key in policies, f"Missing {key}"
        assert policies[key].get("status") == "computed_historical"

    exporter = root / "or_engine/omega/05_export_paper_figures.py"
    assert exporter.exists(), "Missing 05_export_paper_figures.py"
    subprocess.run([sys.executable, str(exporter)], check=True, cwd=str(root))

    assert (artifacts / "pareto_frontier.png").stat().st_size > 0
    assert (artifacts / "reservoir_shadow_prices.png").stat().st_size > 0
