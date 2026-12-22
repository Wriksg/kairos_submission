# KAIROS MILP Latency Benchmark — 2026-12-22

## Purpose
Measure solver latency for PRUNED and UNPRUNED configurations using the current-storage integration.

## Method
- 50 measured runs per configuration, plus a warm-up run.
- Same storage, demand, roads, fleet, budget, and synthetic probabilities.
- Only `drought_risk_gate` changes: PRUNED = 0.35; UNPRUNED = 0.0.
- Synthetic probability seed: 42.
- Legacy design-cap fallback disabled.
- Acceptance target: p95 latency below 400 ms.
- Hard-constraint and nonzero-trip checks applied.

## Input validation
- Reservoirs: 6; talukas: 76.
- Road matrix: 6 × 76.
- Verified storage: 6 accepted, 0 rejected, 0 missing.
- Maximum permitted snapshot age: 36 hours.
- Resolved daily storage availability: 173,960,500 kL.
- Derived stand-in demand: 311,843.40 kL.
- Eligible talukas: 2 PRUNED; 76 UNPRUNED.

## Latest 50-run results

| Metric | PRUNED | UNPRUNED |
|---|---:|---:|
| Drought risk gate | 0.35 | 0.0 |
| Eligible talukas | 2 | 76 |
| Measured runs | 50 | 50 |
| Minimum latency (ms) | 8.91 | 41.40 |
| Median latency (ms) | 10.01 | 50.60 |
| Mean latency (ms) | 10.65 | 51.94 |
| p95 latency (ms) | 13.63 | 65.40 |
| Maximum latency (ms) | 13.85 | 82.69 |
| Runs over 400 ms | 0 | 0 |
| Total trips | 120 | 120 |
| Total fodder (₹ lakhs) | 7.89 | 300.00 |
| Hard constraints | PASS | PASS |
| Latency target | PASS | PASS |

## Interpretation
Both configurations passed the latency target and hard-constraint checks. In this run, PRUNED had a lower p95 latency than UNPRUNED (13.63 ms versus 65.40 ms). This is an observed result for this run, not proof of a general speed improvement.

Both configurations used the full 120-trip fleet.

## Limitations and provenance
These are engineering performance measurements, not live operational or forecast-validation results. Synthetic stand-ins remain in use for drought probabilities (`P_sev`, `P_mod`), fodder caps, cropland, population, and the stressed fraction (0.30). Population and cropland fields are provisional proxies, not verified rural-population or rainfed-cropland measurements.

The 173,960,500 kL figure is resolved availability under the configured storage cap and reserve rules; it is not a measurement of water actually extracted.

The current-storage snapshot must be refreshed and pass the 36-hour freshness and validation checks before reproducing the benchmark. Missing, stale, or unverified storage must fail closed.

## Acceptance
**Pillar 1 50-run latency target: PASS** — both configurations had p95 latency below 400 ms and passed the benchmark hard-constraint checks.

## Reproduction
From the repository root, refresh and validate the current-storage snapshot, then run:

`python scripts/benchmark_solve_latency_current.py`

Review the benchmark script and input provenance before treating these results as reproducible evidence.
