"""
STAND-IN scenario generator for Pillar 1 (DRO-CVaR two-stage MILP).

Wrik's Wasserstein DRO risk vector and 500-member Rust ensemble quantiles
do not exist yet in this repo as of this writing. Every value this module
produces is clearly suffixed _STANDIN and must be swapped for Wrik's real
exports the moment they land -- no downstream code should treat this as
real forecast data.

Produces S=20 stratified equiprobable scenarios (p_omega = 1/S), spread
from mild (P5) to severe (P95) demand stress, as a stand-in for a
properly compressed 500-member ensemble.
"""
from __future__ import annotations
import numpy as np

N_SCENARIOS_STANDIN = 20


def generate_dro_scenarios_standin(
    baseline_demand_kl: np.ndarray,
    n_scenarios: int = N_SCENARIOS_STANDIN,
    seed: int = 7,
) -> dict:
    """
    baseline_demand_kl: (T,) array, e.g. from prob.resolved_demand_kl()

    Returns dict with:
      - demand_kl_standin: (S, T) array, D^DRO_{j,omega} stand-in
      - p_omega: (S,) array, uniform 1/S
      - severity_quantile_standin: (S,) array, the stratified quantile
        each scenario was drawn at (0.025, 0.075, ..., 0.975), for
        traceability -- NOT a real quantile from Wrik's ensemble.
    """
    rng = np.random.default_rng(seed)
    T = baseline_demand_kl.shape[0]

    quantiles = (np.arange(n_scenarios) + 0.5) / n_scenarios

    from scipy.stats import norm
    z = norm.ppf(quantiles)
    stress_multiplier_standin = np.clip(1.0 + 0.25 * z, 0.5, 2.5)

    demand_kl_standin = np.outer(stress_multiplier_standin, baseline_demand_kl)

    noise = rng.normal(loc=1.0, scale=0.05, size=(n_scenarios, T))
    demand_kl_standin = np.clip(demand_kl_standin * noise, 0.0, None)

    p_omega = np.full(n_scenarios, 1.0 / n_scenarios)

    return {
        "demand_kl_standin": demand_kl_standin,
        "p_omega": p_omega,
        "severity_quantile_standin": quantiles,
        "provenance": "SYNTHETIC_STANDIN -- not Wrik's real DRO/Rust ensemble",
    }


if __name__ == "__main__":
    baseline = np.array([100.0, 250.0, 60.0])
    out = generate_dro_scenarios_standin(baseline)
    print("demand_kl_standin shape:", out["demand_kl_standin"].shape)
    print("p_omega sums to:", out["p_omega"].sum())
    print("min/max multiplier implied:",
          (out["demand_kl_standin"][:, 0] / baseline[0]).min(),
          (out["demand_kl_standin"][:, 0] / baseline[0]).max())
    print("provenance:", out["provenance"])
