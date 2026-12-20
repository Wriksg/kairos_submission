// PILLAR 4: Information Geometry (Fisher-Rao velocity) & closed-form 1-Wasserstein DRO
use rayon::prelude::*;

/// Discrete Fisher-Rao geodesic velocity on the 2D Gaussian statistical manifold:
/// v_FR = sqrt((mu_t - mu_prev)^2 / sigma_bar^2 + 2 * (sigma_t - sigma_prev)^2 / sigma_bar^2)
#[inline]
pub fn fisher_rao_velocity(
    mu_t: f64,
    sigma_t: f64,
    mu_prev: f64,
    sigma_prev: f64,
    sigma_bar: f64,
) -> f64 {
    let sb = sigma_bar.abs().max(1e-9);
    let sb2 = sb * sb;
    let dmu = mu_t - mu_prev;
    let dsig = sigma_t - sigma_prev;
    ((dmu * dmu) / sb2 + 2.0 * (dsig * dsig) / sb2).sqrt()
}

/// Rayon-parallelized Fisher-Rao velocity across all Talukas.
pub fn fisher_rao_velocity_batch(
    mu_t: &[f64],
    sigma_t: &[f64],
    mu_prev: &[f64],
    sigma_prev: &[f64],
    sigma_bar: &[f64],
) -> Vec<f64> {
    let n = mu_t
        .len()
        .min(sigma_t.len())
        .min(mu_prev.len())
        .min(sigma_prev.len())
        .min(sigma_bar.len());
    (0..n)
        .into_par_iter()
        .map(|i| fisher_rao_velocity(mu_t[i], sigma_t[i], mu_prev[i], sigma_prev[i], sigma_bar[i]))
        .collect()
}

/// Closed-form 1-Wasserstein DRO upper risk bound (Mohajerin Esfahani & Kuhn duality):
/// eps_j = kappa1 * aci_width + kappa2 * exp(-collapse_barrier_v / v0)
/// R_dro = clip(p_nominal + lipschitz_l * eps_j, 0.0, 1.0)
#[inline]
pub fn wasserstein_dro_risk(
    p_nominal: f64,
    aci_width: f64,
    collapse_barrier_v: f64,
    kappa1: f64,
    kappa2: f64,
    v0: f64,
    lipschitz_l: f64,
) -> f64 {
    let v_scale = v0.abs().max(1e-9);
    let eps = kappa1 * aci_width.max(0.0) + kappa2 * (-collapse_barrier_v / v_scale).exp();
    (p_nominal + lipschitz_l * eps).clamp(0.0, 1.0)
}

/// Rayon-parallelized Wasserstein DRO risk bridge across all Talukas.
pub fn wasserstein_dro_risk_batch(
    p_nominal: &[f64],
    aci_width: &[f64],
    collapse_barrier_v: &[f64],
    kappa1: f64,
    kappa2: f64,
    v0: f64,
    lipschitz_l: f64,
) -> Vec<f64> {
    let n = p_nominal.len().min(aci_width.len()).min(collapse_barrier_v.len());
    (0..n)
        .into_par_iter()
        .map(|i| {
            wasserstein_dro_risk(
                p_nominal[i],
                aci_width[i],
                collapse_barrier_v[i],
                kappa1,
                kappa2,
                v0,
                lipschitz_l,
            )
        })
        .collect()
}
