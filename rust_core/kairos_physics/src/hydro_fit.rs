use statrs::distribution::{Gamma, Normal, ContinuousCDF};
use statrs::function::gamma::gamma;
use rayon::prelude::*;

pub fn fit_gamma_spi(values: Vec<f64>) -> (f64, f64, f64) {
    let n = values.len() as f64;
    let zeros = values.iter().filter(|&&x| x <= 0.0).count() as f64;
    let q = zeros / n;
    if q >= 1.0 { return (1.0, 0.0, 0.0); }
    let positives: Vec<f64> = values.into_iter().filter(|&x| x > 0.0).collect();
    let n_pos = positives.len() as f64;
    let mean_x = positives.iter().sum::<f64>() / n_pos;
    let mean_ln_x = positives.iter().map(|x| x.ln()).sum::<f64>() / n_pos;
    let a = mean_x.ln() - mean_ln_x;
    let alpha = (1.0 / (4.0 * a)) * (1.0 + (1.0 + (4.0 * a / 3.0)).sqrt());
    let beta = mean_x / alpha;
    (q, alpha, beta)
}

pub fn fit_loglogistic_spei(mut values: Vec<f64>) -> (f64, f64, f64) {
    let n = values.len() as f64;
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut w = [0.0; 3];
    for s in 0..3 {
        let sum: f64 = values.iter().enumerate().map(|(i, &x)| {
            let weight = (1.0 - ((i as f64 + 1.0 - 0.35) / n)).powi(s as i32);
            weight * x
        }).sum();
        w[s] = sum / n;
    }
    let beta = (2.0 * w[1] - w[0]) / (6.0 * w[1] - w[0] - 6.0 * w[2]);
    let gamma_val_term = gamma(1.0 + 1.0/beta) * gamma(1.0 - 1.0/beta);
    let alpha = ((w[0] - 2.0 * w[1]) * beta) / gamma_val_term;
    let gamma_loc = w[0] - alpha * gamma_val_term;
    (alpha, beta, gamma_loc)
}

pub fn compute_spi(x: f64, q: f64, alpha: f64, beta: f64) -> f64 {
    if x <= 0.0 {
        let clipped_h = q.clamp(1e-4, 1.0 - 1e-4);
        return Normal::new(0.0, 1.0).unwrap().inverse_cdf(clipped_h);
    }
    let g = Gamma::new(alpha, 1.0/beta).map(|dist| dist.cdf(x)).unwrap_or(0.0);
    let h = q + (1.0 - q) * g;
    let clipped_h = h.clamp(1e-4, 1.0 - 1e-4);
    Normal::new(0.0, 1.0).unwrap().inverse_cdf(clipped_h)
}

pub fn compute_spei(x: f64, alpha: f64, beta: f64, gamma_loc: f64) -> f64 {
    if x <= gamma_loc {
        return Normal::new(0.0, 1.0).unwrap().inverse_cdf(1e-4);
    }
    let diff = x - gamma_loc;
    let f = (1.0 + (alpha / diff).powf(beta)).recip();
    let clipped_f = if f.is_nan() { 1e-4 } else { f.clamp(1e-4, 1.0 - 1e-4) };
    Normal::new(0.0, 1.0).unwrap().inverse_cdf(clipped_f)
}

// --- PART 5: THERMODYNAMICS ---

/// Calculates Vapor Pressure Deficit (VPD) in kPa
pub fn calculate_vpd(t_mean: f64, td_mean: f64) -> f64 {
    let es = 0.6108 * ((17.27 * t_mean) / (t_mean + 237.3)).exp();
    let ea = 0.6108 * ((17.27 * td_mean) / (td_mean + 237.3)).exp();
    (es - ea).max(0.0)
}

/// Calculates Root-Zone Soil Moisture (SMA) weighted average
pub fn calculate_sm_rz(sm_0_7: f64, sm_7_28: f64) -> f64 {
    (0.25 * sm_0_7) + (0.75 * sm_7_28)
}

/// Calculates Vegetation Condition Index (VCI)
pub fn calculate_vci(ndvi: f64, ndvi_min: f64, ndvi_max: f64) -> f64 {
    if ndvi_max <= ndvi_min { return 0.0; }
    let vci = 100.0 * (ndvi - ndvi_min) / (ndvi_max - ndvi_min);
    vci.clamp(0.0, 100.0)
}

pub fn fit_all_gamma_spi(data: Vec<Vec<f64>>) -> Vec<(f64, f64, f64)> {
    data.into_par_iter().map(fit_gamma_spi).collect()
}

pub fn fit_all_loglogistic_spei(data: Vec<Vec<f64>>) -> Vec<(f64, f64, f64)> {
    data.into_par_iter().map(fit_loglogistic_spei).collect()
}


#[cfg(test)]
mod tests {
    use super::*;

    const TOL: f64 = 1e-5;

    #[test]
    fn test_gamma_spi_matches_scipy() {
        let rain = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.2, 6.8, 9.1, 11.5, 12.0, 14.3, 15.8, 17.2, 18.9, 20.1, 22.4, 24.0, 26.5, 28.2, 30.0, 33.4, 36.1, 39.8, 42.5, 46.0, 50.2, 55.6, 61.0, 68.4, 75.0];
        let (q, alpha, beta) = fit_gamma_spi(rain);
        assert!((q - 2.424242424242424e-01).abs() < TOL, "q mismatch: {q}");
        assert!((alpha - 2.343512595123564e+00).abs() < TOL, "alpha mismatch: {alpha}");
        assert!((beta - 1.312559619436487e+01).abs() < TOL, "beta mismatch: {beta}");
        let spi_pos = compute_spi(25.0, q, alpha, beta);
        assert!((spi_pos - (2.427059744344198e-01)).abs() < TOL, "spi_pos mismatch: {spi_pos}");
        let spi_zero = compute_spi(0.0, q, alpha, beta);
        assert!((spi_zero - (-6.985257103450601e-01)).abs() < TOL, "spi_zero mismatch: {spi_zero}");
    }

    #[test]
    fn test_loglogistic_spei_matches_scipy() {
        let wb = vec![-14.2, -12.5, -11.0, -9.8, -8.4, -7.2, -6.1, -5.0, -4.1, -3.2, -2.1, -1.0, 0.2, 1.3, 2.5, 3.6, 4.8, 6.1, 7.5, 9.0, 10.4, 12.1, 13.8, 15.9, 18.0, 20.5, 23.2, 26.4, 30.0, 34.5, 40.0, 46.8, 55.0];
        let (alpha, beta, gamma_loc) = fit_loglogistic_spei(wb);
        assert!((alpha - 3.718120698725518e+01).abs() < TOL, "alpha mismatch: {alpha}");
        assert!((beta - 4.246499103758021e+00).abs() < TOL, "beta mismatch: {beta}");
        assert!((gamma_loc - (-3.180265626445620e+01)).abs() < TOL, "gamma mismatch: {gamma_loc}");
        let spei_val = compute_spei(12.0, alpha, beta, gamma_loc);
        assert!((spei_val - (4.324481124339053e-01)).abs() < TOL, "spei mismatch: {spei_val}");
    }

    #[test]
    fn test_thermodynamics_helpers() {
        let vpd = calculate_vpd(30.0, 20.0);
        assert!(vpd > 1.8 && vpd < 2.0, "unexpected vpd: {vpd}");
        assert!((calculate_sm_rz(0.2, 0.3) - 0.275).abs() < 1e-12);
        assert!((calculate_vci(0.4, 0.2, 0.6) - 50.0).abs() < 1e-12);
    }
}
