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
