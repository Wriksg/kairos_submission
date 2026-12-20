// PILLAR 1: Rough Path Theory (depth-2 Chen-Fliess log-signatures & signed Levy area)
use rayon::prelude::*;

#[inline]
fn trailing_slice(v: &[f64], window_k: usize) -> &[f64] {
    if window_k >= 2 && v.len() > window_k {
        &v[v.len() - window_k..]
    } else {
        v
    }
}

#[inline]
fn levy_area(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len().min(y.len());
    if n < 2 {
        return 0.0;
    }
    let x0 = x[0];
    let y0 = y[0];
    let mut sum = 0.0;
    for k in 0..(n - 1) {
        let dx = x[k + 1] - x[k];
        let dy = y[k + 1] - y[k];
        sum += (x[k] - x0) * dy - (y[k] - y0) * dx;
    }
    0.5 * sum
}

/// Computes (levy_rain_vpd, levy_rain_sm, levy_vpd_sm, path_length) on the trailing `window_k` points.
pub fn compute_rough_path_features_slice(
    rain: &[f64],
    vpd: &[f64],
    sm: &[f64],
    window_k: usize,
) -> (f64, f64, f64, f64) {
    let n_all = rain.len().min(vpd.len()).min(sm.len());
    if n_all < 2 || window_k < 2 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let r = trailing_slice(&rain[..n_all], window_k);
    let v = trailing_slice(&vpd[..n_all], window_k);
    let s = trailing_slice(&sm[..n_all], window_k);

    let l_rv = levy_area(r, v);
    let l_rs = levy_area(r, s);
    let l_vs = levy_area(v, s);

    let mut path_len = 0.0;
    for k in 0..(r.len() - 1) {
        let dr = r[k + 1] - r[k];
        let dv = v[k + 1] - v[k];
        let ds = s[k + 1] - s[k];
        path_len += (dr * dr + dv * dv + ds * ds).sqrt();
    }

    (l_rv, l_rs, l_vs, path_len)
}

pub fn compute_rough_path_features(
    rain: Vec<f64>,
    vpd: Vec<f64>,
    sm: Vec<f64>,
    window_k: usize,
) -> (f64, f64, f64, f64) {
    compute_rough_path_features_slice(&rain, &vpd, &sm, window_k)
}

/// Rayon-parallelized batch computation returning exactly 6 specified causal features per Taluka:
/// [levy_rain_vpd_6d, levy_rain_sm_6d, levy_vpd_sm_6d, path_length_6d, levy_rain_vpd_3d, levy_vpd_sm_3d]
pub fn compute_rough_path_features_batch(
    rain_series: &[Vec<f64>],
    vpd_series: &[Vec<f64>],
    sm_series: &[Vec<f64>],
    window_long: usize,
    window_short: usize,
) -> Vec<Vec<f64>> {
    let n = rain_series.len().min(vpd_series.len()).min(sm_series.len());
    (0..n)
        .into_par_iter()
        .map(|i| {
            let (rv6, rs6, vs6, len6) = compute_rough_path_features_slice(
                &rain_series[i], &vpd_series[i], &sm_series[i], window_long,
            );
            let (rv3, _rs3, vs3, _len3) = compute_rough_path_features_slice(
                &rain_series[i], &vpd_series[i], &sm_series[i], window_short,
            );
            vec![rv6, rs6, vs6, len6, rv3, vs3]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_levy_area_sign_flip_and_invariance() {
        let sm = vec![0.0, 0.0, 0.0];
        // Rain precedes VPD spike -> positive
        let (rv_pos, _, _, len_pos) = compute_rough_path_features_slice(
            &[0.0, 1.0, 1.0], &[0.0, 0.0, 1.0], &sm, 3,
        );
        // VPD spike precedes rain -> negative
        let (rv_neg, _, _, len_neg) = compute_rough_path_features_slice(
            &[0.0, 0.0, 1.0], &[0.0, 1.0, 1.0], &sm, 3,
        );
        assert!((rv_pos - 0.5).abs() < 1e-12);
        assert!((rv_neg + 0.5).abs() < 1e-12);
        assert!((len_pos - 2.0).abs() < 1e-12);
        assert!((len_neg - 2.0).abs() < 1e-12);

        // Reparameterization invariance
        let (rv_warped, _, _, _) = compute_rough_path_features_slice(
            &[0.0, 0.5, 1.0, 1.0, 1.0], &[0.0, 0.0, 0.0, 0.5, 1.0], &[0.0; 5], 5,
        );
        assert!((rv_warped - 0.5).abs() < 1e-12);
    }

    #[test]
    fn test_batch_output_shape_and_edge_case() {
        let r = vec![vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0], vec![1.0]];
        let v = vec![vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.0], vec![1.0]];
        let s = vec![vec![0.0; 6], vec![0.5]];
        let out = compute_rough_path_features_batch(&r, &v, &s, 6, 3);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].len(), 6);
        assert!((out[0][0] - 0.5).abs() < 1e-12);
        assert!((out[0][4] - 0.5).abs() < 1e-12);
        assert_eq!(out[1], vec![0.0; 6]);
    }
}
