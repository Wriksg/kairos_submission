use std::collections::VecDeque;

fn linear_quantile(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Raw sequential ACI using signed CQR scores: e_signed = max(q05 - y, y - q95).
/// Negative inside [q05, q95], > 0 outside.
pub fn run_aci(nonconformity_scores: Vec<f64>, target_alpha: f64, gamma: f64) -> Vec<f64> {
    let mut alpha_t = target_alpha;
    let mut alpha_sequence = Vec::with_capacity(nonconformity_scores.len());
    for &e in &nonconformity_scores {
        alpha_sequence.push(alpha_t);
        let err_t = if e > 0.0 { 1.0 } else { 0.0 };
        alpha_t = (alpha_t + gamma * (target_alpha - err_t)).clamp(0.01, 0.40);
    }
    alpha_sequence
}

/// Global chronological dekadal closed-loop CQR-ACI (Option a: all 76 Talukas share alpha_t per dekad).
/// Strictly causal: q_hat_t uses only prior dekads (< t).
pub fn run_aci_dekadal_closed_loop(
    scores: Vec<f64>,
    dekad_sizes: Vec<usize>,
    target_alpha: f64,
    gamma: f64,
    window_size: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut alpha_t = target_alpha;
    let mut history: VecDeque<f64> = VecDeque::with_capacity(window_size.max(1));
    let mut alpha_out = Vec::with_capacity(dekad_sizes.len());
    let mut q_hat_out = Vec::with_capacity(dekad_sizes.len());
    let mut buf: Vec<f64> = Vec::new();
    let mut offset = 0usize;

    for sz in dekad_sizes {
        if sz == 0 || offset + sz > scores.len() {
            break;
        }
        let batch = &scores[offset..offset + sz];
        offset += sz;

        let q_hat_t = if history.is_empty() {
            0.0
        } else {
            buf.clear();
            buf.extend(history.iter().copied());
            buf.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            linear_quantile(&buf, 1.0 - alpha_t)
        };

        alpha_out.push(alpha_t);
        q_hat_out.push(q_hat_t);

        let misses = batch.iter().filter(|&&e| e > q_hat_t).count();
        let err_t = misses as f64 / sz as f64;
        alpha_t = (alpha_t + gamma * (target_alpha - err_t)).clamp(0.01, 0.40);

        for &e in batch {
            if window_size > 0 {
                if history.len() >= window_size {
                    history.pop_front();
                }
                history.push_back(e);
            }
        }
    }

    (alpha_out, q_hat_out)
}
