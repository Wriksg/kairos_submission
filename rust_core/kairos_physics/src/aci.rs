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
