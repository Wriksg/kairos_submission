use pyo3::prelude::*;
mod hydro_fit;
mod aci;
mod water_balance;
mod rough_paths;
mod sheaf_tda;
mod dro_geometry;
mod instanton;

#[pyclass(get_all)]
#[derive(Clone, Debug)]
struct PersistenceResult {
    b0_pairs: Vec<(f64, f64)>,
    b1_pairs: Vec<(f64, f64)>,
    b0_essential: Vec<f64>,
    b1_essential: Vec<f64>,
    b0_dry_total_persistence: f64,
    b0_largest_dry_frac: f64,
    tda_coalescence_b0: f64,
    tda_ring_persistence_b1: f64,
}

#[pyfunction] fn fit_gamma_spi(v: Vec<f64>) -> (f64, f64, f64) { hydro_fit::fit_gamma_spi(v) }
#[pyfunction] fn fit_loglogistic_spei(v: Vec<f64>) -> (f64, f64, f64) { hydro_fit::fit_loglogistic_spei(v) }
#[pyfunction] fn compute_spi(x: f64, q: f64, a: f64, b: f64) -> f64 { hydro_fit::compute_spi(x, q, a, b) }
#[pyfunction] fn compute_spei(x: f64, a: f64, b: f64, g: f64) -> f64 { hydro_fit::compute_spei(x, a, b, g) }
#[pyfunction] fn calculate_vpd(t: f64, td: f64) -> f64 { hydro_fit::calculate_vpd(t, td) }
#[pyfunction] fn calculate_sm_rz(s1: f64, s2: f64) -> f64 { hydro_fit::calculate_sm_rz(s1, s2) }
#[pyfunction] fn calculate_vci(n: f64, mi: f64, ma: f64) -> f64 { hydro_fit::calculate_vci(n, mi, ma) }
#[pyfunction] fn fit_all_gamma_spi(d: Vec<Vec<f64>>) -> Vec<(f64, f64, f64)> { hydro_fit::fit_all_gamma_spi(d) }
#[pyfunction] fn fit_all_loglogistic_spei(d: Vec<Vec<f64>>) -> Vec<(f64, f64, f64)> { hydro_fit::fit_all_loglogistic_spei(d) }
#[pyfunction] fn run_aci(ns: Vec<f64>, ta: f64, g: f64) -> Vec<f64> { aci::run_aci(ns, ta, g) }

#[pyfunction]
fn run_aci_dekadal_closed_loop(
    scores: Vec<f64>,
    dekad_sizes: Vec<usize>,
    target_alpha: f64,
    gamma: f64,
    window_size: usize,
) -> (Vec<f64>, Vec<f64>) {
    aci::run_aci_dekadal_closed_loop(scores, dekad_sizes, target_alpha, gamma, window_size)
}

#[pyfunction]
fn rollout_soil_water_mc<'py>(
    py: Python<'py>,
    rain_mm: numpy::PyReadonlyArray1<'py, f64>,
    tmean_c: numpy::PyReadonlyArray1<'py, f64>,
    td_c: numpy::PyReadonlyArray1<'py, f64>,
    pet_mm: numpy::PyReadonlyArray1<'py, f64>,
    sm_rz: numpy::PyReadonlyArray1<'py, f64>,
    rain_delta_pct: f64,
    temp_delta_c: f64,
    n_ensemble: usize,
) -> Bound<'py, numpy::PyArray2<f64>> {
    water_balance::rollout_soil_water_mc(
        py, rain_mm, tmean_c, td_c, pet_mm, sm_rz,
        rain_delta_pct, temp_delta_c, n_ensemble,
    )
}

#[pyfunction]
fn compute_rough_path_features(
    rain: Vec<f64>,
    vpd: Vec<f64>,
    sm: Vec<f64>,
    window_k: usize,
) -> (f64, f64, f64, f64) {
    rough_paths::compute_rough_path_features(rain, vpd, sm, window_k)
}

#[pyfunction]
#[pyo3(signature = (rain_series, vpd_series, sm_series, window_long=6, window_short=3))]
fn compute_rough_path_features_batch(
    py: Python<'_>,
    rain_series: Vec<Vec<f64>>,
    vpd_series: Vec<Vec<f64>>,
    sm_series: Vec<Vec<f64>>,
    window_long: usize,
    window_short: usize,
) -> Vec<Vec<f64>> {
    py.allow_threads(|| {
        rough_paths::compute_rough_path_features_batch(
            &rain_series, &vpd_series, &sm_series, window_long, window_short,
        )
    })
}

#[pyfunction]
#[pyo3(signature = (sma_values, vertices, edges, triangles, dry_threshold=-1.0))]
fn compute_persistence(
    sma_values: Vec<f64>,
    vertices: Vec<String>,
    edges: Vec<(usize, usize)>,
    triangles: Vec<(usize, usize, usize)>,
    dry_threshold: f64,
) -> PersistenceResult {
    let r = sheaf_tda::compute_persistence(&sma_values, &vertices, &edges, &triangles, dry_threshold);
    PersistenceResult {
        b0_pairs: r.b0_pairs,
        b1_pairs: r.b1_pairs,
        b0_essential: r.b0_essential,
        b1_essential: r.b1_essential,
        b0_dry_total_persistence: r.b0_dry_total_persistence,
        b0_largest_dry_frac: r.b0_largest_dry_frac,
        tda_coalescence_b0: r.tda_coalescence_b0,
        tda_ring_persistence_b1: r.tda_ring_persistence_b1,
    }
}

#[pyfunction]
#[pyo3(signature = (stalks, river_edges, weights=None))]
fn compute_sheaf_energy(
    stalks: Vec<[f64; 2]>,
    river_edges: Vec<(usize, usize, [[f64; 2]; 2])>,
    weights: Option<Vec<f64>>,
) -> (f64, Vec<f64>) {
    sheaf_tda::compute_sheaf_energy(&stalks, &river_edges, weights.as_deref())
}

#[pyfunction]
fn fisher_rao_velocity(
    mu_t: f64,
    sigma_t: f64,
    mu_prev: f64,
    sigma_prev: f64,
    sigma_bar: f64,
) -> f64 {
    dro_geometry::fisher_rao_velocity(mu_t, sigma_t, mu_prev, sigma_prev, sigma_bar)
}

#[pyfunction]
fn fisher_rao_velocity_batch(
    py: Python<'_>,
    mu_t: Vec<f64>,
    sigma_t: Vec<f64>,
    mu_prev: Vec<f64>,
    sigma_prev: Vec<f64>,
    sigma_bar: Vec<f64>,
) -> Vec<f64> {
    py.allow_threads(|| {
        dro_geometry::fisher_rao_velocity_batch(&mu_t, &sigma_t, &mu_prev, &sigma_prev, &sigma_bar)
    })
}

#[pyfunction]
fn wasserstein_dro_risk(
    p_nominal: f64,
    aci_width: f64,
    collapse_barrier_v: f64,
    kappa1: f64,
    kappa2: f64,
    v0: f64,
    lipschitz_l: f64,
) -> f64 {
    dro_geometry::wasserstein_dro_risk(
        p_nominal, aci_width, collapse_barrier_v, kappa1, kappa2, v0, lipschitz_l,
    )
}

#[pyfunction]
fn wasserstein_dro_risk_batch(
    py: Python<'_>,
    p_nominal: Vec<f64>,
    aci_width: Vec<f64>,
    collapse_barrier_v: Vec<f64>,
    kappa1: f64,
    kappa2: f64,
    v0: f64,
    lipschitz_l: f64,
) -> Vec<f64> {
    py.allow_threads(|| {
        dro_geometry::wasserstein_dro_risk_batch(
            &p_nominal, &aci_width, &collapse_barrier_v, kappa1, kappa2, v0, lipschitz_l,
        )
    })
}


#[pyfunction]
fn solve_gmam_instanton(
    py: Python<'_>,
    taluka_id: String,
    dekad: u8,
    year: i32,
) -> PyResult<instanton::InstantonResult> {
    let python_bin = match std::env::var("KAIROS_PYTHON") {
        Ok(b) if !b.trim().is_empty() => b,
        _ => py
            .import_bound("sys")?
            .getattr("executable")?
            .extract::<String>()?,
    };
    py.allow_threads(|| {
        instanton::solve_gmam_instanton_subprocess(&python_bin, &taluka_id, dekad, year)
    })
    .map_err(pyo3::exceptions::PyRuntimeError::new_err)
}

#[pymodule]
fn kairos_physics(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(fit_gamma_spi, m)?)?;
    m.add_function(wrap_pyfunction!(fit_loglogistic_spei, m)?)?;
    m.add_function(wrap_pyfunction!(compute_spi, m)?)?;
    m.add_function(wrap_pyfunction!(compute_spei, m)?)?;
    m.add_function(wrap_pyfunction!(calculate_vpd, m)?)?;
    m.add_function(wrap_pyfunction!(calculate_sm_rz, m)?)?;
    m.add_function(wrap_pyfunction!(calculate_vci, m)?)?;
    m.add_function(wrap_pyfunction!(fit_all_gamma_spi, m)?)?;
    m.add_function(wrap_pyfunction!(fit_all_loglogistic_spei, m)?)?;
    m.add_function(wrap_pyfunction!(run_aci, m)?)?;
    m.add_function(wrap_pyfunction!(run_aci_dekadal_closed_loop, m)?)?;
    m.add_function(wrap_pyfunction!(rollout_soil_water_mc, m)?)?;
    m.add_function(wrap_pyfunction!(compute_rough_path_features, m)?)?;
    m.add_function(wrap_pyfunction!(compute_rough_path_features_batch, m)?)?;
    m.add_function(wrap_pyfunction!(compute_persistence, m)?)?;
    m.add_function(wrap_pyfunction!(compute_sheaf_energy, m)?)?;
    m.add_function(wrap_pyfunction!(fisher_rao_velocity, m)?)?;
    m.add_function(wrap_pyfunction!(fisher_rao_velocity_batch, m)?)?;
    m.add_function(wrap_pyfunction!(wasserstein_dro_risk, m)?)?;
    m.add_function(wrap_pyfunction!(wasserstein_dro_risk_batch, m)?)?;
    m.add_class::<PersistenceResult>()?;
    m.add_function(wrap_pyfunction!(solve_gmam_instanton, m)?)?;
    m.add_class::<instanton::InstantonResult>()?;
    Ok(())
}
