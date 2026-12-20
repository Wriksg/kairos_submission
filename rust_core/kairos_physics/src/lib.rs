use pyo3::prelude::*;
mod hydro_fit;
mod aci;
mod water_balance;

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
    Ok(())
}
