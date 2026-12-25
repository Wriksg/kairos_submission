use numpy::{PyArray2, PyReadonlyArray1};
use pyo3::prelude::*;
use rayon::prelude::*;
use rand::prelude::*;
use rand_distr::{Normal, Distribution};

pub fn rollout_soil_water_mc<'py>(
    py: Python<'py>,
    rain_mm: PyReadonlyArray1<'py, f64>,
    tmean_c: PyReadonlyArray1<'py, f64>,
    td_c: PyReadonlyArray1<'py, f64>,
    pet_mm: PyReadonlyArray1<'py, f64>,
    sm_rz: PyReadonlyArray1<'py, f64>,
    rain_delta_pct: f64,
    temp_delta_c: f64,
    n_ensemble: usize,
) -> Bound<'py, PyArray2<f64>> {
    let r = rain_mm.as_slice().unwrap();
    let t = tmean_c.as_slice().unwrap();
    let td = td_c.as_slice().unwrap();
    let pet = pet_mm.as_slice().unwrap();
    let sm = sm_rz.as_slice().unwrap();
    let results: Vec<Vec<f64>> = py.allow_threads(|| {
        (0..r.len()).into_par_iter().map(|i| {
            let mut rng = thread_rng();
            let dist_p = Normal::new(0.0, 0.1).unwrap();
            let dist_t = Normal::new(0.0, 0.2).unwrap();
            let mut ensemble_sm = Vec::with_capacity(n_ensemble);
            let mut ensemble_vpd = Vec::with_capacity(n_ensemble);
            for _ in 0..n_ensemble {
                let p_shock = r[i] * (1.0 + rain_delta_pct / 100.0) + dist_p.sample(&mut rng);
                let t_shock = t[i] + temp_delta_c + dist_t.sample(&mut rng);
                let es = 0.6108 * ((17.27 * t_shock) / (t_shock + 237.3)).exp();
                let ea = 0.6108 * ((17.27 * td[i]) / (td[i] + 237.3)).exp();
                let vpd = (es - ea).max(0.0);
                // Deliberate no-op baseline guard: when temp_delta_c == 0.0, MC random temperature
                // draws (dist_t) do not perturb PET — PET uses unperturbed pet[i] directly so
                // (0, 0) is bit-identical. PET' temperature scaling applies only to explicit temp_delta_c != 0.
                let pet_shock = if temp_delta_c == 0.0 {
                    pet[i]
                } else {
                    (pet[i] * ((t[i] + temp_delta_c + 17.8) / (t[i] + 17.8).max(1e-6))).max(0.0)
                };
                let s_now = sm[i] * 280.0;
                let s_max = 126.0;
                let s_min = 28.0;
                let aet = pet_shock * ((s_now - s_min) / (s_max - s_min)).max(0.0).min(1.0);
                let s_next = (s_now + p_shock - aet).clamp(s_min, s_max);
                ensemble_sm.push(s_next / 280.0);
                ensemble_vpd.push(vpd);
            }
            ensemble_sm.sort_by(|a, b| a.partial_cmp(b).unwrap());
            ensemble_vpd.sort_by(|a, b| a.partial_cmp(b).unwrap());
            vec![ensemble_sm[n_ensemble / 2], ensemble_sm[n_ensemble / 20], ensemble_sm[(n_ensemble * 19) / 20], ensemble_vpd[n_ensemble / 2]]
        }).collect()
    });
    PyArray2::from_vec2_bound(py, &results).unwrap()
}
