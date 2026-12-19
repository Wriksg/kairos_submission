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

    // Release GIL and parallelize across all Talukas using Rayon
    let results: Vec<Vec<f64>> = py.allow_threads(|| {
        (0..r.len()).into_par_iter().map(|i| {
            let mut rng = thread_rng();
            let dist_p = Normal::new(0.0, 0.1).unwrap(); // Noise for rainfall
            let dist_t = Normal::new(0.0, 0.2).unwrap(); // Noise for temp
            
            let mut ensemble_sm = Vec::with_capacity(n_ensemble);
            let mut ensemble_vpd = Vec::with_capacity(n_ensemble);

            for _ in 0..n_ensemble {
                // 1. Perturb weather
                let p_shock = r[i] * (1.0 + rain_delta_pct / 100.0) + dist_p.sample(&mut rng);
                let t_shock = t[i] + temp_delta_c + dist_t.sample(&mut rng);
                
                // 2. Update VPD (simplified thermodynamics)
                let es = 0.6108 * ((17.27 * t_shock) / (t_shock + 237.3)).exp();
                let ea = 0.6108 * ((17.27 * td[i]) / (td[i] + 237.3)).exp();
                let vpd = (es - ea).max(0.0);

                // 3. Soil Water Balance (Bucket Model)
                // S_next = clip(S_now + P - AET, S_min, S_max)
                let s_now = sm[i] * 280.0; // Convert m3/m3 to mm (depth 28cm)
                let s_max = 126.0; 
                let s_min = 28.0;
                
                // Actual Evapotranspiration (AET) scales with available moisture
                let aet = pet[i] * ((s_now - s_min) / (s_max - s_min)).max(0.0).min(1.0);
                let s_next = (s_now + p_shock - aet).clamp(s_min, s_max);
                
                ensemble_sm.push(s_next / 280.0);
                ensemble_vpd.push(vpd);
            }

            // Return Median and 95% bounds: [sm_med, sm_p05, sm_p95, vpd_med]
            ensemble_sm.sort_by(|a, b| a.partial_cmp(b).unwrap());
            ensemble_vpd.sort_by(|a, b| a.partial_cmp(b).unwrap());
            
            vec![
                ensemble_sm[n_ensemble / 2],
                ensemble_sm[n_ensemble / 20],
                ensemble_sm[(n_ensemble * 19) / 20],
                ensemble_vpd[n_ensemble / 2]
            ]
        }).collect()
    });

    PyArray2::from_vec2_bound(py, &results).unwrap()
}
