# PROJECT KAIROS

## Pillar 2B Scope Change (gMAM Instanton Module)

The Freidlin-Wentzell gMAM instanton method (`omega_lab/03_casadi_gmam_instantons.py`, wrapped by `rust_core/kairos_physics/src/instanton.rs`) was **tested and ruled out** as an early-warning tool. It does **not** provide 4–6 dekad early warning for drought collapse: the quasi-potential barrier `V_j` coincides with or lags the `SMA_z` collapse threshold signal (confirmed by direct IPOPT bypass testing on `MH_LAT_06` and `MH_BID_03`, 2015).

Pillar 2B is strictly a **retrospective collapse-severity and attribution tool**, not a predictive or early-warning component.

- **Flagship retrospective figure:** `latur_beed_retrospective_severity_attribution.svg` (2015 vs 2013, `d10..d30`). The `d16` year-over-year barrier contrast (2015 is 79.4%–88.8% lower than 2013 across Beed and Latur) is **`n=1`, unvalidated**, and recorded strictly as a candidate follow-up direction — not a finished result.
- **Runtime & packaging:** See `PACKAGING.md`. `solve_gmam_instanton` is an on-demand offline call and is **not** self-contained in the `kairos_physics` wheel or part of the `< 35 ms` hot path.
- **Default solver behavior:** The `ALREADY_COLLAPSED` shortcut remains fixed as production default (no bypass exposed).
