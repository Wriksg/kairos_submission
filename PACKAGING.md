# Packaging & Runtime Notes (`kairos_physics`)

## `solve_gmam_instanton` Is NOT Self-Contained in the Wheel

Installing `kairos_physics-*.whl` alone is **not** sufficient to call `kairos_physics.solve_gmam_instanton(taluka_id, dekad, year)`.

`rust_core/kairos_physics/src/instanton.rs` shells out to `omega_lab/gmam_single_cli.py` over a strict single-line JSON stdout contract because the validated solver (`omega_lab/03_casadi_gmam_instantons.py`) executes `omega_lab/01_jax_fractional_ude_real.py` (JAX) at import time using a CWD-relative path.

### Required Runtime Dependencies & Files
- **Python packages:** `casadi` (validated on `3.8.2` with IPOPT), `jax`, `numpy`, `pandas` (plus parquet engine e.g. `pyarrow`).
- **Scripts (relative to repo root):** `omega_lab/gmam_single_cli.py`, `omega_lab/03_casadi_gmam_instantons.py`, `omega_lab/01_jax_fractional_ude_real.py`.
- **Data files (relative to repo root):** `data/physics/taluka_soil_params_76_real.json`, `data/physics/discovered_symbolic_law.json`, `data/real/kairos_raw_dekadal.parquet`.

### Environment Variables (Required Outside Repo Root)
- `KAIROS_REPO_ROOT`: Absolute path to repo root containing `omega_lab/` and `data/` (defaults to CWD).
- `KAIROS_PYTHON`: Absolute path to Python interpreter with CasADi/JAX installed (defaults to calling `sys.executable`).

### Performance & Scope (Not on the Hot Path)
- `solve_gmam_instanton` is an **on-demand, offline retrospective call** (subprocess startup + JAX/CasADi load + IPOPT solve takes multiple seconds per call). It is **NOT** part of the `< 35 ms` FastAPI hot path.
- **Scope:** Retrospective collapse-severity / attribution only — not a predictive or early-warning tool. The `ALREADY_COLLAPSED` shortcut is fixed as default production behavior and is not bypassable through the wrapper.

### Output Contract
JSON line: `{"taluka_id":"MH_LAT_06","dekad":16,"year":2015,"v":16.813,"iterations":132,"status":"Solve_Succeeded"}`
Allowed `status`: `"Solve_Succeeded"`, `"Solved_To_Acceptable_Level"`, `"ALREADY_COLLAPSED"`. Non-zero exit, malformed/multi-line stdout, non-finite `v`, or unexpected `status` raises `RuntimeError`.
