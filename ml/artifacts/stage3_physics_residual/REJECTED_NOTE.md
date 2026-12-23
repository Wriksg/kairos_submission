# Stage 3 Rejected — Physics Residual & Symbolic Correction ML Feature

**Decision:** Tested and **excluded** from the ML feature set. Reverted to Stage 1 `mq_vec_d3`.

Calibrated 2-layer Brooks-Corey + STLSQ 8-term symbolic law (`data/physics/discovered_symbolic_law.json`,
`data/physics/taluka_soil_params_76_real.json`) with strictly causal frozen `1981-2013` climatological
forcing was tested on top of Stage 1 `mq_vec_d3` (`VAL 2014-2016`, zero `2017+` rows read):

- **Unit sanity (`m3/m3`):** `phys_sm_t2` in `[0.1413, 0.5359]`, `hit_lo=0`, `hit_hi=0` (no Euler blow-up).
  Standalone climatology-forced rollout trailed Persistence (`RMSE 0.0679 vs 0.0645 m3/m3`; `Phys SS=-0.2689`
  val, `obs - phys mean=-0.0259 m3/m3`).
- `flash_20d` (residual `r = SMA_{t+2} - y_phys_{t+2}`, `phys_gain=17.07%`): `dSS=-0.0026`, `dPB=-0.0036`,
  `RawCov90 79.89% -> 83.06%`, `ACI Cov90 91.07%`, **`ACI W90 3.7823 -> 3.9360 (+0.1537)`**.
- `seasonal_1m` (`phys_sma_t3`, `phys_gain=3.11%`): `dSS=-0.0037`, `dPB=+0.0010`, `ACI W90 3.4541 -> 3.4462 (-0.0079)`.
- `seasonal_3m` (`phys_sma_t9`, `phys_gain=3.71%`): `dSS=+0.0002`, `dPB=-0.0006`, `ACI W90 4.5734 -> 4.5711 (-0.0024)`.

Retained in `data/physics/` and `omega_lab/` as an informative physics discovery (closing 86-99% of
monsoon residual bias standalone under known forcing), but excluded from the production ML layer.
