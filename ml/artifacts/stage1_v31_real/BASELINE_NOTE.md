# Stage 1 Production Baseline — `mq_vec_d3`

- **Model:** XGBoost `3.4.1` single multi-quantile vector regressor (`objective="reg:quantileerror"`, `quantile_alpha=[0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]`, `tree_method="hist"`, `max_depth=3`, `min_child_weight=50`, `reg_alpha=3.0`, `reg_lambda=25.0`, `subsample=0.7`, `colsample_bytree=0.7`, `learning_rate=0.03`, `early_stopping_rounds=30`).
- **Splits:** Train `2002–2013` (`target_year <= 2013`), Val `2014–2016` (`target_year <= 2016`). Zero `2017–2023` rows loaded.
- **Why `mq_vec_d3` over `reg_d3` / `reg_d3_no_tele` / `stage1a_d5_archive`:**
  - **0.00% raw quantile crossing** across all 3 horizons by construction (vs. `18.62%` / `11.32%` in `stage1a_d5`, `2.27%` / `1.32%` / `3.12%` in `reg_d3`, and `13.73%` in `reg_d3_no_tele` `flash_20d`).
  - **No degenerate `best_iter=0` extreme quantiles** (`flash_20d=316`, `seasonal_1m=499`, `seasonal_3m=41` vs. `reg_d3` `seasonal_3m` `q90=0, q95=2` and `stage1a_d5` `q10=0, q90=0, q95=0`).
  - **Comparable val Skill Score** (within `0.004–0.009` of the best single-quantile `reg_d3` variant on every horizon; strictly better val SS on `seasonal_1m` than `stage1a_d5`).
  - **Previous `max_depth=5` artifacts preserved** in `ml/artifacts/stage1a_d5_archive/` for reference.
