# Stage 2 Rejected — Rust Rough Path Levy-Area Features

**Decision:** Tested and **excluded** from the ML feature set. Do not carry into Stage 3.

Rust rough-path Levy-area features (`compute_rough_path_features_batch`) were tested as ML inputs on top of the real-data Stage 1 `mq_vec_d3` baseline (`VAL 2014-2016`, zero `2017+` rows read) and did **not** improve validation skill score or calibration:

- `flash_20d`: dSS = `+0.0011`, dPB = `-0.0001`, ACI Width90 = `3.7823 -> 3.8403` (`+0.0580`), RP gain = `8.94%`
- `seasonal_1m`: dSS = `+0.0036`, dPB = `+0.0022` (worse), RawCov90 = `72.76% -> 72.46%`, ACI Width90 = `3.4541 -> 3.4722` (`+0.0182`), RP gain = `7.43%`
- `seasonal_3m`: dSS = `+0.0005`, dPB = `-0.0000`, ACI Width90 = `4.5734 -> 4.5917` (`+0.0183`), `best_iter` = `41 -> 30`, RP gain = `10.50%`

Retained in the Rust physics core (`rust_core/kairos_physics/src/rough_paths.rs`, Pillars 1/3/4) for its original purpose, but excluded from the ML feature set.
