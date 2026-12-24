"""Shared temporal split and artifact constants for PROJECT KAIROS ML.

HARD BLIND-TEST BOUNDARY: MAX_TARGET_YEAR = 2016.
Rows from 2017-2023 must NOT be loaded or inspected until the dedicated
blind ablation step.
"""

RAW_PATH = "data/processed/kairos_raw_dekadal.parquet"
FEATURE_PATH = "data/processed/kairos_features_2002_2024.parquet"
MIN_FEATURE_YEAR = 2002
TRAIN_MAX_YEAR = 2013
VAL_MIN_YEAR = 2014
MAX_TARGET_YEAR = 2016
QUANTILES = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
DEFAULT_ARTIFACT_DIR = "ml/artifacts/stage1_v31_real"
