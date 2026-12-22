import sys
import pandas as pd

RAW_PATH = "data/processed/kairos_raw_dekadal.parquet"
FEATURE_PATH = "data/processed/kairos_features_2002_2024.parquet"

def check(label, passed, detail=""):
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {label}" + (f" -> {detail}" if detail else ""))
    return passed

def main():
    print(f"Auditing raw panel: {RAW_PATH}")
    df = pd.read_parquet(RAW_PATH)
    print(f"Loaded shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")

    hard_ok = True

    # 1. Complete Panel Coverage
    print("\n--- [1] PANEL COVERAGE ---")
    n_talukas = df['taluka_id'].nunique()
    n_years = df['year'].nunique()
    n_dekads = df['dekad_of_year'].nunique()
    expected_rows = 76 * 44 * 36
    dup_count = int(df.duplicated(subset=['taluka_id', 'year', 'dekad_of_year']).sum())
    nan_count = int(df.isna().sum().sum())

    hard_ok &= check("Taluka count == 76", n_talukas == 76, f"found {n_talukas}")
    hard_ok &= check("Year count == 44 (1981-2024)", n_years == 44 and df['year'].min() == 1981 and df['year'].max() == 2024, f"{n_years} years ({df['year'].min()}-{df['year'].max()})")
    hard_ok &= check("Dekad count == 36 (1-36)", n_dekads == 36 and df['dekad_of_year'].min() == 1 and df['dekad_of_year'].max() == 36, f"{n_dekads} dekads")
    hard_ok &= check("Row count == 120,384", len(df) == expected_rows, f"found {len(df)}")
    hard_ok &= check("Zero duplicate (taluka, year, dekad) keys", dup_count == 0, f"duplicates={dup_count}")
    hard_ok &= check("Zero NaN values in raw panel", nan_count == 0, f"nans={nan_count}")

    # 2. Physical Sanity Bounds
    print("\n--- [2] PHYSICAL RANGE BOUNDS ---")
    rain_bad = int(((df['rain_mm'] < 0.0) | (df['rain_mm'] > 800.0)).sum())
    check("rain_mm in [0, 800]", rain_bad == 0, f"violations={rain_bad}, range=[{df['rain_mm'].min():.2f}, {df['rain_mm'].max():.2f}]")

    td_gt_tmean = int((df['td_c'] > df['tmean_c']).sum())
    check("td_c <= tmean_c", td_gt_tmean == 0, f"violations={td_gt_tmean} ({td_gt_tmean/len(df):.3%} of rows)")

    if 'tmax_c' in df.columns:
        tmean_gt_tmax = int((df['tmean_c'] > df['tmax_c']).sum())
        check("tmean_c <= tmax_c", tmean_gt_tmax == 0, f"violations={tmean_gt_tmax}")
    else:
        print("[SKIP] tmean_c <= tmax_c -> column 'tmax_c' not present in synthetic raw panel")

    pet_bad = int((df['pet_mm'] < 0.0).sum())
    check("pet_mm >= 0", pet_bad == 0, f"violations={pet_bad}, min={df['pet_mm'].min():.2f}")

    sm_bad = int(((df['sm_rz_m3m3'] < 0.02) | (df['sm_rz_m3m3'] > 0.60)).sum())
    check("sm_rz_m3m3 in [0.02, 0.60]", sm_bad == 0, f"violations={sm_bad}, range=[{df['sm_rz_m3m3'].min():.4f}, {df['sm_rz_m3m3'].max():.4f}]")

    # 3. Sentinel-1 Quarantine Check
    print("\n--- [3] SENTINEL-1 SAR QUARANTINE ---")
    raw_sar_cols = [c for c in df.columns if 'sar' in c.lower() or 'rvi' in c.lower()]
    if not raw_sar_cols:
        print("[INFO] No SAR/RVI column exists in raw panel (synthetic data)")
    else:
        print(f"[INFO] SAR/RVI columns found in raw panel (diagnostic only): {raw_sar_cols}")

    feat_df = pd.read_parquet(FEATURE_PATH)
    ml_sar_cols = [c for c in feat_df.columns if 'sar' in c.lower() or 'rvi' in c.lower()]
    hard_ok &= check("No SAR/RVI column in ML feature matrix", len(ml_sar_cols) == 0, f"found={ml_sar_cols}")

    print("\n============================================================")
    print(f"AUDIT RESULT (structural + SAR quarantine): {'PASS' if hard_ok else 'FAIL'}")
    print("============================================================")
    if not hard_ok:
        sys.exit(1)

if __name__ == "__main__":
    main()
