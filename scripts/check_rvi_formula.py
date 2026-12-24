# scripts/check_rvi_formula.py
def rvi_from_db(vv_db, vh_db):
    vv_lin = 10 ** (vv_db / 10)
    vh_lin = 10 ** (vh_db / 10)
    return 4 * vh_lin / (vv_lin + vh_lin)

# typical cropland backscatter values
test_cases = [
    (-12, -18),   # dry-ish cropland
    (-10, -16),
    (-8, -14),
    (-15, -22),
]

for vv, vh in test_cases:
    rvi = rvi_from_db(vv, vh)
    print(f"VV={vv} dB, VH={vh} dB -> RVI={rvi:.4f}")