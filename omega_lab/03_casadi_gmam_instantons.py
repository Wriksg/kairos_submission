"""
KAIROS-Omega Pillar 2B (Phase 1 Validation) — Whitened z-scaled CasADi + IPOPT gMAM
Optimizes in noise-whitened coordinates z_i = theta_i / sigma_i (a = I) with max_iter=500
and cold-started straight-line init (no cross-dekad dependency).
Tests MH_LAT_06 (Latur) & MH_BID_03 (Beed) on 2015 d10..d30 vs 2013 baseline.
Does NOT scale to 76 Talukas or touch rust_core/kairos_physics/src/instanton.rs yet.
"""
import importlib.util
import json
import time

import numpy as np
import pandas as pd
import casadi as ca

spec_u = importlib.util.spec_from_file_location("ude_real", "omega_lab/01_jax_fractional_ude_real.py")
ude = importlib.util.module_from_spec(spec_u); spec_u.loader.exec_module(ude)

TARGET_TIDS = ["MH_LAT_06", "MH_BID_03"]
M_NODES = 25
Z1, Z2, DZ_M, THETA_S = 70.0, 210.0, 0.14, 0.55
T_REF = 25.0


def ca_softplus(z, eps=1e-2):
    return 0.5 * (z + ca.sqrt(z * z + eps * eps))


def ca_soft_clamp(x, lo, hi, frac=0.05):
    eps = max(frac * (hi - lo), 1e-4)
    x_lo = lo + ca_softplus(x - lo, eps)
    return hi - ca_softplus(hi - x_lo, eps)


def ca_brooks_corey_k(th, k_s, b):
    se = ca_soft_clamp(th / THETA_S, 0.02, 0.99, frac=0.02)
    return k_s * ca.power(se, 2.0 * b + 3.0)


def build_drift_fn(p, u_force, law):
    theta_wp, theta_fc, k_s, b, lam, _alpha, k_et = (
        p["theta_wp"], p["theta_fc"], p["K_s"], p["b"], p["lambda_vpd"], p["alpha"], p["k_et"]
    )
    inv_fc_wp = 1.0 / max(theta_fc - theta_wp, 0.05)
    rain_t, pet_t, t_t, vpd_t, vci_t = u_force
    pet_base = k_et * pet_t
    vci_01 = float(np.clip(vci_t / 100.0, 0.0, 1.0))

    st = law["stlsq_best"]
    sc = law["soft_clamp_spec"]
    ib = sc["input_bounds_2002_2013"]
    ob = sc["output_bounds_p005_p995"]
    intercept = float(st["intercept_raw"])
    coefs = st["coef_raw"]

    def drift(th1, th2):
        f_es = ca_soft_clamp((th1 - theta_wp) * inv_fc_wp, 0.0, 1.0, frac=0.05)
        f_tr = ca_soft_clamp((th2 - theta_wp) * inv_fc_wp, 0.0, 1.0, frac=0.05)
        f_vci = 0.30 + 0.70 * vci_01

        ef_est = ca_soft_clamp(0.35 * f_es + 0.65 * f_tr * f_vci, 0.0, 1.0, frac=0.05)
        vpd_eff = vpd_t + lam * (1.0 - ef_est) * ca_softplus(t_t - T_REF, 0.25)
        pet_eff = pet_base * (1.0 + 0.12 * ca_softplus(vpd_eff - vpd_t, 0.05) / (vpd_t + 0.5))

        e_s = 0.35 * pet_eff * f_es
        t_r = 0.65 * pet_eff * f_tr * f_vci
        k1 = ca_brooks_corey_k(th1, k_s, b)
        k2 = ca_brooks_corey_k(th2, k_s, b)
        q12 = 0.5 * (k1 + k2) * ((th1 - th2) / DZ_M + 1.0)

        b1 = (rain_t - e_s - q12) / Z1
        b2 = (q12 - t_r - k2) / Z2

        th_c = ca_soft_clamp(0.25 * th1 + 0.75 * th2, ib["theta"][0], ib["theta"][1], frac=0.05)
        vpd_c = ca_soft_clamp(vpd_t, ib["vpd"][0], ib["vpd"][1], frac=0.05)
        vci_c = ca_soft_clamp(vci_01, ib["vci"][0], ib["vci"][1], frac=0.05)
        rn_c = ca_soft_clamp(rain_t / 100.0, ib["rain_norm"][0], ib["rain_norm"][1], frac=0.05)
        one_m_ef = 1.0 - ef_est

        r_raw = (
            intercept
            + coefs.get("theta", 0.0) * th_c
            + coefs.get("vpd", 0.0) * vpd_c
            + coefs.get("vci", 0.0) * vci_c
            + coefs.get("theta_pow_neg_b", 0.0) * ca.power(ca_soft_clamp(th_c, 0.05, 0.60, frac=0.05), -b)
            + coefs.get("vpd_x_1m_ef", 0.0) * vpd_c * one_m_ef
            + coefs.get("theta_x_vpd", 0.0) * th_c * vpd_c
            + coefs.get("rain_norm", 0.0) * rn_c
        )
        r_safe = ca_soft_clamp(r_raw, ob[0], ob[1], frac=0.05)
        return b1 + 0.25 * r_safe, b2 + 0.75 * r_safe

    return drift


def solve_gmam_dekad(sm0, theta_col, p, u_force, law, sigma1, sigma2, m_nodes=M_NODES, skip_shortcut=False):
    """
    Whitened z-scaled gMAM (z1 = theta1/sigma1, z2 = theta2/sigma2 -> a = I).
    Cold-started straight line, max_iter=500. Returns exact unscaled action V_j.
    """
    if (not skip_shortcut) and sm0 <= theta_col:
        path = np.full((2, m_nodes), sm0)
        return {"V": 0.0, "status": "ALREADY_COLLAPSED", "iters": 0, "success": True, "path": path}

    drift = build_drift_fn(p, u_force, law)
    opti = ca.Opti()
    Z = opti.variable(2, m_nodes)
    th1 = sigma1 * Z[0, :]
    th2 = sigma2 * Z[1, :]

    opti.subject_to(opti.bounded(0.05 / sigma1, Z[0, :], 0.55 / sigma1))
    opti.subject_to(opti.bounded(0.05 / sigma2, Z[1, :], 0.55 / sigma2))
    opti.subject_to(Z[0, 0] == float(sm0 / sigma1))
    opti.subject_to(Z[1, 0] == float(sm0 / sigma2))
    opti.subject_to(0.25 * th1[-1] + 0.75 * th2[-1] <= float(theta_col))

    action = 0.0
    seg_lens = []
    for k in range(m_nodes - 1):
        dz1 = Z[0, k + 1] - Z[0, k]
        dz2 = Z[1, k + 1] - Z[1, k]
        m1 = 0.5 * (th1[k] + th1[k + 1])
        m2 = 0.5 * (th2[k] + th2[k + 1])
        b1, b2 = drift(m1, m2)
        bz1, bz2 = b1 / sigma1, b2 / sigma2

        d_norm = ca.sqrt(dz1 * dz1 + dz2 * dz2 + 1e-6)
        b_norm = ca.sqrt(bz1 * bz1 + bz2 * bz2 + 1e-6)
        dot_db = dz1 * bz1 + dz2 * bz2
        action = action + (d_norm * b_norm - dot_db)
        seg_lens.append(d_norm)

    mean_len = sum(seg_lens) / len(seg_lens)
    spacing_reg = 1e-2 * sum((sl - mean_len) ** 2 for sl in seg_lens)
    opti.minimize((1.0 / 50.0) * (action + spacing_reg))

    end_pt = min(sm0, theta_col)
    init_line = np.linspace(sm0, end_pt, m_nodes)
    opti.set_initial(Z[0, :], init_line / sigma1)
    opti.set_initial(Z[1, :], init_line / sigma2)

    opti.solver("ipopt", {
        "print_time": 0,
        "ipopt.print_level": 0,
        "ipopt.sb": "yes",
        "ipopt.max_iter": 500,
        "ipopt.tol": 1e-6,
        "ipopt.acceptable_tol": 1e-4,
    })

    try:
        sol = opti.solve()
        st = sol.stats()
        v_raw = float(sol.value(action))
        path = np.vstack([np.asarray(sol.value(th1)).reshape(-1), np.asarray(sol.value(th2)).reshape(-1)])
        return {
            "V": max(0.0, v_raw),
            "status": str(st.get("return_status", "UNKNOWN")),
            "iters": int(st.get("iter_count", -1)),
            "success": bool(st.get("success", False)),
            "path": path,
        }
    except RuntimeError as e:
        st = opti.debug.stats()
        try:
            v_dbg = float(opti.debug.value(action))
        except Exception:
            v_dbg = float("nan")
        return {
            "V": v_dbg,
            "status": f"ERR:{st.get('return_status', type(e).__name__)}",
            "iters": int(st.get("iter_count", -1)),
            "success": False,
            "path": None,
        }


def main():
    t0 = time.perf_counter()
    with open("data/physics/taluka_soil_params_76_real.json", "r", encoding="utf-8") as f:
        p_all = json.load(f)["talukas"]
    with open("data/physics/discovered_symbolic_law.json", "r", encoding="utf-8") as f:
        law = json.load(f)

    df = pd.read_parquet("data/real/kairos_raw_dekadal.parquet").sort_values(["taluka_id", "year", "dekad_of_year"]).reset_index(drop=True)
    df["vpd_bg"] = np.maximum(0.0, ude._es_np(df["tmean_c"].to_numpy()) - ude._es_np(df["td_c"].to_numpy()))
    df["ndvi_fill"] = df.groupby("taluka_id")["ndvi_cropland"].ffill(limit=2)
    b02_13 = df[(df["year"] >= 2002) & (df["year"] <= 2013)]
    for nm, agg in [("nd_min", "min"), ("nd_max", "max"), ("nd_med", "median")]:
        df = df.merge(b02_13.groupby(["taluka_id", "dekad_of_year"])["ndvi_fill"].agg(agg).rename(nm),
                      on=["taluka_id", "dekad_of_year"], how="left")
    df["ndvi_fill"] = df["ndvi_fill"].fillna(df["nd_med"]).fillna(0.40)
    span = (df["nd_max"] - df["nd_min"]).replace(0.0, 1.0).fillna(1.0)
    df["vci_causal"] = np.clip(100.0 * (df["ndvi_fill"] - df["nd_min"].fillna(0.15)) / span, 0.0, 100.0)

    b81_13 = df[(df["year"] >= 1981) & (df["year"] <= 2013)]
    sm_mu = b81_13.groupby(["taluka_id", "dekad_of_year"])["sm_rz_m3m3"].mean()
    sm_sig = b81_13.groupby(["taluka_id", "dekad_of_year"])["sm_rz_m3m3"].std().clip(lower=0.01)

    sigma2 = float(law["soft_clamp_spec"]["train_rmse_clamped"])
    sigma1 = 1.5 * sigma2
    print(f"gMAM z-scaled config: M={M_NODES} | max_iter=500 | sigma1={sigma1:.5f} sigma2={sigma2:.5f} | CasADi={ca.__version__}")

    for tid in TARGET_TIDS:
        p = p_all[tid]
        sub15 = df[(df["taluka_id"] == tid) & (df["year"] == 2015) & (df["dekad_of_year"] >= 10) & (df["dekad_of_year"] <= 30)].sort_values("dekad_of_year")
        sub13 = df[(df["taluka_id"] == tid) & (df["year"] == 2013) & (df["dekad_of_year"] >= 10) & (df["dekad_of_year"] <= 30)].sort_values("dekad_of_year").set_index("dekad_of_year")
        tname, dname = sub15["taluka_name"].iloc[0], sub15["district_name"].iloc[0]

        print(f"\n==================== {tid} ({tname}, {dname}) — 2015 d10..d30 vs 2013 ====================")
        print(f"{'dek':>3s} | {'mo':>2s} | {'sm_obs':>6s} | {'th_col':>6s} | {'SMA_z':>6s} | {'rain':>5s} | {'pet':>5s} | {'V_2015':>7s} | {'V_2013':>7s} | {'it':>3s} | status (2015)")
        print("-" * 102)

        rows = []
        for _, row in sub15.iterrows():
            d = int(row["dekad_of_year"])
            mu, sg = float(sm_mu.loc[(tid, d)]), float(sm_sig.loc[(tid, d)])
            th_col = max(0.06, mu - 1.5 * sg)

            sm15 = float(row["sm_rz_m3m3"])
            sma15 = (sm15 - mu) / sg
            uf15 = (float(row["rain_mm"]), float(row["pet_mm"]), float(row["tmean_c"]), float(row["vpd_bg"]), float(row["vci_causal"]))
            r15 = solve_gmam_dekad(sm15, th_col, p, uf15, law, sigma1, sigma2)

            row13 = sub13.loc[d]
            sm13 = float(row13["sm_rz_m3m3"])
            uf13 = (float(row13["rain_mm"]), float(row13["pet_mm"]), float(row13["tmean_c"]), float(row13["vpd_bg"]), float(row13["vci_causal"]))
            r13 = solve_gmam_dekad(sm13, th_col, p, uf13, law, sigma1, sigma2)

            print(f"{d:3d} | {int(row['month']):2d} | {sm15:6.3f} | {th_col:6.3f} | {sma15:+6.2f} | {uf15[0]:5.1f} | {uf15[1]:5.1f} | {r15['V']:7.3f} | {r13['V']:7.3f} | {r15['iters']:3d} | {r15['status']}")
            rows.append((d, sma15, r15["V"], r13["V"], r15["success"], r15["status"], sm15, th_col, uf15))

        n_ok = sum(1 for r in rows if r[4])
        first_m10 = next((r[0] for r in rows if r[1] <= -1.0), None)
        first_m15 = next((r[0] for r in rows if r[1] <= -1.5), None)
        print(f"  IPOPT success (2015): {n_ok} / {len(rows)}")
        print(f"  First SMA <= -1.0: d{first_m10} | First SMA <= -1.5: d{first_m15}")

        # Verify ALREADY_COLLAPSED directly through IPOPT (bypassing shortcut)
        collapsed = [r for r in rows if r[6] <= r[7]]
        if collapsed:
            print(f"  Direct IPOPT check bypassing ALREADY_COLLAPSED shortcut ({len(collapsed)} dekads):")
            for r in collapsed:
                chk = solve_gmam_dekad(r[6], r[7], p, r[8], law, sigma1, sigma2, skip_shortcut=True)
                print(f"    d{r[0]} (sm0={r[6]:.3f} <= th_col={r[7]:.3f}): V={chk['V']:.6f} | iters={chk['iters']} | {chk['status']}")

    print(f"\nDone in {time.perf_counter() - t0:.2f}s (no files modified except 03_casadi_gmam_instantons.py).")


if __name__ == "__main__":
    main()
