"""
Read-only convergence diagnostic for Pillar 2B gMAM (CasADi + IPOPT).
Tests: (a) cold max_iter=250, (b) cold max_iter=1000, (c) warm-start max_iter=1000,
(d) noise-scaled coordinates z = theta/sigma (max_iter=500), printing exact IPOPT
inf_pr / inf_du / objective / scaling magnitudes. Does NOT modify any project file.
"""
import importlib.util
import json
import os
import gc
import re
import uuid

import numpy as np
import pandas as pd
import casadi as ca

spec_u = importlib.util.spec_from_file_location("ude_real", "omega_lab/01_jax_fractional_ude_real.py")
ude = importlib.util.module_from_spec(spec_u); spec_u.loader.exec_module(ude)
spec_g = importlib.util.spec_from_file_location("gmam", "omega_lab/03_casadi_gmam_instantons.py")
gm = importlib.util.module_from_spec(spec_g); spec_g.loader.exec_module(gm)

LOG_FILE = "_tmp_ipopt_diag.log"


def parse_ipopt_log(path):
    txt = open(path, "r", encoding="utf-8", errors="ignore").read() if os.path.exists(path) else ""
    inf_pr = re.findall(r"Constraint violation\.*:\s*([0-9.eE+-]+)", txt)
    inf_du = re.findall(r"Dual infeasibility\.*:\s*([0-9.eE+-]+)", txt)
    obj = re.findall(r"Objective\.*:\s*([0-9.eE+-]+)", txt)
    exit_m = re.findall(r"EXIT:\s*(.*)", txt)
    return {
        "inf_pr": inf_pr[-1] if inf_pr else "n/a",
        "inf_du": inf_du[-1] if inf_du else "n/a",
        "obj": obj[-1] if obj else "n/a",
        "exit": exit_m[-1].strip() if exit_m else "n/a",
    }


def solve_variant(sm0, th_col, p, u_force, law, sigma1, sigma2, max_iter=250, init_path=None, scaled_z=False, m_nodes=25):
    log_file = f"_tmp_ipopt_{uuid.uuid4().hex[:8]}.log"
    drift = gm.build_drift_fn(p, u_force, law)
    inv_a1, inv_a2 = 1.0 / (sigma1 ** 2), 1.0 / (sigma2 ** 2)
    eps_n = 1e-10

    opti = ca.Opti()
    if not scaled_z:
        X = opti.variable(2, m_nodes)
        th1, th2 = X[0, :], X[1, :]
        opti.subject_to(opti.bounded(0.05, th1, 0.55))
        opti.subject_to(opti.bounded(0.05, th2, 0.55))
        opti.subject_to(th1[0] == float(sm0))
        opti.subject_to(th2[0] == float(sm0))
        opti.subject_to(0.25 * th1[-1] + 0.75 * th2[-1] <= float(th_col))
        if init_path is not None:
            opti.set_initial(X, init_path)
        else:
            line = np.linspace(sm0, th_col, m_nodes)
            opti.set_initial(X[0, :], line)
            opti.set_initial(X[1, :], line)
    else:
        # Whitened coordinates: z1 = th1 / sigma1, z2 = th2 / sigma2 -> a = I
        Z = opti.variable(2, m_nodes)
        th1, th2 = sigma1 * Z[0, :], sigma2 * Z[1, :]
        opti.subject_to(opti.bounded(0.05 / sigma1, Z[0, :], 0.55 / sigma1))
        opti.subject_to(opti.bounded(0.05 / sigma2, Z[1, :], 0.55 / sigma2))
        opti.subject_to(Z[0, 0] == float(sm0 / sigma1))
        opti.subject_to(Z[1, 0] == float(sm0 / sigma2))
        opti.subject_to(0.25 * th1[-1] + 0.75 * th2[-1] <= float(th_col))
        if init_path is not None:
            opti.set_initial(Z[0, :], init_path[0, :] / sigma1)
            opti.set_initial(Z[1, :], init_path[1, :] / sigma2)
        else:
            line = np.linspace(sm0, th_col, m_nodes)
            opti.set_initial(Z[0, :], line / sigma1)
            opti.set_initial(Z[1, :], line / sigma2)

    action = 0.0
    seg_lens = []
    for k in range(m_nodes - 1):
        d1 = th1[k + 1] - th1[k]
        d2 = th2[k + 1] - th2[k]
        m1 = 0.5 * (th1[k] + th1[k + 1])
        m2 = 0.5 * (th2[k] + th2[k + 1])
        b1, b2 = drift(m1, m2)
        if not scaled_z:
            d_norm = ca.sqrt(inv_a1 * d1 * d1 + inv_a2 * d2 * d2 + eps_n)
            b_norm = ca.sqrt(inv_a1 * b1 * b1 + inv_a2 * b2 * b2 + eps_n)
            dot_db = inv_a1 * d1 * b1 + inv_a2 * d2 * b2
        else:
            dz1, dz2 = d1 / sigma1, d2 / sigma2
            bz1, bz2 = b1 / sigma1, b2 / sigma2
            d_norm = ca.sqrt(dz1 * dz1 + dz2 * dz2 + 1e-6)
            b_norm = ca.sqrt(bz1 * bz1 + bz2 * bz2 + 1e-6)
            dot_db = dz1 * bz1 + dz2 * bz2
        action = action + (d_norm * b_norm - dot_db)
        seg_lens.append(d_norm)

    mean_len = sum(seg_lens) / len(seg_lens)
    spacing_reg = 1e-2 * sum((sl - mean_len) ** 2 for sl in seg_lens)
    obj_scale = 1.0 if not scaled_z else 1.0 / 50.0  # keep objective O(1)-O(10)
    opti.minimize(obj_scale * (action + spacing_reg))

    opti.solver("ipopt", {
        "print_time": 0,
        "ipopt.print_level": 0,
        "ipopt.file_print_level": 5,
        "ipopt.output_file": log_file,
        "ipopt.sb": "yes",
        "ipopt.max_iter": max_iter,
        "ipopt.tol": 1e-6,
        "ipopt.acceptable_tol": 1e-4,
    })

    try:
        sol = opti.solve()
        st = sol.stats()
        v = float(sol.value(action))
        p_out = np.asarray(sol.value(ca.vertcat(th1.T if scaled_z else X[0, :].T, th2.T if scaled_z else X[1, :].T)))
        path = np.vstack([np.asarray(sol.value(th1)).reshape(-1), np.asarray(sol.value(th2)).reshape(-1)])
        ok = bool(st.get("success", False))
        iters = int(st.get("iter_count", -1))
        status = str(st.get("return_status", "UNKNOWN"))
        del sol
    except RuntimeError:
        st = opti.debug.stats()
        v = float(opti.debug.value(action))
        path = np.vstack([np.asarray(opti.debug.value(th1)).reshape(-1), np.asarray(opti.debug.value(th2)).reshape(-1)])
        ok = False
        iters = int(st.get("iter_count", -1))
        status = str(st.get("return_status", "ERR"))

    del opti
    gc.collect()
    try:
        log = parse_ipopt_log(log_file)
    except Exception as ex:
        log = {"inf_pr": "locked", "inf_du": "locked", "obj": "locked", "exit": str(ex)}
    try:
        if os.path.exists(log_file):
            os.remove(log_file)
    except OSError:
        pass
    return {"V": v, "ok": ok, "iters": iters, "status": status, "path": path, **log}


def main():
    with open("data/physics/taluka_soil_params_76_real.json") as f:
        p_all = json.load(f)["talukas"]
    with open("data/physics/discovered_symbolic_law.json") as f:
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
    print(f"SCALING BASELINE: state theta in [0.05, 0.55] | sigma1={sigma1:.5f} (1/sigma1^2={1/sigma1**2:.1f}) | sigma2={sigma2:.5f} (1/sigma2^2={1/sigma2**2:.1f})")
    print(f"State-vs-metric ratio: ~{(1/sigma2**2)/0.3:.0f}x (with eps_n=1e-10 -> curvature near 0 up to 1e5x)\n")

    cases = [("MH_LAT_06", 17), ("MH_LAT_06", 26), ("MH_BID_03", 26)]
    for tid, d in cases:
        p = p_all[tid]
        row_prev = df[(df["taluka_id"] == tid) & (df["year"] == 2015) & (df["dekad_of_year"] == d - 1)].iloc[0]
        row = df[(df["taluka_id"] == tid) & (df["year"] == 2015) & (df["dekad_of_year"] == d)].iloc[0]
        mu, sg = float(sm_mu.loc[(tid, d)]), float(sm_sig.loc[(tid, d)])
        mu_p, sg_p = float(sm_mu.loc[(tid, d - 1)]), float(sm_sig.loc[(tid, d - 1)])
        sm0, th_col = float(row["sm_rz_m3m3"]), max(0.06, mu - 1.5 * sg)
        sm0_p, th_col_p = float(row_prev["sm_rz_m3m3"]), max(0.06, mu_p - 1.5 * sg_p)
        uf = (float(row["rain_mm"]), float(row["pet_mm"]), float(row["tmean_c"]), float(row["vpd_bg"]), float(row["vci_causal"]))
        uf_p = (float(row_prev["rain_mm"]), float(row_prev["pet_mm"]), float(row_prev["tmean_c"]), float(row_prev["vpd_bg"]), float(row_prev["vci_causal"]))

        # Print drift magnitudes at initial/mid/final points
        dr = gm.build_drift_fn(p, uf, law)
        pts = [(sm0, sm0), (0.5*(sm0+th_col), 0.5*(sm0+th_col)), (th_col, th_col)]
        dr_vals = [(float(dr(a, b)[0]), float(dr(a, b)[1])) for a, b in pts]
        print(f"=== {tid} 2015-d{d} (rain={uf[0]:.1f}, pet={uf[1]:.1f}, sm0={sm0:.3f}, th_col={th_col:.3f}) ===")
        print(f"  Drift b=(b1,b2) @ start/mid/end: {[(round(x,3), round(y,3)) for x,y in dr_vals]}  (compare dtheta/node ~ {(th_col-sm0)/24:.4f})")

        # Previous dekad solve for warm-start test
        r_prev = solve_variant(sm0_p, th_col_p, p, uf_p, law, sigma1, sigma2, max_iter=500, scaled_z=True)

        for label, kw in [
            ("cold max_iter=250 ", dict(max_iter=250, init_path=None, scaled_z=False)),
            ("cold max_iter=1000", dict(max_iter=1000, init_path=None, scaled_z=False)),
            ("warm max_iter=1000", dict(max_iter=1000, init_path=r_prev["path"], scaled_z=False)),
            ("z-scaled cold 500 ", dict(max_iter=500, init_path=None, scaled_z=True)),
        ]:
            r = solve_variant(sm0, th_col, p, uf, law, sigma1, sigma2, **kw)
            print(f"  [{label}] ok={str(r['ok']):5s} | it={r['iters']:4d} | V={r['V']:8.3f} | inf_pr={r['inf_pr']} | inf_du={r['inf_du']} | {r['status']}")
        print()


if __name__ == "__main__":
    main()
