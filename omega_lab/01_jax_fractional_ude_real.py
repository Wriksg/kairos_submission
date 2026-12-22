"""
KAIROS-Omega Pillar 2A — Hierarchical Multiple-Shooting Calibration on REAL Marathwada Data
Calibrates 2-layer Brooks-Corey + sensible-heat VPD feedback + Caputo L1 (M=18) SDE
strictly on 2002-2013, validates on unseen 2014-2016 (2017-2023 strictly blind).
Exports frozen parameters to data/physics/taluka_soil_params_76_real.json.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp
from jax.scipy.special import gammaln
import diffrax
import optimistix as optx

Z1 = 70.0         # Topsoil 0-7 cm (mm)
Z2 = 210.0        # Root-zone 7-28 cm (mm)
DZ_M = 0.14       # Midpoint distance (m)
THETA_S = 0.55    # Deccan basalt porosity ceiling (real sm_rz max = 0.490)
THETA_MIN = 0.05
T_REF = 25.0
MEM_WIN = 18      # Caputo L1 memory length (dekads = 6 months)
WIN_LEN = 18      # Multiple-shooting horizon (dekads = 6 months)
STRIDE_TRAIN = 6
STRIDE_STAGE1 = 18
STRIDE_VAL = 3
PARAM_NAMES = ["theta_wp", "theta_fc", "K_s", "b", "lambda_vpd", "alpha", "k_et"]
PRIOR_REG = 0.02  # Empirical-Bayes L2 shrinkage strength on delta_j


def _es_np(t_c):
    return 0.6108 * np.exp((17.27 * t_c) / (t_c + 237.3))


def _soft_relu(x, beta=4.0):
    return jax.nn.softplus(beta * x) / beta


def _soft_clamp(x, lo, hi, beta=45.0):
    x_lo = lo + jax.nn.softplus(beta * (x - lo)) / beta
    return hi - jax.nn.softplus(beta * (hi - x_lo)) / beta


def _unpack_params(u):
    """Smooth bounded mapping R^7 -> (theta_wp, theta_fc, K_s, b, lambda_vpd, alpha, k_et)."""
    s = jax.nn.sigmoid(u)
    theta_wp = 0.06 + 0.16 * s[0]                                        # [0.06, 0.22]
    gap = 0.10 + 0.26 * s[1]                                             # [0.10, 0.36]
    theta_fc = jnp.minimum(theta_wp + gap, THETA_S - 0.02)               # [0.16, 0.53]
    k_s = jnp.exp(jnp.log(0.2) + (jnp.log(80.0) - jnp.log(0.2)) * s[2])  # [0.2, 80.0] mm/dekad
    b = 0.5 + 9.5 * s[3]                                                 # [0.5, 10.0]
    lam = 0.8 * s[4]                                                     # [0.0, 0.8]
    alpha = 0.35 + 0.645 * s[5]                                          # [0.35, 0.995]
    k_et = 0.05 + 0.95 * s[6]                                            # [0.05, 1.00]
    return theta_wp, theta_fc, k_s, b, lam, alpha, k_et


def _brooks_corey_k(theta, k_s, b):
    se = _soft_clamp(theta / THETA_S, 0.02, 0.99, beta=50.0)
    return k_s * jnp.power(se, 2.0 * b + 3.0)


def _simulate_window(u, rain, pet, tmean, vpd_bg, vci, sm0, dth2_hist0):
    """Simulate one WIN_LEN-dekad window initialized at observed sm0 + observed Caputo history."""
    theta_wp, theta_fc, k_s, b, lam, alpha, k_et = _unpack_params(u)
    inv_fc_wp = 1.0 / jnp.maximum(theta_fc - theta_wp, 0.05)
    gamma_2_alpha = jnp.exp(gammaln(2.0 - alpha))
    ks = jnp.arange(1, MEM_WIN, dtype=jnp.float32)
    bk = jnp.power(ks + 1.0, 1.0 - alpha) - jnp.power(ks, 1.0 - alpha)

    def rhs_theta1(_t, th1, args):
        th2_prev, p_t, pet_eff = args
        f_es = _soft_clamp((th1 - theta_wp) * inv_fc_wp, 0.0, 1.0, beta=20.0)
        e_s = 0.35 * pet_eff * f_es
        k_eff = 0.5 * (_brooks_corey_k(th1, k_s, b) + _brooks_corey_k(th2_prev, k_s, b))
        q12 = k_eff * ((th1 - th2_prev) / DZ_M + 1.0)
        return (p_t - e_s - q12) / Z1

    term = diffrax.ODETerm(rhs_theta1)
    solver = diffrax.Heun()
    ctrl = diffrax.ConstantStepSize()
    adj = diffrax.DirectAdjoint()

    def step_fn(carry, inp):
        th1_prev, th2_prev, ef_prev, dth2_hist = carry
        p_t, pet_t, t_t, vpd_t, vci_t = inp

        pet_base = k_et * pet_t
        vpd_eff = vpd_t + lam * (1.0 - ef_prev) * _soft_relu(t_t - T_REF)
        pet_eff = pet_base * (1.0 + 0.12 * _soft_relu(vpd_eff - vpd_t) / (vpd_t + 0.5))

        sol1 = diffrax.diffeqsolve(
            term, solver, t0=0.0, t1=1.0, dt0=0.5, y0=th1_prev,
            args=(th2_prev, p_t, pet_eff),
            stepsize_controller=ctrl, adjoint=adj, max_steps=4, throw=False,
        )
        th1_next = _soft_clamp(sol1.ys[-1], THETA_MIN, THETA_S, beta=45.0)

        f_es = _soft_clamp((th1_prev - theta_wp) * inv_fc_wp, 0.0, 1.0, beta=20.0)
        e_s = 0.35 * pet_eff * f_es
        f_tr = _soft_clamp((th2_prev - theta_wp) * inv_fc_wp, 0.0, 1.0, beta=20.0)
        f_vci = 0.30 + 0.70 * _soft_clamp(vci_t / 100.0, 0.0, 1.0, beta=15.0)
        t_r = 0.65 * pet_eff * f_tr * f_vci

        k1 = _brooks_corey_k(th1_prev, k_s, b)
        k2 = _brooks_corey_k(th2_prev, k_s, b)
        q12 = 0.5 * (k1 + k2) * ((th1_prev - th2_prev) / DZ_M + 1.0)
        f2 = q12 - t_r - k2

        mem_sum = jnp.dot(bk, dth2_hist)
        th2_raw = th2_prev + (gamma_2_alpha / Z2) * f2 - mem_sum
        th2_next = _soft_clamp(th2_raw, THETA_MIN, THETA_S, beta=45.0)
        dth2 = th2_next - th2_prev
        dth2_hist_next = jnp.concatenate([jnp.array([dth2], dtype=jnp.float32), dth2_hist[:-1]])
        ef_next = _soft_clamp((e_s + t_r) / jnp.maximum(pet_base, 0.5), 0.0, 1.0, beta=20.0)
        sm_pred = 0.25 * th1_next + 0.75 * th2_next
        return (th1_next, th2_next, ef_next, dth2_hist_next), sm_pred

    _, preds = jax.lax.scan(
        step_fn,
        (sm0, sm0, jnp.float32(0.5), dth2_hist0),
        (rain, pet, tmean, vpd_bg, vci),
    )
    return preds


_sim_many_windows = jax.vmap(_simulate_window, in_axes=(None, 0, 0, 0, 0, 0, 0, 0))


def _build_windows(arrs, t0_indices):
    """Build strictly causal rolling windows: history <= t0, forcing & target in (t0, t0+WIN_LEN]."""
    rain, pet, tmean, vpd, vci, sm = arrs
    n_t = rain.shape[0]
    w_r, w_p, w_t, w_v, w_c, w_y, w_s0, w_h = [], [], [], [], [], [], [], []
    for t0 in t0_indices:
        s, e = t0 + 1, t0 + 1 + WIN_LEN
        w_r.append(rain[:, s:e])
        w_p.append(pet[:, s:e])
        w_t.append(tmean[:, s:e])
        w_v.append(vpd[:, s:e])
        w_c.append(vci[:, s:e])
        w_y.append(sm[:, s:e])
        w_s0.append(sm[:, t0])
        # Causal diffs: index 0 is sm[t0] - sm[t0-1], index 16 is sm[t0-16] - sm[t0-17]
        diffs = np.diff(sm[:, t0 - (MEM_WIN - 1):t0 + 1], axis=1)[:, ::-1]
        w_h.append(diffs)
    return tuple(jnp.asarray(np.stack(x, axis=1), dtype=jnp.float32) for x in (w_r, w_p, w_t, w_v, w_c, w_y, w_s0, w_h))


def _prep_real_data(raw_path):
    df = pd.read_parquet(raw_path).sort_values(["taluka_id", "year", "dekad_of_year"]).reset_index(drop=True)
    df = df[(df["year"] >= 2001) & (df["year"] <= 2016)].copy()

    # Strictly causal NDVI forward-fill (<=2 dekads) + 2002-2013 dekadal median fallback
    df["ndvi_fill"] = df.groupby("taluka_id")["ndvi_cropland"].ffill(limit=2)
    base = df[(df["year"] >= 2002) & (df["year"] <= 2013)]
    ndvi_med = base.groupby(["taluka_id", "dekad_of_year"])["ndvi_fill"].median().rename("ndvi_med")
    ndvi_min = base.groupby(["taluka_id", "dekad_of_year"])["ndvi_fill"].min().rename("ndvi_min")
    ndvi_max = base.groupby(["taluka_id", "dekad_of_year"])["ndvi_fill"].max().rename("ndvi_max")
    df = df.merge(ndvi_med, on=["taluka_id", "dekad_of_year"], how="left")
    df = df.merge(ndvi_min, on=["taluka_id", "dekad_of_year"], how="left")
    df = df.merge(ndvi_max, on=["taluka_id", "dekad_of_year"], how="left")
    df["ndvi_fill"] = df["ndvi_fill"].fillna(df["ndvi_med"]).fillna(0.40)
    span = (df["ndvi_max"] - df["ndvi_min"]).replace(0.0, 1.0).fillna(1.0)
    df["vci_causal"] = np.clip(100.0 * (df["ndvi_fill"] - df["ndvi_min"].fillna(0.15)) / span, 0.0, 100.0)
    df["vpd_bg"] = np.maximum(0.0, _es_np(df["tmean_c"].to_numpy()) - _es_np(df["td_c"].to_numpy()))

    # Climatology baseline strictly from 2002-2013
    clim = base.groupby(["taluka_id", "dekad_of_year"])["sm_rz_m3m3"].mean().rename("sm_clim")
    df = df.merge(clim, on=["taluka_id", "dekad_of_year"], how="left")

    df = df.sort_values(["taluka_id", "year", "dekad_of_year"]).reset_index(drop=True)
    taluka_ids = sorted(df["taluka_id"].unique().tolist())
    districts = df.groupby("taluka_id")["district_name"].first().reindex(taluka_ids).tolist()
    n_t = len(taluka_ids)
    t_len = int(df.groupby("taluka_id").size().iloc[0])
    assert n_t == 76 and df.groupby("taluka_id").size().nunique() == 1

    mat = lambda c: df[c].to_numpy(dtype=np.float32).reshape(n_t, t_len)
    arrs = (mat("rain_mm"), mat("pet_mm"), mat("tmean_c"), mat("vpd_bg"), mat("vci_causal"), mat("sm_rz_m3m3"))
    clim_mat = mat("sm_clim")
    years_1d = df[df["taluka_id"] == taluka_ids[0]]["year"].to_numpy()

    # Window indices: 2002-2013 train, 2014-2016 unseen val (2017-2023 untouched/not even loaded)
    idx_2002 = int(np.where(years_1d == 2002)[0][0])
    idx_2014 = int(np.where(years_1d == 2014)[0][0])
    idx_end = t_len - WIN_LEN - 1

    t0_train = list(range(max(idx_2002, MEM_WIN), idx_2014 - WIN_LEN, STRIDE_TRAIN))
    t0_stage1 = list(range(max(idx_2002, MEM_WIN), idx_2014 - WIN_LEN, STRIDE_STAGE1))
    t0_val = list(range(idx_2014, idx_end + 1, STRIDE_VAL))
    return taluka_ids, districts, arrs, clim_mat, t0_train, t0_stage1, t0_val


def _eval_horizons(u_all, windows, clim_mat, t0_list):
    w_r, w_p, w_t, w_v, w_c, w_y, w_s0, w_h = windows
    preds = jax.jit(jax.vmap(lambda u, r, p, t, v, c, s0, h: _sim_many_windows(u, r, p, t, v, c, s0, h)))(
        u_all, w_r, w_p, w_t, w_v, w_c, w_s0, w_h
    )
    preds_np = np.asarray(preds)      # (76, n_win, 18)
    y_np = np.asarray(w_y)            # (76, n_win, 18)
    s0_np = np.asarray(w_s0)          # (76, n_win)
    clim_w = np.stack([clim_mat[:, t0 + 1:t0 + 1 + WIN_LEN] for t0 in t0_list], axis=1)

    metrics = {}
    for h in [1, 2, 6, 18]:
        k = h - 1
        rmse_ode = np.sqrt(np.mean((preds_np[:, :, k] - y_np[:, :, k]) ** 2, axis=1))
        rmse_pers = np.sqrt(np.mean((s0_np - y_np[:, :, k]) ** 2, axis=1))
        rmse_clim = np.sqrt(np.mean((clim_w[:, :, k] - y_np[:, :, k]) ** 2, axis=1))
        ss_pers = 1.0 - rmse_ode / np.maximum(rmse_pers, 1e-6)
        ss_clim = 1.0 - rmse_ode / np.maximum(rmse_clim, 1e-6)
        metrics[f"h{h:02d}"] = {
            "ode_rmse_med": float(np.median(rmse_ode)),
            "pers_rmse_med": float(np.median(rmse_pers)),
            "clim_rmse_med": float(np.median(rmse_clim)),
            "ss_vs_pers_med": float(np.median(ss_pers)),
            "ss_vs_clim_med": float(np.median(ss_clim)),
        }
    return metrics, np.sqrt(np.mean((preds_np - y_np) ** 2, axis=(1, 2)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-path", default="data/real/kairos_raw_dekadal.parquet")
    parser.add_argument("--out-path", default="data/physics/taluka_soil_params_76_real.json")
    args = parser.parse_args()

    t_start = time.perf_counter()
    print(f"JAX backend: {jax.default_backend()} | Loading REAL data: {args.raw_path}")
    taluka_ids, districts, arrs, clim_mat, t0_train, t0_stage1, t0_val = _prep_real_data(args.raw_path)
    win_s1 = _build_windows(arrs, t0_stage1)
    win_tr = _build_windows(arrs, t0_train)
    win_va = _build_windows(arrs, t0_val)
    print(f"Windows/Taluka -> Stage1={len(t0_stage1)} | Train(2002-2013)={len(t0_train)} | Unseen Val(2014-2016)={len(t0_val)}")

    # ---------------- STAGE 1: Shared Deccan-Basalt Basin Prior (3 multi-starts) ----------------
    def basin_resid(u, w):
        w_r, w_p, w_t, w_v, w_c, w_y, w_s0, w_h = w
        preds = jax.vmap(lambda r, p, t, v, c, s0, h: _sim_many_windows(u, r, p, t, v, c, s0, h))(
            w_r, w_p, w_t, w_v, w_c, w_s0, w_h
        )
        return (preds - w_y).reshape(-1)

    lm_s1 = optx.LevenbergMarquardt(rtol=1e-4, atol=1e-4)

    @jax.jit
    def fit_basin(u0):
        sol = optx.least_squares(basin_resid, lm_s1, u0, args=win_s1, max_steps=80, throw=False)
        rmse = jnp.sqrt(jnp.mean(basin_resid(sol.value, win_s1) ** 2))
        code = jnp.asarray(jax.tree_util.tree_leaves(sol.result)[0], dtype=jnp.int32)
        return sol.value, rmse, code

    starts = [
        jnp.array([-0.2, 0.0, -0.5, 0.0, -1.0, 0.8, -1.2], dtype=jnp.float32),
        jnp.array([0.4, -0.5, -1.2, 0.6, -0.5, 0.0, -0.8], dtype=jnp.float32),
        jnp.array([-0.8, 0.5, 0.2, -0.5, -1.5, 1.5, -1.6], dtype=jnp.float32),
    ]
    t1 = time.perf_counter()
    best = None
    print("\n=== STAGE 1: SHARED DECCAN-BASALT PRIOR (3 multi-starts, LM) ===")
    for k, u0 in enumerate(starts, 1):
        u_b, rmse_b, code_b = fit_basin(u0)
        rmse_f = float(rmse_b)
        print(f"  start {k}: rmse={rmse_f:.5f} | code={int(code_b)}")
        if best is None or rmse_f < best[1]:
            best = (u_b, rmse_f, int(code_b))
    u_basin, rmse_basin, code_basin = best
    psi_basin = np.asarray(_unpack_params(u_basin))
    print(f"  Stage 1 time: {time.perf_counter() - t1:.2f}s | Best basin RMSE={rmse_basin:.5f}")
    print("  Basin params:", {n: round(float(v), 4) for n, v in zip(PARAM_NAMES, psi_basin)})

    # ---------------- STAGE 2: Hierarchical Per-Taluka Refinement (MAP / Tikhonov LM) ----------------
    lm_s2 = optx.LevenbergMarquardt(rtol=1e-4, atol=1e-4)
    sqrt_reg = jnp.float32(np.sqrt(PRIOR_REG))
    s_basin = jax.nn.sigmoid(u_basin)

    def fit_taluka(w_r, w_p, w_t, w_v, w_c, w_y, w_s0, w_h):
        def resid(delta, _args):
            u = u_basin + delta
            preds = _sim_many_windows(u, w_r, w_p, w_t, w_v, w_c, w_s0, w_h)
            data_r = (preds - w_y).reshape(-1)
            reg_r = sqrt_reg * (jax.nn.sigmoid(u) - s_basin)  # normalized physical s-space shrinkage
            return jnp.concatenate([data_r, reg_r])

        sol = optx.least_squares(resid, lm_s2, jnp.zeros((7,), dtype=jnp.float32), args=None, max_steps=150, throw=False)
        u_opt = u_basin + sol.value
        preds = _sim_many_windows(u_opt, w_r, w_p, w_t, w_v, w_c, w_s0, w_h)
        rmse = jnp.sqrt(jnp.mean((preds - w_y) ** 2))
        conv = sol.result == optx.RESULTS.successful
        code = jnp.asarray(jax.tree_util.tree_leaves(sol.result)[0], dtype=jnp.int32)
        return u_opt, jnp.stack(_unpack_params(u_opt)), rmse, conv, code

    print("\n=== STAGE 2: HIERARCHICAL PER-TALUKA REFINEMENT (jax.vmap + Tikhonov LM) ===")
    t2 = time.perf_counter()
    u_all, params_all, rmse_tr_arr, conv_arr, code_arr = jax.jit(jax.vmap(fit_taluka))(*win_tr)
    u_all.block_until_ready()
    s2_time = time.perf_counter() - t2

    params_np = np.asarray(params_all)
    conv_np = np.asarray(conv_arr, dtype=bool)
    code_np = np.asarray(code_arr, dtype=np.int32)
    assert code_np.shape == (76,)

    # ---------------- VALIDATION ON UNSEEN 2014-2016 ----------------
    m_tr, rmse_tr = _eval_horizons(u_all, win_tr, clim_mat, t0_train)
    m_va, rmse_va = _eval_horizons(u_all, win_va, clim_mat, t0_val)

    print(f"  Stage 2 time: {s2_time:.2f}s | Converged: {int(conv_np.sum())} / 76 | codes={dict(zip(*np.unique(code_np, return_counts=True)))}")
    print(f"  Train 18d-window RMSE (2002-2013): min={rmse_tr.min():.5f} med={np.median(rmse_tr):.5f} max={rmse_tr.max():.5f}")
    print(f"  Val   18d-window RMSE (2014-2016): min={rmse_va.min():.5f} med={np.median(rmse_va):.5f} max={rmse_va.max():.5f}")

    print("\n=== HORIZON BENCHMARKS (MEDIAN ACROSS 76 TALUKAS) ===")
    for label, met in [("TRAIN 2002-2013", m_tr), ("UNSEEN VAL 2014-2016", m_va)]:
        print(f"  [{label}]")
        for hk, v in met.items():
            print(f"    {hk}: ODE={v['ode_rmse_med']:.4f} | Pers={v['pers_rmse_med']:.4f} (SS={v['ss_vs_pers_med']:+.3f}) | Clim={v['clim_rmse_med']:.4f} (SS={v['ss_vs_clim_med']:+.3f})")

    print("\n=== PARAMETER SUMMARY (76 REAL TALUKAS) ===")
    for j, nm in enumerate(PARAM_NAMES):
        col = params_np[:, j]
        print(f"  {nm:12s}: min={col.min():.4f} | median={np.median(col):.4f} | max={col.max():.4f}")

    out_talukas = {}
    flagged = []
    for i, tid in enumerate(taluka_ids):
        vals = [float(x) for x in params_np[i]]
        fl = []
        if not conv_np[i]:
            fl.append(f"non_converged(code={int(code_np[i])})")
        if abs(vals[5] - 0.35) < 3e-3:
            fl.append("alpha_near_lower")
        if abs(vals[3] - 0.5) < 2e-2:
            fl.append("b_near_lower")
        if abs(vals[5] - 0.995) < 3e-3:
            fl.append("alpha_near_upper")
        if vals[0] >= vals[1]:
            fl.append("theta_wp_ge_theta_fc")
        if fl:
            flagged.append((tid, fl))
        out_talukas[tid] = {
            **{n: round(v, 6) for n, v in zip(PARAM_NAMES, vals)},
            "theta_s": THETA_S,
            "district": districts[i],
            "train_win_rmse": round(float(rmse_tr[i]), 6),
            "val_win_rmse": round(float(rmse_va[i]), 6),
            "converged": bool(conv_np[i]),
            "result_code": int(code_np[i]),
            "flags": fl,
        }

    # District-level median check (spatial coherence)
    print("\n=== DISTRICT MEDIANS (SPATIAL COHERENCE CHECK) ===")
    p_df = pd.DataFrame(params_np, columns=PARAM_NAMES)
    p_df["district"] = districts
    p_df["val_rmse"] = rmse_va
    print(p_df.groupby("district")[["theta_wp", "theta_fc", "K_s", "b", "alpha", "k_et", "val_rmse"]].median().round(4))

    total_s = time.perf_counter() - t_start
    payload = {
        "_metadata": {
            "data_source": "real_arnab_origin_main_2aaa43d",
            "calibration_window": "2002-2013",
            "validation_window": "2014-2016 (2017-2023 strictly blind)",
            "method": "Hierarchical Empirical-Bayes Multiple-Shooting (M=18, W=18, s-space Tikhonov) + LevenbergMarquardt",
            "prior_reg": PRIOR_REG,
            "n_talukas": 76,
            "n_converged": int(conv_np.sum()),
            "n_flagged": len(flagged),
            "basin_params": {n: round(float(v), 6) for n, v in zip(PARAM_NAMES, psi_basin)},
            "metrics_train": m_tr,
            "metrics_val_2014_2016": m_va,
            "total_wall_time_s": round(total_s, 3),
        },
        "talukas": out_talukas,
    }
    Path(args.out_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nTotal wall time: {total_s:.2f}s | Flagged: {len(flagged)}/76 | Saved {args.out_path}")


if __name__ == "__main__":
    main()
