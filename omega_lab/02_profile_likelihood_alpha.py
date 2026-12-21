"""
KAIROS-Omega Diagnostic — 1D Profile-Likelihood Sweep for alpha and b (Read-Only)
Evaluates exact 18-dekad multiple-shooting RMSE bypassing sigmoid bounds.
Does NOT modify 01_jax_fractional_ude_real.py or taluka_soil_params_76_real.json.
"""
import importlib.util
import json
import time

import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.special import gammaln
import diffrax

spec = importlib.util.spec_from_file_location("ude_real", "omega_lab/01_jax_fractional_ude_real.py")
ude = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ude)

ALPHA_GRID = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.80, 0.90, 1.00]
B_GRID = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0]
NON_CONV_TARGET = ["MH_BID_05", "MH_CSN_08", "MH_HIN_03", "MH_NAN_09", "MH_PAR_05"]


def _sim_window_physical(params_7, rain, pet, tmean, vpd_bg, vci, sm0, dth2_hist0):
    """Exact same physics as 01_jax_fractional_ude_real._simulate_window, taking physical params directly."""
    theta_wp, theta_fc, k_s, b, lam, alpha, k_et = params_7
    inv_fc_wp = 1.0 / jnp.maximum(theta_fc - theta_wp, 0.05)
    gamma_2_alpha = jnp.exp(gammaln(2.0 - alpha))
    ks = jnp.arange(1, ude.MEM_WIN, dtype=jnp.float32)
    bk = jnp.power(ks + 1.0, 1.0 - alpha) - jnp.power(ks, 1.0 - alpha)

    def rhs_theta1(_t, th1, args):
        th2_prev, p_t, pet_eff = args
        f_es = ude._soft_clamp((th1 - theta_wp) * inv_fc_wp, 0.0, 1.0, beta=20.0)
        e_s = 0.35 * pet_eff * f_es
        k_eff = 0.5 * (ude._brooks_corey_k(th1, k_s, b) + ude._brooks_corey_k(th2_prev, k_s, b))
        q12 = k_eff * ((th1 - th2_prev) / ude.DZ_M + 1.0)
        return (p_t - e_s - q12) / ude.Z1

    term = diffrax.ODETerm(rhs_theta1)
    solver = diffrax.Heun()
    ctrl = diffrax.ConstantStepSize()
    adj = diffrax.DirectAdjoint()

    def step_fn(carry, inp):
        th1_prev, th2_prev, ef_prev, dth2_hist = carry
        p_t, pet_t, t_t, vpd_t, vci_t = inp

        pet_base = k_et * pet_t
        vpd_eff = vpd_t + lam * (1.0 - ef_prev) * ude._soft_relu(t_t - ude.T_REF)
        pet_eff = pet_base * (1.0 + 0.12 * ude._soft_relu(vpd_eff - vpd_t) / (vpd_t + 0.5))

        sol1 = diffrax.diffeqsolve(
            term, solver, t0=0.0, t1=1.0, dt0=0.5, y0=th1_prev,
            args=(th2_prev, p_t, pet_eff),
            stepsize_controller=ctrl, adjoint=adj, max_steps=4, throw=False,
        )
        th1_next = ude._soft_clamp(sol1.ys[-1], ude.THETA_MIN, ude.THETA_S, beta=45.0)

        f_es = ude._soft_clamp((th1_prev - theta_wp) * inv_fc_wp, 0.0, 1.0, beta=20.0)
        e_s = 0.35 * pet_eff * f_es
        f_tr = ude._soft_clamp((th2_prev - theta_wp) * inv_fc_wp, 0.0, 1.0, beta=20.0)
        f_vci = 0.30 + 0.70 * ude._soft_clamp(vci_t / 100.0, 0.0, 1.0, beta=15.0)
        t_r = 0.65 * pet_eff * f_tr * f_vci

        k1 = ude._brooks_corey_k(th1_prev, k_s, b)
        k2 = ude._brooks_corey_k(th2_prev, k_s, b)
        q12 = 0.5 * (k1 + k2) * ((th1_prev - th2_prev) / ude.DZ_M + 1.0)
        f2 = q12 - t_r - k2

        mem_sum = jnp.dot(bk, dth2_hist)
        th2_raw = th2_prev + (gamma_2_alpha / ude.Z2) * f2 - mem_sum
        th2_next = ude._soft_clamp(th2_raw, ude.THETA_MIN, ude.THETA_S, beta=45.0)
        dth2 = th2_next - th2_prev
        dth2_hist_next = jnp.concatenate([jnp.array([dth2], dtype=jnp.float32), dth2_hist[:-1]])
        ef_next = ude._soft_clamp((e_s + t_r) / jnp.maximum(pet_base, 0.5), 0.0, 1.0, beta=20.0)
        sm_pred = 0.25 * th1_next + 0.75 * th2_next
        return (th1_next, th2_next, ef_next, dth2_hist_next), sm_pred

    _, preds = jax.lax.scan(
        step_fn,
        (sm0, sm0, jnp.float32(0.5), dth2_hist0),
        (rain, pet, tmean, vpd_bg, vci),
    )
    return preds


@jax.jit
def _rmse_windows(params_7, w_r, w_p, w_t, w_v, w_c, w_y, w_s0, w_h):
    preds = jax.vmap(lambda r, p, t, v, c, s0, h: _sim_window_physical(params_7, r, p, t, v, c, s0, h))(
        w_r, w_p, w_t, w_v, w_c, w_s0, w_h
    )
    return jnp.sqrt(jnp.mean((preds - w_y) ** 2))


def _print_table(title, grid, results_dict, label_fmt="{:.2f}"):
    tids = list(results_dict.keys())
    header = f"{'val':>6s} | " + " | ".join(f"{t:>9s}" for t in tids)
    print(f"\n=== {title} ===")
    print(header)
    print("-" * len(header))
    for i, gv in enumerate(grid):
        cells = []
        for t in tids:
            vals = results_dict[t]
            mark = "*" if i == int(np.argmin(vals)) else " "
            cells.append(f"{vals[i]:.5f}{mark}")
        print(f"{label_fmt.format(gv):>6s} | " + " | ".join(f"{c:>9s}" for c in cells))
    print("-" * len(header))
    print("(* = minimum RMSE for that Taluka)")
    print("Summary per Taluka (argmin | min_RMSE | max-min range | % variation vs min):")
    for t in tids:
        vals = np.array(results_dict[t])
        i_min = int(np.argmin(vals))
        rng = float(vals.max() - vals.min())
        pct = 100.0 * rng / float(vals[i_min]) if vals[i_min] > 0 else 0.0
        print(f"  {t:10s}: argmin={label_fmt.format(grid[i_min])} | min={vals[i_min]:.5f} | max={vals.max():.5f} | range={rng:.5f} ({pct:.2f}%)")


def main():
    t0 = time.perf_counter()
    with open("data/physics/taluka_soil_params_76_real.json", "r", encoding="utf-8") as f:
        fitted = json.load(f)["talukas"]

    taluka_ids, _districts, arrs, _clim, t0_train, _t0_s1, t0_val = ude._prep_real_data("data/real/kairos_raw_dekadal.parquet")
    win_tr = ude._build_windows(arrs, t0_train)
    win_va = ude._build_windows(arrs, t0_val)

    # Pick the 5 non-converged Talukas + 2 converged contrast Talukas (Latur if present + best-RMSE converged)
    actual_non_conv = [tid for tid in NON_CONV_TARGET if tid in fitted]
    if len(actual_non_conv) < 5:
        actual_non_conv = [k for k, v in fitted.items() if not v["converged"]][:5]

    conv_candidates = sorted(
        [(v["train_win_rmse"], k) for k, v in fitted.items() if v["converged"] and k not in actual_non_conv]
    )
    contrast = []
    if "MH_LAT_06" in fitted and fitted["MH_LAT_06"]["converged"]:
        contrast.append("MH_LAT_06")
    for _rmse, k in conv_candidates:
        if k not in contrast:
            contrast.append(k)
        if len(contrast) >= 2:
            break

    selected = actual_non_conv + contrast
    print("Selected Talukas:")
    for tid in selected:
        v = fitted[tid]
        print(f"  {tid:10s} | dist={v['district']:<25s} | conv={str(v['converged']):5s} | alpha={v['alpha']:.4f} | b={v['b']:.4f} | tr_rmse={v['train_win_rmse']:.5f} | va_rmse={v['val_win_rmse']:.5f}")

    # Vectorize across grid for speed
    tid_to_i = {tid: i for i, tid in enumerate(taluka_ids)}
    alpha_tr, alpha_va = {}, {}
    b_tr, b_va = {}, {}

    for tid in selected:
        idx = tid_to_i[tid]
        p = fitted[tid]
        base = np.array([p[k] for k in ude.PARAM_NAMES], dtype=np.float32)

        w_tr_i = tuple(x[idx] for x in win_tr)
        w_va_i = tuple(x[idx] for x in win_va)

        a_tr_list, a_va_list = [], []
        for av in ALPHA_GRID:
            pv = base.copy()
            pv[5] = np.float32(av)
            pv_j = jnp.asarray(pv)
            a_tr_list.append(float(_rmse_windows(pv_j, *w_tr_i)))
            a_va_list.append(float(_rmse_windows(pv_j, *w_va_i)))
        alpha_tr[tid] = a_tr_list
        alpha_va[tid] = a_va_list

        b_tr_list, b_va_list = [], []
        for bv in B_GRID:
            pv = base.copy()
            pv[3] = np.float32(bv)
            pv_j = jnp.asarray(pv)
            b_tr_list.append(float(_rmse_windows(pv_j, *w_tr_i)))
            b_va_list.append(float(_rmse_windows(pv_j, *w_va_i)))
        b_tr[tid] = b_tr_list
        b_va[tid] = b_va_list

    _print_table("ALPHA SWEEP — TRAIN 2002-2013 (exact Stage 2 loss)", ALPHA_GRID, alpha_tr, "{:.2f}")
    _print_table("ALPHA SWEEP — UNSEEN VAL 2014-2016", ALPHA_GRID, alpha_va, "{:.2f}")
    _print_table("B SWEEP — TRAIN 2002-2013 (exact Stage 2 loss)", B_GRID, b_tr, "{:.1f}")
    _print_table("B SWEEP — UNSEEN VAL 2014-2016", B_GRID, b_va, "{:.1f}")

    print(f"\nDiagnostic complete in {time.perf_counter() - t0:.2f}s (read-only, no files modified).")


if __name__ == "__main__":
    main()
