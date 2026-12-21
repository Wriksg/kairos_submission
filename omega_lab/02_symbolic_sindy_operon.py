"""
KAIROS-Omega Pillar 2A — Symbolic Residual Discovery (PySINDy STLSQ + PyOperon)
Strictly loads finalized data/physics/taluka_soil_params_76_real.json (never _prefix).
Computes 1-dekad physics residuals strictly on 2002-2013 (train) and 2014-2016 (unseen val).
2017-2023 remains strictly blind. Exports data/physics/discovered_symbolic_law.json.
"""
import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp
from jax.scipy.special import gammaln
import diffrax
import pysindy as ps

spec = importlib.util.spec_from_file_location("ude_real", "omega_lab/01_jax_fractional_ude_real.py")
ude = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ude)

BASIS_NAMES = [
    "theta",
    "vpd",
    "vci",
    "theta_pow_neg_b",
    "vpd_x_1m_ef",
    "theta_x_vpd",
    "t_excess_x_1m_ef",
    "rain_norm",
    "pet_norm",
    "wb_norm",
]
STLSQ_THRESHOLDS = [1e-4, 5e-4, 1e-3, 2e-3, 5e-3]


def _one_step_phys(params_7, p_t, pet_t, t_t, vpd_t, vci_t, sm0, dth2_hist0):
    """Exact 1-dekad forward step matching 01_jax_fractional_ude_real._simulate_window."""
    theta_wp, theta_fc, k_s, b, lam, alpha, k_et = params_7
    inv_fc_wp = 1.0 / jnp.maximum(theta_fc - theta_wp, 0.05)
    gamma_2_alpha = jnp.exp(gammaln(2.0 - alpha))
    ks = jnp.arange(1, ude.MEM_WIN, dtype=jnp.float32)
    bk = jnp.power(ks + 1.0, 1.0 - alpha) - jnp.power(ks, 1.0 - alpha)

    def rhs_theta1(_t, th1, args):
        th2_prev, p_v, pet_eff = args
        f_es = ude._soft_clamp((th1 - theta_wp) * inv_fc_wp, 0.0, 1.0, beta=20.0)
        e_s = 0.35 * pet_eff * f_es
        k_eff = 0.5 * (ude._brooks_corey_k(th1, k_s, b) + ude._brooks_corey_k(th2_prev, k_s, b))
        q12 = k_eff * ((th1 - th2_prev) / ude.DZ_M + 1.0)
        return (p_v - e_s - q12) / ude.Z1

    term = diffrax.ODETerm(rhs_theta1)
    solver = diffrax.Heun()
    ctrl = diffrax.ConstantStepSize()
    adj = diffrax.DirectAdjoint()

    pet_base = k_et * pet_t
    f_es0 = ude._soft_clamp((sm0 - theta_wp) * inv_fc_wp, 0.0, 1.0, beta=20.0)
    f_tr0 = f_es0
    f_vci0 = 0.30 + 0.70 * ude._soft_clamp(vci_t / 100.0, 0.0, 1.0, beta=15.0)
    ef_prev = ude._soft_clamp((0.35 * f_es0 + 0.65 * f_tr0 * f_vci0), 0.0, 1.0, beta=20.0)

    vpd_eff = vpd_t + lam * (1.0 - ef_prev) * ude._soft_relu(t_t - ude.T_REF)
    pet_eff = pet_base * (1.0 + 0.12 * ude._soft_relu(vpd_eff - vpd_t) / (vpd_t + 0.5))

    sol1 = diffrax.diffeqsolve(
        term, solver, t0=0.0, t1=1.0, dt0=0.5, y0=sm0,
        args=(sm0, p_t, pet_eff),
        stepsize_controller=ctrl, adjoint=adj, max_steps=4, throw=False,
    )
    th1_next = ude._soft_clamp(sol1.ys[-1], ude.THETA_MIN, ude.THETA_S, beta=45.0)

    e_s = 0.35 * pet_eff * f_es0
    t_r = 0.65 * pet_eff * f_tr0 * f_vci0
    k2 = ude._brooks_corey_k(sm0, k_s, b)
    q12 = k2 * 1.0  # th1_prev == th2_prev == sm0
    f2 = q12 - t_r - k2

    mem_sum = jnp.dot(bk, dth2_hist0)
    th2_raw = sm0 + (gamma_2_alpha / ude.Z2) * f2 - mem_sum
    th2_next = ude._soft_clamp(th2_raw, ude.THETA_MIN, ude.THETA_S, beta=45.0)
    ef_out = ude._soft_clamp((e_s + t_r) / jnp.maximum(pet_base, 0.5), 0.0, 1.0, beta=20.0)
    sm_pred = 0.25 * th1_next + 0.75 * th2_next
    return sm_pred, ef_out


_one_step_all_times = jax.vmap(_one_step_phys, in_axes=(None, 0, 0, 0, 0, 0, 0, 0))
_one_step_batch = jax.jit(jax.vmap(_one_step_all_times, in_axes=(0, 0, 0, 0, 0, 0, 0, 0)))


def _build_step_tensors(arrs, t_indices):
    rain, pet, tmean, vpd, vci, sm = arrs
    p_l, pet_l, t_l, v_l, c_l, s0_l, y_l, h_l = [], [], [], [], [], [], [], []
    for t in t_indices:
        p_l.append(rain[:, t])
        pet_l.append(pet[:, t])
        t_l.append(tmean[:, t])
        v_l.append(vpd[:, t])
        c_l.append(vci[:, t])
        s0_l.append(sm[:, t - 1])
        y_l.append(sm[:, t])
        diffs = np.diff(sm[:, t - ude.MEM_WIN:t], axis=1)[:, ::-1]  # len = MEM_WIN-1 = 17
        h_l.append(diffs)
    return tuple(jnp.asarray(np.stack(x, axis=1), dtype=jnp.float32) for x in (p_l, pet_l, t_l, v_l, c_l, s0_l, y_l, h_l))


def _assemble_basis(p_t, pet_t, t_t, vpd_t, vci_t, th_prev, ef_t, b_mat):
    th = np.clip(th_prev, 0.05, 0.60)
    vci_01 = np.clip(vci_t / 100.0, 0.0, 1.0)
    t_exc = np.maximum(0.0, t_t - ude.T_REF)
    rain_n = p_t / 100.0
    pet_n = pet_t / 100.0
    wb_n = (p_t - pet_t) / 100.0
    return np.stack([
        th,
        vpd_t,
        vci_01,
        np.power(th, -b_mat),
        vpd_t * (1.0 - ef_t),
        th * vpd_t,
        t_exc * (1.0 - ef_t),
        rain_n,
        pet_n,
        wb_n,
    ], axis=-1)


def _rmse(y, yhat):
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def _r2(y, yhat):
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--params-path", default="data/physics/taluka_soil_params_76_real.json")
    parser.add_argument("--raw-path", default="data/real/kairos_raw_dekadal.parquet")
    parser.add_argument("--out-path", default="data/physics/discovered_symbolic_law.json")
    args = parser.parse_args()

    assert "_prefix" not in args.params_path, f"Refusing to load backup params: {args.params_path}"
    t_start = time.perf_counter()

    with open(args.params_path, "r", encoding="utf-8") as f:
        p_json = json.load(f)
    meta = p_json["_metadata"]
    fitted = p_json["talukas"]
    print(f"Loaded FINAL params: {args.params_path}")
    print(f"  method={meta.get('method')} | n_converged={meta.get('n_converged')}/76 | total_wall={meta.get('total_wall_time_s')}s")
    print(f"  basin_params={meta.get('basin_params')}")

    # Load exact same real 2001-2016 data (2017-2023 strictly blind)
    taluka_ids, districts, arrs, _clim, _t0_tr, _t0_s1, _t0_va = ude._prep_real_data(args.raw_path)
    df_meta = pd.read_parquet(args.raw_path)
    years_1d = df_meta[(df_meta["taluka_id"] == taluka_ids[0]) & (df_meta["year"] >= 2001) & (df_meta["year"] <= 2016)].sort_values(["year", "dekad_of_year"])
    yr_arr = years_1d["year"].to_numpy()
    dk_arr = years_1d["dekad_of_year"].to_numpy()

    idx_2002 = int(np.where(yr_arr == 2002)[0][0])
    idx_2014 = int(np.where(yr_arr == 2014)[0][0])
    t_tr = list(range(max(idx_2002, ude.MEM_WIN), idx_2014))
    t_va = list(range(idx_2014, len(yr_arr)))

    params_mat = jnp.asarray([[fitted[tid][k] for k in ude.PARAM_NAMES] for tid in taluka_ids], dtype=jnp.float32)
    b_vec = np.asarray(params_mat[:, 3])[:, None]

    # Compute exact 1-dekad physics residuals on 2002-2013 (train) and 2014-2016 (unseen val)
    tr_t = _build_step_tensors(arrs, t_tr)
    va_t = _build_step_tensors(arrs, t_va)
    pred_tr, ef_tr = _one_step_batch(params_mat, tr_t[0], tr_t[1], tr_t[2], tr_t[3], tr_t[4], tr_t[5], tr_t[7])
    pred_va, ef_va = _one_step_batch(params_mat, va_t[0], va_t[1], va_t[2], va_t[3], va_t[4], va_t[5], va_t[7])

    r_tr_2d = np.asarray(tr_t[6] - pred_tr)
    r_va_2d = np.asarray(va_t[6] - pred_va)
    r_tr = r_tr_2d.reshape(-1)
    r_va = r_va_2d.reshape(-1)

    Theta_tr_3d = _assemble_basis(
        np.asarray(tr_t[0]), np.asarray(tr_t[1]), np.asarray(tr_t[2]),
        np.asarray(tr_t[3]), np.asarray(tr_t[4]), np.asarray(tr_t[5]),
        np.asarray(ef_tr), np.broadcast_to(b_vec, (76, len(t_tr))),
    )
    Theta_va_3d = _assemble_basis(
        np.asarray(va_t[0]), np.asarray(va_t[1]), np.asarray(va_t[2]),
        np.asarray(va_t[3]), np.asarray(va_t[4]), np.asarray(va_t[5]),
        np.asarray(ef_va), np.broadcast_to(b_vec, (76, len(t_va))),
    )
    X_tr = Theta_tr_3d.reshape(-1, len(BASIS_NAMES))
    X_va = Theta_va_3d.reshape(-1, len(BASIS_NAMES))

    base_rmse_tr = _rmse(r_tr, np.zeros_like(r_tr))
    base_rmse_va = _rmse(r_va, np.zeros_like(r_va))
    dk_tr = dk_arr[t_tr]
    monsoon_mask = (dk_tr >= 16) & (dk_tr <= 27)
    print(f"\n=== RESIDUAL BASELINE (observed - UDE-predicted, 1-dekad step) ===")
    print(f"  Train (2002-2013, n={len(r_tr)}): mean={r_tr.mean():+.6f} | std={r_tr.std():.6f} | RMSE={base_rmse_tr:.6f}")
    print(f"    monsoon (d16-27): mean={r_tr_2d[:, monsoon_mask].mean():+.6f} | std={r_tr_2d[:, monsoon_mask].std():.6f}")
    print(f"    dry     (other) : mean={r_tr_2d[:, ~monsoon_mask].mean():+.6f} | std={r_tr_2d[:, ~monsoon_mask].std():.6f}")
    print(f"  Val   (2014-2016, n={len(r_va)}): mean={r_va.mean():+.6f} | std={r_va.std():.6f} | RMSE={base_rmse_va:.6f}")

    # Correlations with physical basis terms
    print("\n=== RESIDUAL CORRELATIONS WITH PHYSICAL BASIS (2002-2013) ===")
    corrs = {}
    for j, nm in enumerate(BASIS_NAMES):
        c = float(np.corrcoef(X_tr[:, j], r_tr)[0, 1])
        corrs[nm] = round(c, 4)
        print(f"  {nm:18s}: r={c:+.4f}")

    # Standardize basis strictly on 2002-2013
    mu_x = X_tr.mean(axis=0)
    sig_x = np.where(X_tr.std(axis=0) > 1e-8, X_tr.std(axis=0), 1.0)
    X_tr_s = (X_tr - mu_x) / sig_x
    X_va_s = (X_va - mu_x) / sig_x
    # Add intercept column as first feature for clean bias capture
    X_tr_int = np.column_stack([np.ones(len(X_tr_s)), X_tr_s])
    X_va_int = np.column_stack([np.ones(len(X_va_s)), X_va_s])
    names_int = ["1"] + BASIS_NAMES

    # ---------------- STAGE A: PySINDy STLSQ SWEEP ----------------
    print("\n=== STAGE A: PYSINDY STLSQ SPARSITY SWEEP ===")
    sweep = []
    for thr in STLSQ_THRESHOLDS:
        opt = ps.STLSQ(threshold=thr, alpha=1e-4, normalize_columns=False)
        opt.fit(X_tr_int, r_tr)
        coef = np.asarray(opt.coef_).reshape(-1)
        pred_r_tr = X_tr_int @ coef
        pred_r_va = X_va_int @ coef
        tr_e = _rmse(r_tr, pred_r_tr)
        va_e = _rmse(r_va, pred_r_va)
        tr_r2 = _r2(r_tr, pred_r_tr)
        va_r2 = _r2(r_va, pred_r_va)
        nnz = int(np.sum(np.abs(coef) > 0))
        terms = {names_int[j]: float(coef[j]) for j in range(len(coef)) if abs(coef[j]) > 0}
        sweep.append({
            "threshold": thr, "nnz": nnz,
            "train_rmse": tr_e, "val_rmse": va_e,
            "train_r2": tr_r2, "val_r2": va_r2,
            "train_reduction_pct": 100.0 * (base_rmse_tr - tr_e) / base_rmse_tr,
            "val_reduction_pct": 100.0 * (base_rmse_va - va_e) / base_rmse_va,
            "coef_std": terms,
        })
        print(f"  thr={thr:<6g} | nnz={nnz:2d} | train_RMSE={tr_e:.6f} ({sweep[-1]['train_reduction_pct']:+5.2f}%, R2={tr_r2:+.4f}) | val_RMSE={va_e:.6f} ({sweep[-1]['val_reduction_pct']:+5.2f}%, R2={va_r2:+.4f})")

    # Pick best threshold on unseen val RMSE (prefer sparser on near-ties <= 5e-5)
    min_va = min(s["val_rmse"] for s in sweep)
    cands = [s for s in sweep if s["val_rmse"] <= min_va + 5e-5]
    best_stlsq = sorted(cands, key=lambda s: (s["nnz"], s["val_rmse"]))[0]

    # Convert winning standardized coefficients to unstandardized physical form: r = c0 + sum(a_j * x_j)
    raw_coef = {}
    raw_intercept = best_stlsq["coef_std"].get("1", 0.0)
    for j, nm in enumerate(BASIS_NAMES):
        cs = best_stlsq["coef_std"].get(nm, 0.0)
        if abs(cs) > 0:
            cj = cs / float(sig_x[j])
            raw_coef[nm] = round(cj, 8)
            raw_intercept -= cj * float(mu_x[j])

    expr_parts = [f"{raw_intercept:+.6f}"] + [f"{c:+.6f}*{nm}" for nm, c in raw_coef.items()]
    stlsq_expr = " ".join(expr_parts)
    print(f"\n  Selected STLSQ (thr={best_stlsq['threshold']}, nnz={best_stlsq['nnz']}):")
    print(f"    std coefs: { {k: round(v, 6) for k, v in best_stlsq['coef_std'].items()} }")
    print(f"    physical : r = {stlsq_expr}")

    # ---------------- STAGE B: PYOPERON C++ GENETIC SYMBOLIC REGRESSION ----------------
    print("\n=== STAGE B: PYOPERON GENETIC SYMBOLIC REGRESSION (max_length=12) ===")
    operon_out = {"available": False}
    try:
        from pyoperon.sklearn import SymbolicRegressor as OperonSR

        rng = np.random.default_rng(42)
        sub_n = min(10000, len(X_tr))
        idx_sub = rng.choice(len(X_tr), size=sub_n, replace=False)

        op = OperonSR(
            allowed_symbols="add,sub,mul,div,constant,variable",
            offspring_generator="basic",
            max_length=12,
            max_depth=5,
            population_size=300,
            generations=30,
            random_state=42,
            n_threads=4,
            objectives=["rmse", "length"],
            model_selection_criterion="minimum_description_length",
        )
        t_op = time.perf_counter()
        op.fit(X_tr[idx_sub], r_tr[idx_sub])
        op_sec = time.perf_counter() - t_op

        op_pred_tr = np.asarray(op.predict(X_tr))
        op_pred_va = np.asarray(op.predict(X_va))
        op_tr_e = _rmse(r_tr, op_pred_tr)
        op_va_e = _rmse(r_va, op_pred_va)
        op_tr_r2 = _r2(r_tr, op_pred_tr)
        op_va_r2 = _r2(r_va, op_pred_va)
        op_str = op.get_model_string(op.model_, names=BASIS_NAMES, precision=5)

        operon_out = {
            "available": True,
            "expression": op_str,
            "runtime_s": round(op_sec, 2),
            "subsample_n": int(sub_n),
            "train_rmse": op_tr_e,
            "val_rmse": op_va_e,
            "train_r2": op_tr_r2,
            "val_r2": op_va_r2,
            "train_reduction_pct": 100.0 * (base_rmse_tr - op_tr_e) / base_rmse_tr,
            "val_reduction_pct": 100.0 * (base_rmse_va - op_va_e) / base_rmse_va,
        }
        print(f"  runtime={op_sec:.2f}s | expr: r = {op_str}")
        print(f"  train_RMSE={op_tr_e:.6f} ({operon_out['train_reduction_pct']:+5.2f}%, R2={op_tr_r2:+.4f}) | val_RMSE={op_va_e:.6f} ({operon_out['val_reduction_pct']:+5.2f}%, R2={op_va_r2:+.4f})")
    except Exception as e:
        operon_out = {"available": False, "error": f"{type(e).__name__}: {e}"}
        print(f"  PyOperon skipped due to error: {operon_out['error']}")

    # ---------------- HONEST PRUNING VERDICT ----------------
    best_val_red = best_stlsq["val_reduction_pct"]
    best_method = "pysindy_stlsq"
    if operon_out.get("available") and operon_out["val_reduction_pct"] > best_val_red:
        best_val_red = operon_out["val_reduction_pct"]
        best_method = "pyoperon"
    keep_law = bool(best_val_red > 1.0)  # require >1% out-of-time RMSE reduction on unseen 2014-2016

    payload = {
        "_metadata": {
            "params_path": args.params_path,
            "raw_path": args.raw_path,
            "train_window": "2002-2013",
            "val_window": "2014-2016 (2017-2023 strictly blind)",
            "n_train_rows": int(len(r_tr)),
            "n_val_rows": int(len(r_va)),
            "basis_names": BASIS_NAMES,
            "scaler_mu": [round(float(x), 6) for x in mu_x],
            "scaler_sigma": [round(float(x), 6) for x in sig_x],
            "runtime_s": round(time.perf_counter() - t_start, 2),
        },
        "baseline_residual": {
            "train_mean": float(r_tr.mean()),
            "train_std": float(r_tr.std()),
            "train_rmse": base_rmse_tr,
            "val_mean": float(r_va.mean()),
            "val_std": float(r_va.std()),
            "val_rmse": base_rmse_va,
            "monsoon_train_mean": float(r_tr_2d[:, monsoon_mask].mean()),
            "dry_train_mean": float(r_tr_2d[:, ~monsoon_mask].mean()),
        },
        "correlations_2002_2013": corrs,
        "stlsq_sweep": sweep,
        "stlsq_best": {
            **best_stlsq,
            "intercept_raw": round(float(raw_intercept), 8),
            "coef_raw": raw_coef,
            "expression_raw": stlsq_expr,
        },
        "pyoperon": operon_out,
        "selection": {
            "best_method": best_method,
            "best_val_reduction_pct": round(float(best_val_red), 3),
            "keep_symbolic_law": keep_law,
            "rule": "Keep only if unseen 2014-2016 residual RMSE drops by > 1.0%",
        },
    }

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== SUMMARY ===")
    print(f"  Baseline residual RMSE -> Train={base_rmse_tr:.6f} | Unseen Val={base_rmse_va:.6f}")
    print(f"  Best method: {best_method} | Unseen Val RMSE reduction: {best_val_red:+.2f}% | keep_symbolic_law={keep_law}")
    print(f"  Saved {out_path} in {time.perf_counter() - t_start:.2f}s")


if __name__ == "__main__":
    main()
