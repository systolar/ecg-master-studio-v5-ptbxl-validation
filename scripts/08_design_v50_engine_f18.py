import json
import os
import numpy as np
from scipy import optimize

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(BASE_DIR, "outputs", "ptbxl_cache")
OUT_DIR = os.path.join(BASE_DIR, "outputs", "v50_research")
os.makedirs(OUT_DIR, exist_ok=True)

FS = 500
PRE_SMP, POST_SMP = 125, 225
WIN_LEN = PRE_SMP + POST_SMP
T_REL = (np.arange(WIN_LEN) - PRE_SMP) / float(FS)  # -0.250s .. +0.448s
SQRT3_HALF = np.sqrt(3.0) * 0.5

# Exact Einthoven & Goldberger Limb Matrix
P_LIMB = np.array([
    [1.0,  0.5, -0.5, -0.75, +0.75, 0.0],
    [0.0,  SQRT3_HALF, SQRT3_HALF, -0.5 * SQRT3_HALF, -0.5 * SQRT3_HALF, SQRT3_HALF],
    [0.0,  0.0,  0.0,  0.0,   0.0,  0.0],
])


def eval_12lead_r(Y_true, Y_pred):
    rs = []
    for k in range(12):
        if np.std(Y_true[:, k]) > 1e-6 and np.std(Y_pred[:, k]) > 1e-6:
            rs.append(np.corrcoef(Y_true[:, k], Y_pred[:, k])[0, 1])
        else:
            rs.append(0.0)
    rmse = float(np.sqrt(np.mean((Y_true - Y_pred) ** 2)))
    return float(np.mean(rs)), rmse, rs


def fit_parametric_3d_vcg(D_target, Y_target, P_full, n_qrs=4, has_p=True, qrs_win=(-0.085, 0.105)):
    """
    Fit a compact, physically interpretable 3D Gaussian VCG dipole (Dx, Dy, Dz) to D_target (350, 3):
      - P wave: 1 bi-phasic/Gaussian wave in [-0.21, -0.07] s (optional)
      - QRS complex: n_qrs (4) physiological 3D wavefront Gaussians in qrs_win
      - ST-T complex: 2 asymmetric/overlapping repolarization Gaussians in [+0.05, +0.36] s
    Optimizes directly in 12-lead projected space Y_pred = D_pred @ P_full so 12-lead morphology is maximal!
    """
    t = T_REL

    # Initialize centers physiologically
    p_init = [(-0.145, 0.024)] if has_p else []
    q_ctrs = np.linspace(qrs_win[0] * 0.65, qrs_win[1] * 0.65, n_qrs)
    q_init = [(float(c), 0.014) for c in q_ctrs]
    t_init = [(0.115, 0.045), (0.245, 0.048)]
    waves = p_init + q_init + t_init
    K = len(waves)

    # Parameter vector: for each wave k -> (mu_k, log_sig_k), then solve linear amps (K, 3) analytically via OLS!
    # Wait: variable projection (VarPro)! Given (mu_k, sig_k), the optimal (Ax, Ay, Az) for EVERY wave has an
    # EXACT closed-form linear least-squares solution in 12-lead space! That guarantees global-quality fits in <0.2s!
    mu0 = np.array([w[0] for w in waves])
    sig0 = np.array([w[1] for w in waves])
    x0 = np.concatenate([mu0, np.log(sig0)])

    bounds_mu = []
    bounds_lsig = []
    if has_p:
        bounds_mu.append((-0.22, -0.07))
        bounds_lsig.append((np.log(0.012), np.log(0.045)))
    for _ in range(n_qrs):
        bounds_mu.append((qrs_win[0], qrs_win[1]))
        bounds_lsig.append((np.log(0.006), np.log(0.040)))
    # ST plateau + T wave
    bounds_mu.append((0.045, 0.21))
    bounds_lsig.append((np.log(0.022), np.log(0.095)))
    bounds_mu.append((0.17, 0.35))
    bounds_lsig.append((np.log(0.022), np.log(0.090)))
    bounds = bounds_mu + bounds_lsig

    # Precompute pseudo-inverse for fast VarPro
    # Actually we solve directly in 3D VCG space weighted by lead variance: D_target = Y_target @ pinv(P_full)
    # Using exact 12-lead weighted least squares: min_A || G A P - Y ||_F^2 -> A = pinv(G) @ (Y @ pinv(P))!
    # Wait: because P has full row rank 3, let P_pinv = pinv(P) (12, 3), actually exact 12-lead Frobenius OLS is:
    # A = (G^T G)^-1 G^T Y P^T (P P^T)^-1 = pinv(G) @ (Y @ P.T @ inv(P @ P.T))!
    P_right_pinv = P_full.T @ np.linalg.inv(P_full @ P_full.T)  # (12, 3)
    D_ols = Y_target @ P_right_pinv  # (350, 3) exact Frobenius-optimal 3D dipole!

    def solve_amps(x):
        mus = x[:K]
        sigs = np.exp(x[K:])
        G = np.exp(-0.5 * ((t[:, None] - mus[None, :]) / sigs[None, :]) ** 2)  # (350, K)
        # Mild ridge regularization (1e-4) prevents collinear Gaussian cancellation blowup!
        A = np.linalg.solve(G.T @ G + 1e-4 * np.eye(K), G.T @ D_ols)  # (K, 3)
        D_hat = G @ A
        Y_hat = D_hat @ P_full
        return A, D_hat, Y_hat, mus, sigs

    def loss(x):
        _, _, Y_hat, _, _ = solve_amps(x)
        return float(np.mean((Y_target - Y_hat) ** 2))

    res = optimize.minimize(loss, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 250})
    A, D_hat, Y_hat, mus, sigs = solve_amps(res.x)
    mr, rmse, per = eval_12lead_r(Y_target, Y_hat)

    wave_list = []
    idx = 0
    if has_p:
        wave_list.append({"kind": "P", "mu": float(mus[idx]), "sig": float(sigs[idx]), "dx": float(A[idx, 0]), "dy": float(A[idx, 1]), "dz": float(A[idx, 2])})
        idx += 1
    for q in range(n_qrs):
        wave_list.append({"kind": f"QRS{q+1}", "mu": float(mus[idx]), "sig": float(sigs[idx]), "dx": float(A[idx, 0]), "dy": float(A[idx, 1]), "dz": float(A[idx, 2])})
        idx += 1
    for ti in range(2):
        wave_list.append({"kind": f"STT{ti+1}", "mu": float(mus[idx]), "sig": float(sigs[idx]), "dx": float(A[idx, 0]), "dy": float(A[idx, 1]), "dz": float(A[idx, 2])})
        idx += 1

    return {"mean_r": mr, "rmse": rmse, "waves": wave_list, "per_lead_r": [round(v, 3) for v in per]}


if __name__ == "__main__":
    arr_f18 = np.load(os.path.join(CACHE_DIR, "ptbxl_cache_f18.npz"), allow_pickle=True)
    meta_f18 = json.load(open(os.path.join(CACHE_DIR, "ptbxl_cache_f18.json"), "r", encoding="utf-8"))
    ceil_data = json.load(open(os.path.join(OUT_DIR, "v50_physics_ceiling.json"), "r", encoding="utf-8"))
    P_prec_v50 = np.array(ceil_data["P_prec_v50"])
    P_full = np.hstack([P_LIMB, P_prec_v50])

    print("=== TESTING 7-GAUSSIAN PARAMETRIC 3D VCG ENGINE (v5.0) ACROSS ALL 35 CONDITIONS (FOLDS 1-8) ===")
    all_fits = {}
    rs_all = []
    rmses_all = []

    no_p_keys = {"AFIB", "AFLT", "SVT_ALL", "3AVB", "PACE", "BIGU"}
    wide_qrs_keys = {"CRBBB_PURE", "CLBBB", "BIFASC", "TRIFASC", "WPW", "PACE", "BIGU", "LPFB", "RVH"}

    print(f"{'PTB_KEY':12s} | {'N_F18':5s} | {'v5.0 r':7s} | {'RMSE':7s} | {'MinLead':7s}")
    print("-" * 52)
    for k, m in meta_f18.items():
        if f"{k}_q50" not in arr_f18:
            continue
        Y = arr_f18[f"{k}_q50"].copy()
        Y -= np.median(Y[-20:, :], axis=0, keepdims=True)
        has_p = k not in no_p_keys
        qwin = (-0.115, 0.135) if k in wide_qrs_keys else (-0.080, 0.095)
        fit = fit_parametric_3d_vcg(None, Y, P_full, n_qrs=4, has_p=has_p, qrs_win=qwin)
        all_fits[k] = fit
        rs_all.append(fit["mean_r"])
        rmses_all.append(fit["rmse"])
        print(f"{k:12s} | {m['n_used']:5d} | {fit['mean_r']:7.4f} | {fit['rmse']:7.4f} | {min(fit['per_lead_r']):7.3f}")

    print("-" * 52)
    print(f"MEAN ACROSS ALL 35 CONDITIONS (FOLDS 1-8): r = {np.mean(rs_all):.4f} (median {np.median(rs_all):.4f}) | RMSE = {np.mean(rmses_all):.4f} mV")
    with open(os.path.join(OUT_DIR, "v50_vcg_fits_f18.json"), "w", encoding="utf-8") as f:
        json.dump({"P_prec_v50": P_prec_v50.tolist(), "fits": all_fits}, f, indent=2)
