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
T_REL = (np.arange(WIN_LEN) - PRE_SMP) / float(FS)
SQRT3_HALF = np.sqrt(3.0) * 0.5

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


def fit_parametric_3d_vcg_balanced(Y_target, P_full, n_qrs=5, has_p=True, qrs_win=(-0.085, 0.105), stt_max_mu=0.36):
    """
    Upgraded v5.0 Physiological 3D VCG (Folds 1-8 ONLY):
      - Bi-atrial P wave (2 Gaussians: RA + LA) if has_p
      - 5-wavefront 3D QRS depolarization loop
      - 3-wavefront 3D ST-T repolarization complex (J-point/ST + T-upstroke + T-peak/downstroke)
      - Lead-variance-balanced Variable Projection (prevents big V2/V5 leads from ignoring low-amplitude Lead III/aVL!)
    """
    t = T_REL
    p_init = [(-0.165, 0.020), (-0.125, 0.020)] if has_p else []
    q_ctrs = np.linspace(qrs_win[0] * 0.70, qrs_win[1] * 0.70, n_qrs)
    q_init = [(float(c), 0.012) for c in q_ctrs]
    t_init = [(0.085, 0.032), (0.185, 0.042), (min(0.265, stt_max_mu - 0.02), 0.045)]
    waves = p_init + q_init + t_init
    K = len(waves)

    mu0 = np.array([w[0] for w in waves])
    sig0 = np.array([w[1] for w in waves])
    x0 = np.concatenate([mu0, np.log(sig0)])

    bounds_mu, bounds_lsig = [], []
    if has_p:
        bounds_mu += [(-0.225, -0.10), (-0.185, -0.065)]
        bounds_lsig += [(np.log(0.010), np.log(0.040)), (np.log(0.010), np.log(0.040))]
    for _ in range(n_qrs):
        bounds_mu.append((qrs_win[0], qrs_win[1]))
        bounds_lsig.append((np.log(0.0055), np.log(0.036)))
    bounds_mu += [(0.040, 0.16), (0.12, min(0.27, stt_max_mu)), (0.19, stt_max_mu)]
    bounds_lsig += [(np.log(0.016), np.log(0.085)), (np.log(0.018), np.log(0.090)), (np.log(0.018), np.log(0.090))]
    bounds = bounds_mu + bounds_lsig

    # Balanced per-lead weights: softly boost small-amplitude leads (like Lead III, aVL) without amplifying pure noise
    lead_sd = np.std(Y_target, axis=0)
    w_lead = 1.0 / np.maximum(0.035, np.sqrt(lead_sd))
    w_lead = w_lead / np.mean(w_lead)  # mean weight = 1
    W_sqrt = np.sqrt(w_lead)  # (12,)

    P_w = P_full * W_sqrt[None, :]  # (3, 12)
    Y_w = Y_target * W_sqrt[None, :]  # (350, 12)
    P_w_pinv = P_w.T @ np.linalg.inv(P_w @ P_w.T)  # (12, 3)
    D_ols = Y_w @ P_w_pinv  # (350, 3) weighted-optimal 3D dipole!

    def solve_amps(x):
        mus = x[:K]
        sigs = np.exp(x[K:])
        G = np.exp(-0.5 * ((t[:, None] - mus[None, :]) / sigs[None, :]) ** 2)
        # Principled ridge regularization (1.5e-2) prevents collinear Gaussian cancellation blowup while preserving F1-8 fidelity
        A = np.linalg.solve(G.T @ G + 1.5e-2 * np.eye(K), G.T @ D_ols)
        D_hat = G @ A
        Y_hat = D_hat @ P_full
        return A, D_hat, Y_hat, mus, sigs

    def loss(x):
        _, _, Y_hat, _, _ = solve_amps(x)
        diff = (Y_target - Y_hat) * W_sqrt[None, :]
        return float(np.mean(diff ** 2))

    res = optimize.minimize(loss, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 300})
    A, D_hat, Y_hat, mus, sigs = solve_amps(res.x)
    mr, rmse, per = eval_12lead_r(Y_target, Y_hat)

    wave_list = []
    idx = 0
    if has_p:
        for pi in range(2):
            wave_list.append({"kind": f"P{pi+1}", "mu": float(mus[idx]), "sig": float(sigs[idx]), "dx": float(A[idx, 0]), "dy": float(A[idx, 1]), "dz": float(A[idx, 2])})
            idx += 1
    for q in range(n_qrs):
        wave_list.append({"kind": f"QRS{q+1}", "mu": float(mus[idx]), "sig": float(sigs[idx]), "dx": float(A[idx, 0]), "dy": float(A[idx, 1]), "dz": float(A[idx, 2])})
        idx += 1
    for ti in range(3):
        wave_list.append({"kind": f"STT{ti+1}", "mu": float(mus[idx]), "sig": float(sigs[idx]), "dx": float(A[idx, 0]), "dy": float(A[idx, 1]), "dz": float(A[idx, 2])})
        idx += 1

    return {"mean_r": mr, "rmse": rmse, "waves": wave_list, "per_lead_r": [round(v, 3) for v in per]}


if __name__ == "__main__":
    arr_f18 = np.load(os.path.join(CACHE_DIR, "ptbxl_cache_f18.npz"), allow_pickle=True)
    meta_f18 = json.load(open(os.path.join(CACHE_DIR, "ptbxl_cache_f18.json"), "r", encoding="utf-8"))
    ceil_data = json.load(open(os.path.join(OUT_DIR, "v50_physics_ceiling.json"), "r", encoding="utf-8"))
    P_prec_v50 = np.array(ceil_data["P_prec_v50"])
    P_full = np.hstack([P_LIMB, P_prec_v50])

    print("=== TESTING UPGRADED LEAD-BALANCED 10-GAUSSIAN 3D VCG (v5.0 MAX, FOLDS 1-8 ONLY) ===")
    all_fits = {}
    rs_all, rmses_all = [], []
    no_p_keys = {"AFIB", "AFLT", "SVT_ALL", "3AVB", "PACE"}
    wide_qrs_keys = {"CRBBB_PURE", "CLBBB", "BIFASC", "TRIFASC", "WPW", "PACE", "BIGU", "LPFB", "RVH", "3AVB"}

    print(f"{'PTB_KEY':12s} | {'N_F18':5s} | {'v5.0Max':7s} | {'RMSE':7s} | {'MinLead':7s}")
    print("-" * 52)
    for k, m in meta_f18.items():
        if f"{k}_q50" not in arr_f18:
            continue
        Y = arr_f18[f"{k}_q50"].copy()
        Y -= np.median(Y[-20:, :], axis=0, keepdims=True)
        has_p = k not in no_p_keys
        qwin = (-0.115, 0.135) if k in wide_qrs_keys else (-0.080, 0.095)
        stt_max = 0.30 if k in ("SVT_ALL", "AFLT") else 0.36
        fit = fit_parametric_3d_vcg_balanced(Y, P_full, n_qrs=5, has_p=has_p, qrs_win=qwin, stt_max_mu=stt_max)
        all_fits[k] = fit
        rs_all.append(fit["mean_r"])
        rmses_all.append(fit["rmse"])
        print(f"{k:12s} | {m['n_used']:5d} | {fit['mean_r']:7.4f} | {fit['rmse']:7.4f} | {min(fit['per_lead_r']):7.3f}")

    print("-" * 52)
    print(f"MEAN ACROSS ALL 35 CONDITIONS (FOLDS 1-8): r = {np.mean(rs_all):.4f} (median {np.median(rs_all):.4f}) | RMSE = {np.mean(rmses_all):.4f} mV")
    with open(os.path.join(OUT_DIR, "v50_vcg_fits_f18_max.json"), "w", encoding="utf-8") as f:
        json.dump({"P_prec_v50": P_prec_v50.tolist(), "fits": all_fits}, f, indent=2)
