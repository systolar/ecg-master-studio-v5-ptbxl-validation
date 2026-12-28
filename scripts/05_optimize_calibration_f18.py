import json
import os
import numpy as np
from scipy import optimize, stats

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(BASE_DIR, "outputs", "ptbxl_cache")
OUT_DIR = os.path.join(BASE_DIR, "outputs", "calibration_f18")
os.makedirs(OUT_DIR, exist_ok=True)

FS = 500
PRE_SMP, POST_SMP = 125, 225
WIN_LEN = PRE_SMP + POST_SMP
T_REL = (np.arange(WIN_LEN) - PRE_SMP) / float(FS)  # -0.250s .. +0.448s

# Exact 12-lead projection matrix from EcgMathEngine.cs
SQRT3_HALF = np.sqrt(3.0) * 0.5
LEAD_X = np.array([1.0, 0.5, -0.5, -0.75, 0.75, 0.0, -0.38, 0.12, 0.52, 0.94, 1.22, 1.14])
LEAD_Y = np.array([0.0, SQRT3_HALF, SQRT3_HALF, -0.5 * SQRT3_HALF, -0.5 * SQRT3_HALF, SQRT3_HALF, -0.05, 0.05, 0.20, 0.34, 0.38, 0.34])
LEAD_Z = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.92, 1.08, 1.02, 0.76, 0.36, -0.14])
PROJ = np.vstack([LEAD_X, LEAD_Y, LEAD_Z])  # (3, 12)


def gauss(x, mu, sig):
    return np.exp(-0.5 * ((x - mu) / max(1e-5, sig)) ** 2)


def project_3d(dx, dy, dz):
    # Returns (WIN_LEN, 12)
    return np.column_stack([dx, dy, dz]) @ PROJ


def align_and_baseline(sig12):
    # Align peak of 12-lead RMS within [-80ms, +80ms] to PRE_SMP, subtract baseline from first 40ms
    rms = np.sqrt(np.mean(sig12 ** 2, axis=1))
    pk = int(np.argmax(rms[PRE_SMP - 50 : PRE_SMP + 50])) + (PRE_SMP - 50)
    shift = PRE_SMP - pk
    s = np.roll(sig12, shift, axis=0)
    # Use quiet TP segment (+380ms to +440ms) or pre-P (-250ms to -210ms)
    base = np.median(s[-25:, :], axis=0, keepdims=True)
    return s - base


def mean_pearson_and_rmse(a12, b12):
    rs = []
    for k in range(12):
        if np.std(a12[:, k]) > 1e-6 and np.std(b12[:, k]) > 1e-6:
            rs.append(np.corrcoef(a12[:, k], b12[:, k])[0, 1])
        else:
            rs.append(0.0)
    rmse = float(np.sqrt(np.mean((a12 - b12) ** 2)))
    return float(np.mean(rs)), rmse, rs


def optimize_afib_gamma(arr_f18):
    print("\n=== PART 1: OPTIMIZING AFIB SHIFTED-GAMMA (FOLDS 1-8 ONLY) ===")
    ptb_rr = arr_f18["AFIB_rr_all"]
    ptb_norm = arr_f18["AFIB_rr_norm"]
    ptb_cv = arr_f18["AFIB_cv_rr"]
    ptb_rmssd = arr_f18["AFIB_rmssd"]

    # Empirical mean HR / RR of PTB-XL AFib patients
    emp_mean_rr = float(np.mean(ptb_rr))
    emp_med_rr = float(np.median(ptb_rr))
    emp_cv_med = float(np.median(ptb_cv))
    emp_rmssd_med = float(np.median(ptb_rmssd))
    print(f"  Target PTB-XL F1-8 AFib: mean_RR={emp_mean_rr:.3f}s (HR={60/emp_mean_rr:.1f}), median_RR={emp_med_rr:.3f}s (HR={60/emp_med_rr:.1f}), CV_med={emp_cv_med:.1f}%, RMSSD_med={emp_rmssd_med:.0f} ms")

    # Grid search over (rrMin, alpha) using 200 simulated 10s patients per HR across [60, 75, 90, 105, 120] bpm
    # Note: physiological refractory period rrMin in [0.28, 0.42]s, alpha in [2.5, 12.0]
    rng = np.random.default_rng(2026)
    hrs_grid = [65.0, 80.0, 90.0, 105.0, 120.0]

    best = None
    for rr_min in np.linspace(0.28, 0.40, 7):
        for alpha in np.linspace(3.0, 10.0, 15):
            norm_list, cv_list, rmssd_list = [], [], []
            for hr in hrs_grid:
                nom = 60.0 / hr
                delta = max(0.06, nom - rr_min)
                beta = delta / alpha
                # 60 patients x 14 beats each = 840 beats per HR (4200 total)
                rrs = rr_min + rng.gamma(alpha, beta, size=(60, 14))
                means = np.mean(rrs, axis=1, keepdims=True)
                norm_list.append((rrs / means).ravel())
                cvs = 100.0 * np.std(rrs, axis=1, ddof=1) / means.ravel()
                cv_list.extend(cvs.tolist())
                rmssds = np.sqrt(np.mean(np.diff(rrs, axis=1) ** 2, axis=1)) * 1000.0
                rmssd_list.extend(rmssds.tolist())
            sim_norm = np.concatenate(norm_list)
            ks_d, ks_p = stats.ks_2samp(ptb_norm, sim_norm)
            cv_med = float(np.median(cv_list))
            rmssd_med = float(np.median(rmssd_list))
            # Joint objective: minimize normalized KS D + CV discrepancy
            loss = ks_d + 0.015 * abs(cv_med - emp_cv_med) + 0.0005 * abs(rmssd_med - emp_rmssd_med)
            if best is None or loss < best["loss"]:
                best = {
                    "rr_min": float(round(rr_min, 3)),
                    "alpha": float(round(alpha, 2)),
                    "ks_norm_D": float(ks_d),
                    "ks_norm_p": float(ks_p),
                    "sim_cv_med": cv_med,
                    "sim_rmssd_med": rmssd_med,
                    "loss": float(loss),
                    "recommended_default_hr": float(round(60.0 / emp_med_rr)),
                }

    print(f"  Optimal F1-8 AFib Gamma: rrMin={best['rr_min']:.3f}s, alpha={best['alpha']:.2f}, default_HR={best['recommended_default_hr']:.0f} bpm")
    print(f"    -> Normalized RR KS D={best['ks_norm_D']:.4f} (p={best['ks_norm_p']:.3e}) | CV={best['sim_cv_med']:.1f}% (target {emp_cv_med:.1f}%) | RMSSD={best['sim_rmssd_med']:.0f} ms (target {emp_rmssd_med:.0f} ms)")
    return best


def synth_normal_beat(params, axis_deg=40.0, qrs=0.085, pr=0.16, qtc=0.38, r_amp=1.25, t_amp=0.35, p_amp=0.18, is_lvh=False):
    p_gain, w1_z, w2_z, w3_z, w4_s, t_ctr, t_sig_l, t_sig_r, tx, ty, tz = params
    t = T_REL + 0.0425  # b.StartTime = 0 -> R-peak roughly at +42.5ms -> shifted to 0

    dx = np.zeros_like(t)
    dy = np.zeros_like(t)
    dz = np.zeros_like(t)

    # P-wave (atrial start = -pr, duration = 0.095s)
    u_p = (t - (-pr)) / 0.095
    ra = gauss(u_p, 0.35, 0.17)
    la = gauss(u_p, 0.65, 0.18)
    ps = (p_amp / 0.18) * p_gain
    dx += (0.082 * ra + 0.105 * la) * ps
    dy += (0.125 * ra + 0.105 * la) * ps
    dz += (0.068 * ra - 0.095 * la) * ps

    # QRS 4-wavefront loop
    rad = np.radians(axis_deg)
    ux, uy = np.cos(rad), np.sin(rad)
    r_mag = (r_amp / 1.25) * (1.48 if is_lvh else 1.0)
    sep_amp = 0.26 * r_mag
    u = t / qrs
    w1 = gauss(u, 0.18, 0.070)
    w2 = gauss(u, 0.35, 0.082)
    w3 = gauss(u, 0.50, 0.090)
    w4 = gauss(u, 0.72, 0.082)

    ux2, uy2 = np.cos(rad + 0.34), np.sin(rad + 0.34)
    ux3, uy3 = np.cos(rad - 0.22), np.sin(rad - 0.22)

    dx += w1 * (-0.52 * sep_amp) + w2 * (0.38 * ux2 * r_mag) + w3 * (1.28 * ux3 * r_mag) + w4 * ((-0.30 * ux - 0.14 * uy) * r_mag * w4_s)
    dy += w1 * (-0.20 * sep_amp) + w2 * (0.38 * uy2 * r_mag) + w3 * (1.28 * uy3 * r_mag) + w4 * ((-0.34 * uy + 0.10 * ux) * r_mag * w4_s)
    dz += w1 * (w1_z * sep_amp) + w2 * (w2_z * r_mag) + w3 * (w3_z * r_mag) + w4 * (-0.18 * r_mag * w4_s)

    # T-wave (tauR = t - qrs * 0.90)
    sr = (t - qrs * 0.90) / qtc
    t_sig = np.where(sr < t_ctr, t_sig_l, t_sig_r)
    t_env = np.exp(-0.5 * ((sr - t_ctr) / np.maximum(1e-4, t_sig)) ** 2)
    t_mag = t_amp / 0.35
    dx += tx * t_mag * t_env
    dy += ty * t_mag * t_env
    dz += tz * t_mag * t_env

    return align_and_baseline(project_3d(dx, dy, dz))


def optimize_normal_dipole(arr_f18, meta_f18):
    print("\n=== PART 2: OPTIMIZING GLOBAL P-QRS-T 3D DIPOLE (PURE_NORM, FOLDS 1-8) ===")
    target_q50 = arr_f18["PURE_NORM_q50"]
    target_r_v16 = np.array(meta_f18["PURE_NORM"]["r_v1_v6_mean"])
    target_s_v16 = np.array(meta_f18["PURE_NORM"]["s_v1_v6_mean"])
    # Baseline parameters from EcgMathEngine v4.1
    x0 = np.array([1.00, 1.05, 0.58, -0.68, 1.00, 0.66, 0.165, 0.115, 0.20, 0.29, 0.08])
    bounds = [
        (0.35, 1.00),   # p_gain
        (0.20, 1.10),   # w1_z
        (0.10, 0.90),   # w2_z
        (-1.35, -0.50), # w3_z
        (0.20, 1.20),   # w4_s
        (0.64, 0.85),   # t_ctr
        (0.11, 0.22),   # t_sig_l
        (0.08, 0.16),   # t_sig_r
        (0.08, 0.30),   # tx
        (0.08, 0.35),   # ty
        (0.05, 0.40),   # tz
    ]

    # Measure baseline (axis=60 vs axis=40)
    base_beat = synth_normal_beat(x0, axis_deg=60.0)
    r_b, rmse_b, _ = mean_pearson_and_rmse(target_q50, base_beat)
    print(f"  v4.1 Baseline (axis=60): mean r={r_b:.3f}, RMSE={rmse_b:.4f} mV")

    def loss_fn(p):
        sim = synth_normal_beat(p, axis_deg=40.0)
        mr, rmse, _ = mean_pearson_and_rmse(target_q50, sim)
        c = PRE_SMP
        sim_r = np.max(sim[c - 30 : c + 45, 6:12], axis=0)
        sim_s = np.abs(np.minimum(0.0, np.min(sim[c : c + 50, 6:12], axis=0)))
        r_mae = float(np.mean(np.abs(target_r_v16 - sim_r)))
        s_mae = float(np.mean(np.abs(target_s_v16 - sim_s)))
        return rmse + 0.18 * (1.0 - mr) + 0.15 * (r_mae + s_mae)

    res = optimize.minimize(loss_fn, x0, method="L-BFGS-B", bounds=bounds)
    opt = res.x
    opt_beat = synth_normal_beat(opt, axis_deg=40.0)
    r_o, rmse_o, per_o = mean_pearson_and_rmse(target_q50, opt_beat)
    c = PRE_SMP
    sim_r = np.max(opt_beat[c - 30 : c + 45, 6:12], axis=0)
    sim_s = np.abs(np.minimum(0.0, np.min(opt_beat[c : c + 50, 6:12], axis=0)))
    print(f"  Optimized Global Dipole (axis=40): mean r={r_o:.3f}, RMSE={rmse_o:.4f} mV | R_MAE={np.mean(np.abs(target_r_v16-sim_r)):.3f}, S_MAE={np.mean(np.abs(target_s_v16-sim_s)):.3f}")
    names = ["p_gain", "w1_z", "w2_z", "w3_z", "w4_s", "t_ctr", "t_sig_l", "t_sig_r", "tx", "ty", "tz"]
    out_dict = {n: float(round(v, 4)) for n, v in zip(names, opt)}
    for n in names:
        print(f"    {n:8s}: {out_dict[n]}")
    return out_dict


def optimize_lbbb(arr_f18, glob):
    print("\n=== PART 3: OPTIMIZING CLBBB 3D VECTOR (FOLDS 1-8) ===")
    target_q50 = arr_f18["CLBBB_q50"]
    # Parameters: [sepZ, lv1Z, lv2Z, lv1X_scale, lv2X_scale, disc_t_scale, disc_tz_scale]
    x0 = np.array([-0.18, -0.62, -0.72, 0.98, 1.06, 0.34, 0.26])
    bounds = [(-0.6, 0.1), (-2.2, -0.4), (-2.4, -0.5), (0.5, 1.3), (0.5, 1.3), (0.10, 0.45), (0.10, 0.55)]

    def synth_lbbb(p):
        sepZ, lv1Z, lv2Z, lv1X, lv2X, dT, dTz = p
        t = T_REL + 0.075
        qrs, pr, qtc, r_amp, t_amp, p_amp = 0.145, 0.17, 0.40, 1.40, 0.35, 0.18
        rad = np.radians(-15.0)
        ux, uy = np.cos(rad), np.sin(rad)
        r_mag = r_amp / 1.25
        dx = np.zeros_like(t); dy = np.zeros_like(t); dz = np.zeros_like(t)

        u_p = (t - (-pr)) / 0.095
        ra = gauss(u_p, 0.35, 0.17); la = gauss(u_p, 0.65, 0.18)
        ps = (p_amp / 0.18) * glob["p_gain"]
        dx += (0.082 * ra + 0.105 * la) * ps
        dy += (0.125 * ra + 0.105 * la) * ps
        dz += (0.068 * ra - 0.095 * la) * ps

        u = t / qrs
        wSep = gauss(u, 0.16, 0.075)
        w1 = gauss(u, 0.42, 0.115)
        w2 = gauss(u, 0.68, 0.115)
        dx += (0.28 * wSep + ux * (lv1X * w1 + lv2X * w2)) * r_mag
        dy += (0.04 * wSep + uy * (lv1X * w1 + lv2X * w2)) * r_mag
        dz += (sepZ * wSep + lv1Z * w1 + lv2Z * w2) * r_mag

        sr = (t - qrs * 0.90) / qtc
        t_sig = np.where(sr < glob["t_ctr"], glob["t_sig_l"], glob["t_sig_r"])
        t_env = np.exp(-0.5 * ((sr - glob["t_ctr"]) / np.maximum(1e-4, t_sig)) ** 2)
        t_mag = abs(t_amp / 0.35)
        dx += (-dT * ux * t_mag) * t_env
        dy += (-dT * uy * t_mag) * t_env
        dz += (+dTz * t_mag) * t_env
        # Discordant ST
        j_env = np.where((sr >= 0.0) & (sr <= 0.75), np.exp(-sr * 2.2), 0.0)
        dx += (-0.16 * ux) * j_env
        dy += (-0.16 * uy) * j_env
        dz += (+0.22) * j_env
        return align_and_baseline(project_3d(dx, dy, dz))

    def loss_fn(p):
        sim = synth_lbbb(p)
        mr, rmse, _ = mean_pearson_and_rmse(target_q50, sim)
        return rmse + 0.25 * (1.0 - mr)

    res = optimize.minimize(loss_fn, x0, method="L-BFGS-B", bounds=bounds)
    opt = res.x
    sim = synth_lbbb(opt)
    mr, rmse, per = mean_pearson_and_rmse(target_q50, sim)
    names = ["sepZ", "lv1Z", "lv2Z", "lv1X", "lv2X", "discT", "discTz"]
    out = {n: float(round(v, 3)) for n, v in zip(names, opt)}
    print(f"  Optimized CLBBB: mean r={mr:.3f}, RMSE={rmse:.4f} mV | V4 r={per[9]:.3f}, V1 r={per[6]:.3f}, V6 r={per[11]:.3f}")
    print("   ", out)
    return out


def optimize_rbbb(arr_f18, glob):
    print("\n=== PART 4: OPTIMIZING CRBBB 3D VECTOR (FOLDS 1-8) ===")
    target_q50 = arr_f18["CRBBB_PURE_q50"]
    # Parameters: [rbbbDx, rbbbDy, rbbbDz, rbbbU, axisDeg]
    x0 = np.array([-0.78, 0.05, 0.96, 0.74, 30.0])
    bounds = [(-1.0, -0.20), (-0.30, 0.30), (0.35, 1.20), (0.58, 0.85), (0.0, 65.0)]

    def synth_rbbb(p):
        rdx, rdy, rdz, ru, ax_deg = p
        t = T_REL + 0.065
        qrs, pr, qtc, r_amp, p_amp = 0.135, 0.16, 0.38, 1.30, 0.18
        rad = np.radians(ax_deg)
        ux, uy = np.cos(rad), np.sin(rad)
        r_mag = r_amp / 1.25
        sep_amp = 0.26 * r_mag
        dx = np.zeros_like(t); dy = np.zeros_like(t); dz = np.zeros_like(t)

        u_p = (t - (-pr)) / 0.095
        ra = gauss(u_p, 0.35, 0.17); la = gauss(u_p, 0.65, 0.18)
        ps = (p_amp / 0.18) * glob["p_gain"]
        dx += (0.082 * ra + 0.105 * la) * ps
        dy += (0.125 * ra + 0.105 * la) * ps
        dz += (0.068 * ra - 0.095 * la) * ps

        u = t / qrs
        w1 = gauss(u, 0.18, 0.070); w2 = gauss(u, 0.35, 0.082); w3 = gauss(u, 0.50, 0.090); w4 = gauss(u, 0.72, 0.082)
        ux2, uy2 = np.cos(rad + 0.34), np.sin(rad + 0.34)
        ux3, uy3 = np.cos(rad - 0.22), np.sin(rad - 0.22)
        dx += w1 * (-0.52 * sep_amp) + w2 * (0.38 * ux2 * r_mag) + w3 * (1.28 * ux3 * r_mag) + w4 * ((-0.30 * ux - 0.14 * uy) * r_mag * glob["w4_s"])
        dy += w1 * (-0.20 * sep_amp) + w2 * (0.38 * uy2 * r_mag) + w3 * (1.28 * uy3 * r_mag) + w4 * ((-0.34 * uy + 0.10 * ux) * r_mag * glob["w4_s"])
        dz += w1 * (glob["w1_z"] * sep_amp) + w2 * (glob["w2_z"] * r_mag) + w3 * (glob["w3_z"] * r_mag) + w4 * (-0.18 * r_mag * glob["w4_s"])

        w_rbbb = gauss(u, ru, 0.105)
        dx += (rdx * r_mag) * w_rbbb
        dy += (rdy * r_mag) * w_rbbb
        dz += (rdz * r_mag) * w_rbbb

        sr = (t - qrs * 0.90) / qtc
        t_sig = np.where(sr < glob["t_ctr"], glob["t_sig_l"], glob["t_sig_r"])
        t_env = np.exp(-0.5 * ((sr - glob["t_ctr"]) / np.maximum(1e-4, t_sig)) ** 2)
        dx += 0.18 * t_env; dy += 0.16 * t_env; dz += -0.26 * t_env
        return align_and_baseline(project_3d(dx, dy, dz))

    def loss_fn(p):
        sim = synth_rbbb(p)
        mr, rmse, _ = mean_pearson_and_rmse(target_q50, sim)
        return rmse + 0.25 * (1.0 - mr)

    res = optimize.minimize(loss_fn, x0, method="L-BFGS-B", bounds=bounds)
    opt = res.x
    sim = synth_rbbb(opt)
    mr, rmse, per = mean_pearson_and_rmse(target_q50, sim)
    names = ["rbbbDx", "rbbbDy", "rbbbDz", "rbbbU", "rbbbAxis"]
    out = {n: float(round(v, 3)) for n, v in zip(names, opt)}
    print(f"  Optimized CRBBB: mean r={mr:.3f}, RMSE={rmse:.4f} mV | V1 r={per[6]:.3f}, II r={per[1]:.3f}, V6 r={per[11]:.3f}")
    print("   ", out)
    return out


def optimize_rvh(arr_f18, glob):
    print("\n=== PART 5: OPTIMIZING RVH 3D VECTOR (FOLDS 1-8) ===")
    target_q50 = arr_f18["RVH_q50"]
    # Parameters: [rvhDx, rvhDy, rvhDz, rvhU, axisDeg]
    # Note: Keep axis >= +95 deg so clinical RAD criterion for RVH is preserved!
    x0 = np.array([-0.55, 0.35, 1.15, 0.38, 100.0])
    bounds = [(-0.70, 0.15), (-0.25, 0.45), (0.30, 1.25), (0.35, 0.72), (95.0, 120.0)]

    def synth_rvh(p):
        vdx, vdy, vdz, vu, ax_deg = p
        t = T_REL + 0.048
        qrs, pr, qtc, r_amp, p_amp = 0.095, 0.16, 0.38, 1.20, 0.22
        rad = np.radians(ax_deg)
        ux, uy = np.cos(rad), np.sin(rad)
        r_mag = r_amp / 1.25
        sep_amp = 0.26 * r_mag
        dx = np.zeros_like(t); dy = np.zeros_like(t); dz = np.zeros_like(t)

        u_p = (t - (-pr)) / 0.095
        ra = gauss(u_p, 0.35, 0.17); la = gauss(u_p, 0.65, 0.18)
        ps = (p_amp / 0.18) * glob["p_gain"]
        dx += (0.082 * ra + 0.105 * la) * ps
        dy += (0.125 * ra + 0.105 * la) * ps
        dz += (0.068 * ra - 0.095 * la) * ps

        u = t / qrs
        w1 = gauss(u, 0.18, 0.070); w2 = gauss(u, 0.35, 0.082); w3 = gauss(u, 0.50, 0.090); w4 = gauss(u, 0.72, 0.082)
        ux2, uy2 = np.cos(rad + 0.34), np.sin(rad + 0.34)
        ux3, uy3 = np.cos(rad - 0.22), np.sin(rad - 0.22)
        dx += w1 * (-0.52 * sep_amp) + w2 * (0.38 * ux2 * r_mag) + w3 * (1.28 * ux3 * r_mag) + w4 * ((-0.30 * ux - 0.14 * uy) * r_mag * glob["w4_s"])
        dy += w1 * (-0.20 * sep_amp) + w2 * (0.38 * uy2 * r_mag) + w3 * (1.28 * uy3 * r_mag) + w4 * ((-0.34 * uy + 0.10 * ux) * r_mag * glob["w4_s"])
        dz += w1 * (glob["w1_z"] * sep_amp) + w2 * (glob["w2_z"] * r_mag) + w3 * (glob["w3_z"] * r_mag) + w4 * (-0.18 * r_mag * glob["w4_s"])

        w_rvh = gauss(u, vu, 0.105)
        dx += (vdx * r_mag) * w_rvh
        dy += (vdy * r_mag) * w_rvh
        dz += (vdz * r_mag) * w_rvh

        sr = (t - qrs * 0.90) / qtc
        t_sig = np.where(sr < glob["t_ctr"], glob["t_sig_l"], glob["t_sig_r"])
        t_env = np.exp(-0.5 * ((sr - glob["t_ctr"]) / np.maximum(1e-4, t_sig)) ** 2)
        dx += 0.16 * t_env; dy += 0.14 * t_env; dz += -0.22 * t_env
        return align_and_baseline(project_3d(dx, dy, dz))

    def loss_fn(p):
        sim = synth_rvh(p)
        mr, rmse, _ = mean_pearson_and_rmse(target_q50, sim)
        return rmse + 0.25 * (1.0 - mr)

    res = optimize.minimize(loss_fn, x0, method="L-BFGS-B", bounds=bounds)
    opt = res.x
    sim = synth_rvh(opt)
    mr, rmse, per = mean_pearson_and_rmse(target_q50, sim)
    names = ["rvhDx", "rvhDy", "rvhDz", "rvhU", "rvhAxis"]
    out = {n: float(round(v, 3)) for n, v in zip(names, opt)}
    print(f"  Optimized RVH: mean r={mr:.3f}, RMSE={rmse:.4f} mV | V1 r={per[6]:.3f}, I r={per[0]:.3f}, V5 r={per[10]:.3f}")
    print("   ", out)
    return out


if __name__ == "__main__":
    arr_f18 = np.load(os.path.join(CACHE_DIR, "ptbxl_cache_f18.npz"), allow_pickle=True)
    meta_f18 = json.load(open(os.path.join(CACHE_DIR, "ptbxl_cache_f18.json"), "r", encoding="utf-8"))

    afib_opt = optimize_afib_gamma(arr_f18)
    glob_opt = optimize_normal_dipole(arr_f18, meta_f18)
    lbbb_opt = optimize_lbbb(arr_f18, glob_opt)
    rbbb_opt = optimize_rbbb(arr_f18, glob_opt)
    rvh_opt = optimize_rvh(arr_f18, glob_opt)

    all_opt = {
        "afib": afib_opt,
        "global_dipole": glob_opt,
        "lbbb": lbbb_opt,
        "rbbb": rbbb_opt,
        "rvh": rvh_opt,
    }
    out_path = os.path.join(OUT_DIR, "optimal_params_f18.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_opt, f, indent=2)
    print("\nSaved mathematically optimal F1-8 parameters to:", out_path)
