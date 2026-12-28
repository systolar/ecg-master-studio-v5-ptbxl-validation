import ast
import json
import os
import warnings
import numpy as np
import pandas as pd
import wfdb
from scipy import optimize, signal

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3")
CACHE_DIR = os.path.join(BASE_DIR, "outputs", "ptbxl_cache")
SIM_V42 = os.path.join(BASE_DIR, "outputs", "sim_v42_calibrated")
OUT_DIR = os.path.join(BASE_DIR, "outputs", "v50_research")
os.makedirs(OUT_DIR, exist_ok=True)

LEADS_PTB = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
LEADS_SIM = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
FS = 500
PRE_SMP, POST_SMP = 125, 225
WIN_LEN = PRE_SMP + POST_SMP
SQRT3_HALF = np.sqrt(3.0) * 0.5


def compute_dipole_projection_ceiling(arr_f18, meta_f18):
    """
    Theoretical Rank-3 Dipole Ceiling:
    Since ANY 3D cardiac dipole model produces 12 leads as V(t) = D(t) @ P  (where D is Nx3 and P is 3x12),
    the MAXIMUM possible 12-lead correlation ANY 3D dipole model (with fixed 3x12 matrix P) can achieve
    against PTB-XL median beat Y(t) is obtained by projecting Y(t) onto the 3D column space of P!
    Let's compare:
      (a) v4.2 current fixed torso matrix P_v42
      (b) Kors-style empirically calibrated torso matrix P_kors (exact Einthoven/Goldberger limb leads + fitted V1-V6!)
      (c) Unconstrained Rank-3 SVD ceiling per condition (absolute physical limit of a single 3D dipole!)
    """
    print("\n=== 1. 3D DIPOLE PHYSICS CEILING & TORSO TRANSFER MATRIX CALIBRATION (FOLDS 1-8) ===")
    P_limb = np.array([
        [1.0,  0.5, -0.5, -0.75, +0.75, 0.0],
        [0.0,  SQRT3_HALF, SQRT3_HALF, -0.5 * SQRT3_HALF, -0.5 * SQRT3_HALF, SQRT3_HALF],
        [0.0,  0.0,  0.0,  0.0,   0.0,  0.0],
    ])  # (3, 6) EXACT Einthoven & Goldberger!

    P_prec_v42 = np.array([
        [-0.38, +0.12, +0.52, +0.94, +1.22, +1.14],
        [-0.05, +0.05, +0.20, +0.34, +0.38, +0.34],
        [+0.92, +1.08, +1.02, +0.76, +0.36, -0.14],
    ])  # (3, 6)
    P_v42 = np.hstack([P_limb, P_prec_v42])  # (3, 12)

    # Fit optimal precordial torso matrix P_prec_v50 jointly on Folds 1-8 across diverse major conditions
    fit_keys = ["PURE_NORM", "LVH", "CLBBB", "CRBBB_PURE", "LAFB_PURE", "LPFB", "BIFASC", "RVH", "AMI_CHRONIC", "IMI_ACUTE", "NSTEMI_STD", "WPW"]
    Y_stack = []
    for k in fit_keys:
        if f"{k}_q50" in arr_f18:
            y = arr_f18[f"{k}_q50"].copy()
            y -= np.median(y[-20:, :], axis=0, keepdims=True)
            Y_stack.append(y)
    Y_all = np.vstack(Y_stack)  # (K*350, 12)

    # First recover exact Dx, Dy from the 6 limb leads via least squares on P_limb[:2, :]
    # Then find optimal 3rd orthogonal dipole component Dz via SVD of residual on V1..V6!
    P_xy = P_limb[:2, :]  # (2, 6)
    D_xy = Y_all[:, :6] @ np.linalg.pinv(P_xy)  # (M, 2) exact frontal dipole (Dx, Dy)
    # Fit precordial X, Y contributions via OLS
    W_xy = np.linalg.lstsq(D_xy, Y_all[:, 6:], rcond=None)[0]  # (2, 6)
    res_prec = Y_all[:, 6:] - D_xy @ W_xy  # (M, 6) pure anterior-posterior residual!
    U, S, Vt = np.linalg.svd(res_prec, full_matrices=False)
    # Orient Z so V2 is positive (anterior = +Z)
    z_vec = Vt[0, :]
    if z_vec[1] < 0:
        z_vec = -z_vec
    # Normalize z_vec so max |z_vec| ~ 1.08 (matching v4.2 Z scale)
    z_vec = z_vec * (1.08 / np.max(np.abs(z_vec)))

    P_prec_v50 = np.vstack([W_xy, z_vec])  # (3, 6)
    P_v50 = np.hstack([P_limb, P_prec_v50])

    print("  Current v4.2 Precordial Matrix (V1..V6):")
    print("    LeadX:", np.round(P_prec_v42[0], 3).tolist())
    print("    LeadY:", np.round(P_prec_v42[1], 3).tolist())
    print("    LeadZ:", np.round(P_prec_v42[2], 3).tolist())
    print("  Empirically Fitted v5.0 Kors-Style Precordial Matrix (Folds 1-8):")
    print("    LeadX:", np.round(P_prec_v50[0], 3).tolist())
    print("    LeadY:", np.round(P_prec_v50[1], 3).tolist())
    print("    LeadZ:", np.round(P_prec_v50[2], 3).tolist())

    # Compare Rank-3 reconstruction ceiling for all 35 conditions under P_v42 vs P_v50!
    def recon_r(Y, P):
        D = Y @ np.linalg.pinv(P)
        Yhat = D @ P
        rs = [np.corrcoef(Y[:, j], Yhat[:, j])[0, 1] if np.std(Y[:, j]) > 1e-6 else 1.0 for j in range(12)]
        return float(np.mean(rs))

    r42_list, r50_list = [], []
    print(f"\n  {'PTB_KEY':12s} | {'3D-Ceiling(P_v42)':17s} | {'3D-Ceiling(P_v50)':17s} | {'Gain':7s}")
    print("  " + "-" * 62)
    for k in meta_f18.keys():
        if f"{k}_q50" not in arr_f18:
            continue
        Y = arr_f18[f"{k}_q50"].copy()
        Y -= np.median(Y[-20:, :], axis=0, keepdims=True)
        c42 = recon_r(Y, P_v42)
        c50 = recon_r(Y, P_v50)
        r42_list.append(c42)
        r50_list.append(c50)
        print(f"  {k:12s} | {c42:17.4f} | {c50:17.4f} | {c50-c42:+7.4f}")

    print(f"\n  MEAN 3D-DIPOLE CEILING ACROSS ALL 35 CONDITIONS:")
    print(f"    Fixed P_v42 matrix : {np.mean(r42_list):.4f} (min={np.min(r42_list):.3f})")
    print(f"    Kors  P_v50 matrix : {np.mean(r50_list):.4f} (min={np.min(r50_list):.3f})")
    return P_prec_v50


def compute_real_human_ceiling(df_f18, arr_f18, meta_f18):
    """For 10 representative conditions, compute real human inter-patient r vs class median on Folds 1-8."""
    print("\n=== 2. REAL HUMAN INTER-PATIENT CEILING (INDIVIDUAL PTB-XL PATIENTS vs CLASS MEDIAN) ===")
    import neurokit2 as nk
    d = df_f18["scp_codes_dict"]
    st1 = df_f18["infarction_stadium1"].fillna("")
    sample_specs = [
        ("PURE_NORM", d.apply(lambda x: "NORM" in x and x["NORM"] >= 80.0 and len(x) <= 2 and "SR" in x)),
        ("LVH", d.apply(lambda x: "LVH" in x and x["LVH"] >= 50.0 and "CLBBB" not in x)),
        ("CLBBB", d.apply(lambda x: "CLBBB" in x and x["CLBBB"] >= 50.0)),
        ("CRBBB_PURE", d.apply(lambda x: "CRBBB" in x and x["CRBBB"] >= 50.0 and "LAFB" not in x)),
        ("LAFB_PURE", d.apply(lambda x: "LAFB" in x and x["LAFB"] >= 50.0 and "CRBBB" not in x)),
        ("RVH", d.apply(lambda x: "RVH" in x and x["RVH"] >= 50.0)),
        ("IMI_ACUTE", (d.apply(lambda x: "IMI" in x and x["IMI"] >= 50.0) & st1.isin(["Stadium I", "Stadium I-II"])) | d.apply(lambda x: "INJIN" in x and x["INJIN"] >= 50.0)),
        ("AMI_ACUTE", (d.apply(lambda x: ("AMI" in x and x["AMI"] >= 50.0) or ("ASMI" in x and x["ASMI"] >= 50.0)) & st1.isin(["Stadium I", "Stadium I-II"])) | d.apply(lambda x: "INJAS" in x and x["INJAS"] >= 50.0)),
        ("AFLT", d.apply(lambda x: "AFLT" in x)),
        ("PACE", d.apply(lambda x: "PACE" in x and x["PACE"] >= 50.0)),
    ]
    sos = signal.butter(3, [5.0, 22.0], btype="bandpass", fs=FS, output="sos")
    out = {}
    for key, mask in sample_specs:
        sub = df_f18[mask]
        if len(sub) > 40:
            sub = sub.sample(n=40, random_state=7)
        q50 = arr_f18[f"{key}_q50"].copy()
        q50 -= np.median(q50[-20:, :], axis=0, keepdims=True)
        pat_rs = []
        for _, row in sub.iterrows():
            sig, meta = wfdb.rdsamp(os.path.join(DATA_DIR, row["filename_hr"]))
            sig_ord = np.column_stack([sig[:, meta["sig_name"].index(ld)] for ld in LEADS_PTB])
            bp = signal.sosfiltfilt(sos, sig_ord, axis=0)
            bp_rms = np.sqrt(np.mean(bp ** 2, axis=1))
            env = np.convolve(bp_rms, np.ones(25) / 25.0, mode="same")
            _, info = nk.ecg_peaks(nk.ecg_clean(env, sampling_rate=FS), sampling_rate=FS)
            rps = np.array(info["ECG_R_Peaks"], dtype=int)
            beats = []
            for p in rps:
                lo, hi = max(0, p - 20), min(len(bp_rms), p + 21)
                rp = lo + int(np.argmax(bp_rms[lo:hi]))
                if rp - PRE_SMP >= 0 and rp + POST_SMP <= sig_ord.shape[0]:
                    seg = sig_ord[rp - PRE_SMP : rp + POST_SMP, :].copy()
                    seg -= np.median(seg[-20:, :], axis=0, keepdims=True)
                    beats.append(seg)
            if not beats:
                continue
            mb = np.median(np.stack(beats, axis=0), axis=0)
            rs = [np.corrcoef(q50[:, k], mb[:, k])[0, 1] if np.std(mb[:, k]) > 1e-6 else 0.0 for k in range(12)]
            pat_rs.append(float(np.mean(rs)))
        med_h, q25_h, q75_h = float(np.median(pat_rs)), float(np.percentile(pat_rs, 25)), float(np.percentile(pat_rs, 75))
        out[key] = {"median_human_r": med_h, "iqr": [q25_h, q75_h], "n_sampled": len(pat_rs)}
        print(f"  {key:12s} (n={len(pat_rs):2d}): Real Human vs Class Median r = {med_h:.3f} (IQR {q25_h:.3f} - {q75_h:.3f})")
    return out


if __name__ == "__main__":
    arr_f18 = np.load(os.path.join(CACHE_DIR, "ptbxl_cache_f18.npz"), allow_pickle=True)
    meta_f18 = json.load(open(os.path.join(CACHE_DIR, "ptbxl_cache_f18.json"), "r", encoding="utf-8"))
    P_v50 = compute_dipole_projection_ceiling(arr_f18, meta_f18)

    df = pd.read_csv(os.path.join(DATA_DIR, "ptbxl_database.csv"), index_col="ecg_id")
    df["scp_codes_dict"] = df["scp_codes"].apply(ast.literal_eval)
    df_f18 = df[df["strat_fold"].between(1, 8)]
    human_ceil = compute_real_human_ceiling(df_f18, arr_f18, meta_f18)

    with open(os.path.join(OUT_DIR, "v50_physics_ceiling.json"), "w", encoding="utf-8") as f:
        json.dump({"P_prec_v50": P_v50.tolist(), "human_ceiling": human_ceil}, f, indent=2)
