import json
import os
import warnings
import numpy as np
import pandas as pd
import neurokit2 as nk
from scipy import signal, stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(BASE_DIR, "outputs", "ptbxl_cache")
SIM_V41 = os.path.join(BASE_DIR, "outputs", "sim_v41_baseline")
SIM_V42 = os.path.join(BASE_DIR, "outputs", "sim_v42_calibrated")
FIG_DIR = os.path.join(BASE_DIR, "outputs", "paper_figures")
OV_DIR = os.path.join(FIG_DIR, "overlays_v42")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(OV_DIR, exist_ok=True)

LEADS_SIM = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
PRECORDIAL = ["V1", "V2", "V3", "V4", "V5", "V6"]
FS = 500
PRE_SMP, POST_SMP = 125, 225
WIN_LEN = PRE_SMP + POST_SMP

# Import CONDITION_SPECS & helpers cleanly
CONDITION_SPECS = [
    ("nsr", "PURE_NORM", "Rhythm", "Normal Sinus Rhythm"),
    ("sinus_bradycardia", "SBRAD", "Rhythm", "Sinus Bradycardia"),
    ("sinus_tachycardia", "STACH", "Rhythm", "Sinus Tachycardia"),
    ("sinus_arrhythmia", "SARRH", "Rhythm", "Sinus Arrhythmia"),
    ("afib", "AFIB", "Rhythm", "Atrial Fibrillation"),
    ("aflutter", "AFLT", "Rhythm", "Atrial Flutter"),
    ("svt_avnrt", "SVT_ALL", "Rhythm", "SVT / AVNRT"),
    ("pac_frequent", "PAC", "Rhythm", "Frequent PACs"),
    ("av_block_1", "1AVB", "Conduction", "1st-Deg AV Block"),
    ("mobitz_1", "2AVB", "Conduction", "2nd-Deg AV Block"),
    ("av_block_3", "3AVB", "Conduction", "3rd-Deg Complete Heart Block"),
    ("rbbb", "CRBBB_PURE", "Conduction", "Complete RBBB"),
    ("lbbb", "CLBBB", "Conduction", "Complete LBBB"),
    ("lafb", "LAFB_PURE", "Conduction", "Left Anterior Fascicular Block"),
    ("lpfb", "LPFB", "Conduction", "Left Posterior Fascicular Block"),
    ("bifascicular_block", "BIFASC", "Conduction", "Bifascicular Block"),
    ("trifascicular_block", "TRIFASC", "Conduction", "Trifascicular Block"),
    ("wpw", "WPW", "Conduction", "WPW Syndrome"),
    ("lvh_strain", "LVH", "Hypertrophy", "LV Hypertrophy (LVH)"),
    ("rvh", "RVH", "Hypertrophy", "RV Hypertrophy (RVH)"),
    ("lae_p_mitrale", "LAO_LAE", "Hypertrophy", "Left Atrial Enlargement"),
    ("rae_p_pulmonale", "RAO_RAE", "Hypertrophy", "Right Atrial Enlargement"),
    ("hocm", "SEHYP", "Hypertrophy", "Septal Hypertrophy / HOCM"),
    ("stemi_inferior", "IMI_ACUTE", "MI_Ischemia", "Acute Inferior MI"),
    ("stemi_anterior", "AMI_ACUTE", "MI_Ischemia", "Acute Anterior MI"),
    ("old_anterior_mi", "AMI_CHRONIC", "MI_Ischemia", "Chronic Anterior MI"),
    ("ext_ant_stemi", "ALMI_ACUTE", "MI_Ischemia", "Acute Anterolateral MI"),
    ("stemi_lateral", "LMI_ALL", "MI_Ischemia", "Lateral MI / Injury"),
    ("stemi_posterior", "PMI_ALL", "MI_Ischemia", "Posterior MI"),
    ("nstemi_subendo", "NSTEMI_STD", "MI_Ischemia", "NSTEMI / ST Depression"),
    ("long_qt", "LNGQT", "Repolarization", "Long QT Syndrome"),
    ("low_voltage", "LVOLT", "Repolarization", "Diffuse Low Voltage"),
    ("digoxin_effect", "DIG", "Repolarization", "Digoxin Effect"),
    ("pvc_bigeminy", "BIGU", "Ectopy_Pacing", "PVC Bigeminy"),
    ("vvi_pacemaker", "PACE", "Ectopy_Pacing", "VVI Pacemaker"),
]


def detect_r_peaks_rms(sig_12, fs=FS):
    # Pan-Tompkins QRS passband (5-22 Hz): suppresses low-freq P/T waves (e.g., P-Pulmonale) AND 3ms high-freq pacemaker spikes!
    sos = signal.butter(3, [5.0, 22.0], btype="bandpass", fs=fs, output="sos")
    bp = signal.sosfiltfilt(sos, sig_12, axis=0)
    bp_rms = np.sqrt(np.mean(bp ** 2, axis=1))
    win = max(3, int(0.050 * fs))
    env = np.convolve(bp_rms, np.ones(win) / win, mode="same")
    cleaned = nk.ecg_clean(env, sampling_rate=fs, method="neurokit")
    _, info = nk.ecg_peaks(cleaned, sampling_rate=fs, method="neurokit")
    r_peaks = np.array(info["ECG_R_Peaks"], dtype=int)
    refined = []
    half = int(0.040 * fs)
    n = len(bp_rms)
    for p in r_peaks:
        lo, hi = max(0, p - half), min(n, p + half + 1)
        refined.append(lo + int(np.argmax(bp_rms[lo:hi])))
    return np.array(refined, dtype=int)


def extract_sim_features(sig_12, fs=FS):
    r_peaks = detect_r_peaks_rms(sig_12, fs)
    beats = []
    for rp in r_peaks:
        if rp - PRE_SMP >= 0 and rp + POST_SMP <= sig_12.shape[0]:
            seg = sig_12[rp - PRE_SMP : rp + POST_SMP, :].copy()
            # Use quiet TP segment (last 40ms of window, +410..+450ms) so P-wave in LBBB/1AVB doesn't offset baseline
            base = np.median(seg[-20:, :], axis=0, keepdims=True)
            seg -= base
            beats.append(seg)
    med_beat = np.median(np.stack(beats, axis=0), axis=0)
    c = PRE_SMP
    qrs_prec = med_beat[c - 30 : c + 45, 6:12]
    s_prec = med_beat[c : c + 50, 6:12]
    r_v16 = np.max(qrs_prec, axis=0)
    s_v16 = np.abs(np.minimum(0.0, np.min(s_prec, axis=0)))
    qrs_i = float(np.sum(med_beat[c - 22 : c + 30, 0]))
    qrs_avf = float(np.sum(med_beat[c - 22 : c + 30, 5]))
    axis_deg = float(np.degrees(np.arctan2(qrs_avf, qrs_i)))
    rr = np.diff(r_peaks) / float(fs)
    hr = 60.0 / float(np.mean(rr)) if len(rr) > 0 else np.nan
    sokolow = float(s_v16[0] + max(r_v16[4], r_v16[5]))
    limb_p2p = float(np.mean(np.max(med_beat[c - 35 : c + 50, 0:3], axis=0) - np.min(med_beat[c - 35 : c + 50, 0:3], axis=0)))
    return {
        "med_beat": med_beat,
        "r_v16": r_v16,
        "s_v16": s_v16,
        "axis_deg": axis_deg,
        "hr": hr,
        "sokolow": sokolow,
        "limb_p2p": limb_p2p,
    }


def lag_aligned_metrics(ptb_q50, sim_beat, max_lag=15):
    # Re-baseline ptb_q50 with TP segment too for apples-to-apples RMSE
    p50 = ptb_q50 - np.median(ptb_q50[-20:, :], axis=0, keepdims=True)
    best_lag, best_m = 0, -2.0
    for lag in range(-max_lag, max_lag + 1):
        aa, bb = (p50, sim_beat) if lag == 0 else ((p50[lag:], sim_beat[:-lag]) if lag > 0 else (p50[:lag], sim_beat[-lag:]))
        rs = [np.corrcoef(aa[:, k], bb[:, k])[0, 1] if (np.std(aa[:, k]) > 1e-6 and np.std(bb[:, k]) > 1e-6) else 0.0 for k in range(12)]
        m = float(np.mean(rs))
        if m > best_m:
            best_m, best_lag = m, lag

    def at_lag(lag):
        aa, bb = (p50, sim_beat) if lag == 0 else ((p50[lag:], sim_beat[:-lag]) if lag > 0 else (p50[:lag], sim_beat[-lag:]))
        per = {}
        rmses = []
        for k, ld in enumerate(LEADS_SIM):
            per[ld] = float(np.corrcoef(aa[:, k], bb[:, k])[0, 1]) if (np.std(aa[:, k]) > 1e-6 and np.std(bb[:, k]) > 1e-6) else 0.0
            rmses.append(float(np.sqrt(np.mean((aa[:, k] - bb[:, k]) ** 2))))
        return float(np.mean(list(per.values()))), float(np.mean(rmses)), per

    r0, rmse0, _ = at_lag(0)
    ra, rmsea, pera = at_lag(best_lag)
    return r0, ra, best_lag * 1000.0 / FS, rmse0, rmsea, pera


def plot_12lead_overlay_clean(ptb_q25, ptb_q50, ptb_q75, sim_beat_v41, sim_beat_v42, title, out_path, per_r_v42):
    t_ms = (np.arange(WIN_LEN) - PRE_SMP) * 1000.0 / FS
    # Re-baseline PTB-XL curves consistently
    off = np.median(ptb_q50[-20:, :], axis=0, keepdims=True)
    q25, q50, q75 = ptb_q25 - off, ptb_q50 - off, ptb_q75 - off
    fig, axes = plt.subplots(3, 4, figsize=(14.5, 8.6), dpi=300, sharex=True)
    for idx, ax in enumerate(axes.flat):
        ld = LEADS_SIM[idx]
        ax.fill_between(t_ms, q25[:, idx], q75[:, idx], color="#38bdf8", alpha=0.25, label="PTB-XL Fold 10 IQR")
        ax.plot(t_ms, q50[:, idx], color="#0369a1", lw=1.7, label="PTB-XL Fold 10 Median")
        ax.plot(t_ms, sim_beat_v41[:, idx], color="#f97316", lw=1.1, ls=":", alpha=0.85, label="v4.1 Baseline")
        ax.plot(t_ms, sim_beat_v42[:, idx], color="#059669", lw=1.6, ls="--", label="v4.2 Calibrated")
        ax.axhline(0, color="gray", lw=0.5, alpha=0.5)
        ax.axvline(0, color="gray", lw=0.5, ls=":", alpha=0.5)
        ax.set_title(f"{ld}  (v4.2 r={per_r_v42[ld]:.2f})", fontsize=9.5, fontweight="bold")
        ax.grid(True, alpha=0.2)
        if idx >= 8:
            ax.set_xlabel("Time rel. R-peak (ms)", fontsize=8.5)
        if idx % 4 == 0:
            ax.set_ylabel("mV", fontsize=8.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.985)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.948), ncol=4, fontsize=9, frameon=True)
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(out_path)
    plt.close(fig)


def eval_afib_f10(arr_f10):
    ptb_rr = arr_f10["AFIB_rr_all"]
    ptb_norm = arr_f10["AFIB_rr_norm"]
    ptb_cv = arr_f10["AFIB_cv_rr"]
    ptb_rmssd = arr_f10["AFIB_rmssd"]

    def summarize(sim_dir):
        df = pd.read_csv(os.path.join(sim_dir, "afib_rr_cohort.csv"))
        d0 = df[df["mode"] == "default_hr"]
        sw = df[df["mode"] == "hr_sweep"]
        raw = d0["rr_s"].values
        norm_def, cvs_def, rmssds_def, sd1_def, sd2_def = [], [], [], [], []
        rr_n, rr_n1 = [], []
        for _, g in d0.groupby("seed"):
            r = g["rr_s"].values
            if len(r) >= 4:
                norm_def.extend((r / np.mean(r)).tolist())
                cvs_def.append(100.0 * np.std(r, ddof=1) / np.mean(r))
                diffs = np.diff(r)
                rmssds_def.append(float(np.sqrt(np.mean(diffs ** 2)) * 1000.0))
                sd1_def.append(float(np.std(diffs, ddof=1) / np.sqrt(2.0) * 1000.0))
                sd2_def.append(float(np.sqrt(max(1e-9, 2.0 * np.var(r, ddof=1) - 0.5 * np.var(diffs, ddof=1))) * 1000.0))
                rr_n.extend(r[:-1].tolist())
                rr_n1.extend(r[1:].tolist())

        norm_sw, cvs_sw = [], []
        for _, g in sw.groupby(["target_hr", "seed"]):
            r = g["rr_s"].values
            if len(r) >= 4:
                norm_sw.extend((r / np.mean(r)).tolist())
                cvs_sw.append(100.0 * np.std(r, ddof=1) / np.mean(r))

        ks_raw, p_raw = stats.ks_2samp(ptb_rr, raw)
        ks_nd, p_nd = stats.ks_2samp(ptb_norm, np.array(norm_def))
        ks_ns, p_ns = stats.ks_2samp(ptb_norm, np.array(norm_sw))
        _, p_cv = stats.mannwhitneyu(ptb_cv, cvs_def, alternative="two-sided")
        return {
            "n_rr": int(len(raw)),
            "rr_mean": float(np.mean(raw)),
            "rr_sd": float(np.std(raw)),
            "ks_raw_D": float(ks_raw),
            "ks_raw_p": float(p_raw),
            "ks_norm_def_D": float(ks_nd),
            "ks_norm_def_p": float(p_nd),
            "ks_norm_sweep_D": float(ks_ns),
            "ks_norm_sweep_p": float(p_ns),
            "cv_median": float(np.median(cvs_def)),
            "cv_sweep_median": float(np.median(cvs_sw)),
            "cv_mw_p": float(p_cv),
            "rmssd_median": float(np.median(rmssds_def)),
            "sd1_median_ms": float(np.median(sd1_def)),
            "sd2_median_ms": float(np.median(sd2_def)),
            "raw_arr": raw,
            "norm_arr": np.array(norm_sw),
            "rr_n": np.array(rr_n[:1200]),
            "rr_n1": np.array(rr_n1[:1200]),
        }

    s41 = summarize(SIM_V41)
    s42 = summarize(SIM_V42)

    # Plot Fig 1: 3-panel AFib figure
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=300)
    bins_raw = np.linspace(0.25, 1.65, 32)
    axes[0].hist(ptb_rr, bins=bins_raw, density=True, alpha=0.5, color="#0284c7", edgecolor="white", label=f"PTB-XL F10 (n={len(ptb_rr)})")
    axes[0].hist(s41["raw_arr"], bins=bins_raw, density=True, histtype="step", lw=1.8, ls="--", color="#f97316", label=f"v4.1 (D={s41['ks_raw_D']:.3f})")
    axes[0].hist(s42["raw_arr"], bins=bins_raw, density=True, alpha=0.45, color="#10b981", edgecolor="white", label=f"v4.2 (D={s42['ks_raw_D']:.3f})")
    axes[0].set_title("(A) Raw AFib RR Distribution (Fold 10)")
    axes[0].set_xlabel("RR Interval (s)"); axes[0].set_ylabel("Density")
    axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.2)

    bins_n = np.linspace(0.4, 1.8, 32)
    axes[1].hist(ptb_norm, bins=bins_n, density=True, alpha=0.5, color="#0284c7", edgecolor="white", label=f"PTB-XL F10 (CV={np.median(ptb_cv):.1f}%)")
    axes[1].hist(s41["norm_arr"], bins=bins_n, density=True, histtype="step", lw=1.8, ls="--", color="#f97316", label=f"v4.1 Sweep (D={s41['ks_norm_sweep_D']:.3f}, CV={s41['cv_sweep_median']:.1f}%)")
    axes[1].hist(s42["norm_arr"], bins=bins_n, density=True, alpha=0.45, color="#10b981", edgecolor="white", label=f"v4.2 Sweep (D={s42['ks_norm_sweep_D']:.3f}, CV={s42['cv_sweep_median']:.1f}%)")
    axes[1].set_title("(B) Normalized Within-Patient RR (RR / Mean RR)")
    axes[1].set_xlabel("Normalized RR"); axes[1].set_ylabel("Density")
    axes[1].legend(fontsize=7.8); axes[1].grid(True, alpha=0.2)

    # Panel C: Poincare plot
    axes[2].scatter(s41["rr_n"][:600], s41["rr_n1"][:600], s=8, alpha=0.35, color="#f97316", label="v4.1 Baseline")
    axes[2].scatter(s42["rr_n"][:600], s42["rr_n1"][:600], s=8, alpha=0.35, color="#10b981", label="v4.2 Calibrated")
    axes[2].plot([0.3, 1.4], [0.3, 1.4], "k--", lw=0.8, alpha=0.5)
    axes[2].set_xlim(0.25, 1.45); axes[2].set_ylim(0.25, 1.45)
    axes[2].set_title("(C) AFib Poincare Plot (RR_n vs RR_n+1)")
    axes[2].set_xlabel("RR_n (s)"); axes[2].set_ylabel("RR_n+1 (s)")
    axes[2].legend(fontsize=8); axes[2].grid(True, alpha=0.2)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig1_afib_poincare_and_rr.png"))
    plt.close(fig)

    for k in ("raw_arr", "norm_arr", "rr_n", "rr_n1"):
        del s41[k]; del s42[k]
    return {
        "ptb_f10_n_rr": int(len(ptb_rr)),
        "ptb_f10_rr_mean": float(np.mean(ptb_rr)),
        "ptb_f10_rr_sd": float(np.std(ptb_rr)),
        "ptb_f10_cv_median": float(np.median(ptb_cv)),
        "ptb_f10_rmssd_median": float(np.median(ptb_rmssd)),
        "v41": s41,
        "v42": s42,
    }


def run_72_case_safety_audit(sim_dir):
    checks = []
    max_e, max_g = 0.0, 0.0
    n_ok = 0
    for fn in sorted(os.listdir(sim_dir)):
        if not fn.startswith("sim_") or not fn.endswith(".csv"):
            continue
        cid = fn[4:-4]
        df = pd.read_csv(os.path.join(sim_dir, fn))
        vals = df[LEADS_SIM].values
        finite = bool(np.all(np.isfinite(vals)))
        e_err = float(np.max(np.abs(df["II"] - (df["I"] + df["III"]))))
        g_err = float(np.max(np.abs(df["aVR"] + df["aVL"] + df["aVF"])))
        max_e = max(max_e, e_err)
        max_g = max(max_g, g_err)
        p2p_ii = float(df["II"].max() - df["II"].min())
        p2p_v1 = float(df["V1"].max() - df["V1"].min())
        p2p_v5 = float(df["V5"].max() - df["V5"].min())
        passed = finite and e_err < 1e-4 and g_err < 1e-4 and (p2p_ii > 0.001 if cid != "asystole" else p2p_ii < 0.05)
        if passed:
            n_ok += 1
        checks.append({"id": cid, "passed": passed, "p2p_II": round(p2p_ii, 3), "p2p_V1": round(p2p_v1, 3), "p2p_V5": round(p2p_v5, 3)})
    return {"total_cases": len(checks), "passed": n_ok, "max_einthoven_mv": max_e, "max_goldberger_mv": max_g, "cases": checks}


if __name__ == "__main__":
    arr_f10 = np.load(os.path.join(CACHE_DIR, "ptbxl_cache_f10.npz"), allow_pickle=True)
    meta_f10 = json.load(open(os.path.join(CACHE_DIR, "ptbxl_cache_f10.json"), "r", encoding="utf-8"))

    print("=== 1. STRICT UNSEEN FOLD-10 BEFORE vs. AFTER EVALUATION (ALL 35 CONDITIONS) ===")
    comp_rows = []
    for app_id, ptb_key, domain, desc in CONDITION_SPECS:
        m = meta_f10.get(ptb_key, {})
        if m.get("n_used", 0) == 0:
            continue
        s41 = extract_sim_features(pd.read_csv(os.path.join(SIM_V41, f"sim_{app_id}.csv"))[LEADS_SIM].values)
        s42 = extract_sim_features(pd.read_csv(os.path.join(SIM_V42, f"sim_{app_id}.csv"))[LEADS_SIM].values)
        q25, q50, q75 = arr_f10[f"{ptb_key}_q25"], arr_f10[f"{ptb_key}_q50"], arr_f10[f"{ptb_key}_q75"]

        r0_41, ra_41, lag_41, rmse0_41, rmsea_41, per_41 = lag_aligned_metrics(q50, s41["med_beat"])
        r0_42, ra_42, lag_42, rmse0_42, rmsea_42, per_42 = lag_aligned_metrics(q50, s42["med_beat"])

        r_mae_41 = float(np.mean(np.abs(np.array(m["r_v1_v6_mean"]) - s41["r_v16"])))
        s_mae_41 = float(np.mean(np.abs(np.array(m["s_v1_v6_mean"]) - s41["s_v16"])))
        r_mae_42 = float(np.mean(np.abs(np.array(m["r_v1_v6_mean"]) - s42["r_v16"])))
        s_mae_42 = float(np.mean(np.abs(np.array(m["s_v1_v6_mean"]) - s42["s_v16"])))

        comp_rows.append({
            "domain": domain, "app_id": app_id, "ptb_key": ptb_key, "desc": desc, "n_f10": m["n_used"],
            "r_v41": ra_41, "r_v42": ra_42, "delta_r": ra_42 - ra_41,
            "rmse_v41": rmsea_41, "rmse_v42": rmsea_42, "delta_rmse": rmsea_42 - rmsea_41,
            "r_mae_v41": r_mae_41, "r_mae_v42": r_mae_42,
            "s_mae_v41": s_mae_41, "s_mae_v42": s_mae_42,
            "sokolow_ptb": m["sokolow_lyon_median"], "sokolow_v41": s41["sokolow"], "sokolow_v42": s42["sokolow"],
            "r_v16_v41": s41["r_v16"].tolist(), "s_v16_v41": s41["s_v16"].tolist(),
            "r_v16_v42": s42["r_v16"].tolist(), "s_v16_v42": s42["s_v16"].tolist(),
            "per_lead_r_v42": per_42,
        })

        if ptb_key in ["PURE_NORM", "LVH", "CRBBB_PURE", "CLBBB", "RVH", "RAO_RAE", "IMI_ACUTE", "AMI_CHRONIC", "LAFB_PURE", "BIFASC", "WPW", "DIG"]:
            b41 = np.roll(s41["med_beat"], int(round(lag_41 * FS / 1000.0)), axis=0)
            b42 = np.roll(s42["med_beat"], int(round(lag_42 * FS / 1000.0)), axis=0)
            plot_12lead_overlay_clean(
                q25, q50, q75, b41, b42,
                f"[Unseen Fold 10] {desc} (n={m['n_used']}) | Mean r: v4.1={ra_41:.3f} -> v4.2={ra_42:.3f}",
                os.path.join(OV_DIR, f"overlay_v42_{ptb_key}.png"),
                per_42
            )

    r41_arr = np.array([x["r_v41"] for x in comp_rows])
    r42_arr = np.array([x["r_v42"] for x in comp_rows])
    e41_arr = np.array([x["rmse_v41"] for x in comp_rows])
    e42_arr = np.array([x["rmse_v42"] for x in comp_rows])
    _, p_wilcox_r = stats.wilcoxon(r42_arr, r41_arr, alternative="greater")
    _, p_wilcox_e = stats.wilcoxon(e42_arr, e41_arr, alternative="less")

    print(f"{'DOMAIN':13s} | {'CONDITION':28s} | {'N10':3s} | {'r v4.1':6s} | {'r v4.2':6s} | {'Δr':6s} | {'RMSE41':6s} | {'RMSE42':6s}")
    print("-" * 94)
    for x in comp_rows:
        print(f"{x['domain']:13s} | {x['desc']:28s} | {x['n_f10']:3d} | {x['r_v41']:6.3f} | {x['r_v42']:6.3f} | {x['delta_r']:+6.3f} | {x['rmse_v41']:6.3f} | {x['rmse_v42']:6.3f}")

    n_imp_r = int(np.sum(r42_arr > r41_arr))
    n_imp_e = int(np.sum(e42_arr < e41_arr))
    print("\n=== AGGREGATE FOLD-10 SUMMARY ACROSS ALL 35 CONDITIONS ===")
    print(f"  Mean 12-Lead Pearson r : v4.1 = {np.mean(r41_arr):.3f} (med {np.median(r41_arr):.3f}) -> v4.2 = {np.mean(r42_arr):.3f} (med {np.median(r42_arr):.3f}) | Improved: {n_imp_r}/35 | Wilcoxon p = {p_wilcox_r:.3e}")
    print(f"  Mean 12-Lead RMSE (mV) : v4.1 = {np.mean(e41_arr):.3f} -> v4.2 = {np.mean(e42_arr):.3f} | Improved: {n_imp_e}/35 | Wilcoxon p = {p_wilcox_e:.3e}")

    # Plot Fig 2: Precordial V1-V6 Progression Before vs After on Fold 10 (NORM & LVH)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.9), dpi=300)
    for ax, key, title in zip(axes, ["PURE_NORM", "LVH"], ["Normal Sinus Rhythm (Fold 10, n=655)", "LV Hypertrophy (Fold 10, n=175)"]):
        m = meta_f10[key]
        row = [x for x in comp_rows if x["ptb_key"] == key][0]
        x = np.arange(6)
        ax.errorbar(x - 0.12, m["r_v1_v6_mean"], yerr=m["r_v1_v6_sd"], fmt="-o", capsize=4, color="#0284c7", label="PTB-XL F10 R (mean±SD)")
        ax.plot(x, row["r_v16_v41"], ":^", color="#f97316", lw=1.6, label=f"v4.1 R (MAE={row['r_mae_v41']:.2f})")
        ax.plot(x + 0.12, row["r_v16_v42"], "-s", color="#059669", lw=2.0, label=f"v4.2 R (MAE={row['r_mae_v42']:.2f})")
        ax.errorbar(x - 0.12, -np.array(m["s_v1_v6_mean"]), yerr=m["s_v1_v6_sd"], fmt="--o", capsize=4, color="#38bdf8", alpha=0.8, label="PTB-XL F10 -S (mean±SD)")
        ax.plot(x, -np.array(row["s_v16_v41"]), ":v", color="#fb923c", lw=1.5, label=f"v4.1 -S (MAE={row['s_mae_v41']:.2f})")
        ax.plot(x + 0.12, -np.array(row["s_v16_v42"]), "--d", color="#10b981", lw=2.0, label=f"v4.2 -S (MAE={row['s_mae_v42']:.2f})")
        ax.axhline(0, color="gray", lw=0.7, alpha=0.5)
        ax.set_xticks(x); ax.set_xticklabels(PRECORDIAL)
        ax.set_title(title); ax.set_ylabel("Amplitude (mV)"); ax.grid(True, alpha=0.2); ax.legend(fontsize=7.5, ncol=2)
    fig.suptitle("Precordial R-Wave & S-Wave Progression: Before (v4.1) vs. After (v4.2) on Unseen PTB-XL Fold 10", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_precordial_rs_progression.png"))
    plt.close(fig)

    # Plot Fig 3: Dumbbell chart of ALL 35 conditions Before vs After on Fold 10
    ordered = sorted(comp_rows, key=lambda d: (d["domain"], d["r_v42"]))
    y = np.arange(len(ordered))
    fig, ax = plt.subplots(figsize=(10.5, 11.2), dpi=300)
    for i, item in enumerate(ordered):
        col = "#059669" if item["r_v42"] >= item["r_v41"] else "#dc2626"
        ax.plot([item["r_v41"], item["r_v42"]], [i, i], color=col, lw=2.0, alpha=0.8)
    ax.scatter([d["r_v41"] for d in ordered], y, color="#f97316", s=45, zorder=5, label="v4.1 Baseline")
    ax.scatter([d["r_v42"] for d in ordered], y, color="#059669", s=50, zorder=6, label="v4.2 Calibrated")
    ax.set_yticks(y)
    ax.set_yticklabels([f"[{d['domain'][:4]}] {d['desc']} (n={d['n_f10']})" for d in ordered], fontsize=8.5)
    ax.set_xlabel("12-Lead Average-Beat Pearson Correlation (r) on Unseen PTB-XL Fold 10")
    ax.set_title(f"Comprehensive 35-Condition Validation (Unseen PTB-XL Fold 10)\nMean r: v4.1={np.mean(r41_arr):.3f} -> v4.2={np.mean(r42_arr):.3f} (Improved {n_imp_r}/35, Wilcoxon p={p_wilcox_r:.2e})", fontsize=11)
    ax.set_xlim(0.0, 1.02)
    ax.grid(True, axis="x", alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig3_all35_before_vs_after.png"))
    plt.close(fig)

    # AFib deep eval on Fold 10
    afib_res = eval_afib_f10(arr_f10)
    print("\n=== 2. DEEP AFIB VALIDATION ON UNSEEN FOLD 10 (n=152 PATIENTS) ===")
    print(f"  PTB-XL F10 (n={afib_res['ptb_f10_n_rr']} RRs): mean={afib_res['ptb_f10_rr_mean']:.3f}+/-{afib_res['ptb_f10_rr_sd']:.3f}s | CV_med={afib_res['ptb_f10_cv_median']:.1f}% | RMSSD={afib_res['ptb_f10_rmssd_median']:.0f}ms")
    print(f"  v4.1 Base  (n={afib_res['v41']['n_rr']} RRs): mean={afib_res['v41']['rr_mean']:.3f}+/-{afib_res['v41']['rr_sd']:.3f}s | KS_raw={afib_res['v41']['ks_raw_D']:.3f} | KS_norm_sweep={afib_res['v41']['ks_norm_sweep_D']:.3f} | CV_sweep={afib_res['v41']['cv_sweep_median']:.1f}%")
    print(f"  v4.2 Cal   (n={afib_res['v42']['n_rr']} RRs): mean={afib_res['v42']['rr_mean']:.3f}+/-{afib_res['v42']['rr_sd']:.3f}s | KS_raw={afib_res['v42']['ks_raw_D']:.3f} | KS_norm_sweep={afib_res['v42']['ks_norm_sweep_D']:.3f} (p={afib_res['v42']['ks_norm_sweep_p']:.3f}) | CV_sweep={afib_res['v42']['cv_sweep_median']:.1f}% | RMSSD={afib_res['v42']['rmssd_median']:.0f}ms")

    # 72-case safety audit on v4.2
    safety = run_72_case_safety_audit(SIM_V42)
    print(f"\n=== 3. 72-CASE APP SAFETY & PHYSICS AUDIT (v4.2) ===")
    print(f"  Passed: {safety['passed']}/{safety['total_cases']} | Max Einthoven={safety['max_einthoven_mv']:.2e} mV | Max Goldberger={safety['max_goldberger_mv']:.2e} mV")

    final_json = {
        "aggregate_f10": {
            "n_conditions": len(comp_rows),
            "mean_r_v41": float(np.mean(r41_arr)),
            "median_r_v41": float(np.median(r41_arr)),
            "mean_r_v42": float(np.mean(r42_arr)),
            "median_r_v42": float(np.median(r42_arr)),
            "improved_r_count": n_imp_r,
            "wilcoxon_r_p": float(p_wilcox_r),
            "mean_rmse_v41": float(np.mean(e41_arr)),
            "mean_rmse_v42": float(np.mean(e42_arr)),
            "improved_rmse_count": n_imp_e,
            "wilcoxon_rmse_p": float(p_wilcox_e),
        },
        "conditions_f10": comp_rows,
        "afib_f10": afib_res,
        "safety_72_v42": safety,
    }
    out_json = os.path.join(FIG_DIR, "final_holdout_f10_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(final_json, f, indent=2)
    print("Saved final hold-out Fold-10 results & publication figures to:", FIG_DIR)
