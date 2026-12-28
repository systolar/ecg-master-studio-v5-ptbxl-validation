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
SIM_V50 = os.path.join(BASE_DIR, "outputs", "sim_v50_kors_vcg")
FIG_DIR = os.path.join(BASE_DIR, "outputs", "paper_figures_v50")
OV_DIR = os.path.join(FIG_DIR, "overlays_v50")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(OV_DIR, exist_ok=True)

LEADS_SIM = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
PRECORDIAL = ["V1", "V2", "V3", "V4", "V5", "V6"]
FS = 500
PRE_SMP, POST_SMP = 125, 225
WIN_LEN = PRE_SMP + POST_SMP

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
            base = np.median(seg[-20:, :], axis=0, keepdims=True)
            seg -= base
            beats.append(seg)
    med_beat = np.median(np.stack(beats, axis=0), axis=0)
    c = PRE_SMP
    qrs_prec = med_beat[c - 30 : c + 45, 6:12]
    s_prec = med_beat[c : c + 50, 6:12]
    r_v16 = np.max(qrs_prec, axis=0)
    s_v16 = np.abs(np.minimum(0.0, np.min(s_prec, axis=0)))
    sokolow = float(s_v16[0] + max(r_v16[4], r_v16[5]))
    return {"med_beat": med_beat, "r_v16": r_v16, "s_v16": s_v16, "sokolow": sokolow}


def lag_aligned_metrics(ptb_q50, sim_beat, max_lag=18):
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

    ra, rmsea, pera = at_lag(best_lag)
    return ra, best_lag * 1000.0 / FS, rmsea, pera


def plot_12lead_overlay_v50(ptb_q25, ptb_q50, ptb_q75, sim_v41, sim_v50, title, out_path, per_v50):
    t_ms = (np.arange(WIN_LEN) - PRE_SMP) * 1000.0 / FS
    off = np.median(ptb_q50[-20:, :], axis=0, keepdims=True)
    q25, q50, q75 = ptb_q25 - off, ptb_q50 - off, ptb_q75 - off
    fig, axes = plt.subplots(3, 4, figsize=(14.5, 8.6), dpi=300, sharex=True)
    for idx, ax in enumerate(axes.flat):
        ld = LEADS_SIM[idx]
        ax.fill_between(t_ms, q25[:, idx], q75[:, idx], color="#38bdf8", alpha=0.25, label="PTB-XL Fold 10 IQR")
        ax.plot(t_ms, q50[:, idx], color="#0369a1", lw=1.8, label="PTB-XL Fold 10 Median")
        ax.plot(t_ms, sim_v41[:, idx], color="#f97316", lw=1.1, ls=":", alpha=0.8, label="v4.1 Baseline")
        ax.plot(t_ms, sim_v50[:, idx], color="#059669", lw=1.6, ls="--", label="v5.0 Kors-VCG")
        ax.axhline(0, color="gray", lw=0.5, alpha=0.5)
        ax.axvline(0, color="gray", lw=0.5, ls=":", alpha=0.5)
        ax.set_title(f"{ld}  (v5.0 r={per_v50[ld]:.2f})", fontsize=9.5, fontweight="bold")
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


def check_72_cases(sim_dir):
    max_e, max_g, ok, tot = 0.0, 0.0, 0, 0
    for fn in sorted(os.listdir(sim_dir)):
        if not fn.startswith("sim_") or not fn.endswith(".csv"):
            continue
        tot += 1
        cid = fn[4:-4]
        df = pd.read_csv(os.path.join(sim_dir, fn))
        vals = df[LEADS_SIM].values
        e = float(np.max(np.abs(df["II"] - (df["I"] + df["III"]))))
        g = float(np.max(np.abs(df["aVR"] + df["aVL"] + df["aVF"])))
        max_e, max_g = max(max_e, e), max(max_g, g)
        p2p = float(df["II"].max() - df["II"].min())
        if np.all(np.isfinite(vals)) and e < 1e-4 and g < 1e-4 and (p2p > 0.001 if cid != "asystole" else p2p < 0.05):
            ok += 1
    return {"passed": ok, "total": tot, "max_einthoven_mv": max_e, "max_goldberger_mv": max_g}


if __name__ == "__main__":
    arr_f10 = np.load(os.path.join(CACHE_DIR, "ptbxl_cache_f10.npz"), allow_pickle=True)
    meta_f10 = json.load(open(os.path.join(CACHE_DIR, "ptbxl_cache_f10.json"), "r", encoding="utf-8"))

    print("=== STRICT UNSEEN FOLD-10 PROGRESSION: v4.1 -> v4.2 -> v5.0 (Kors-VCG) ===")
    rows = []
    for app_id, ptb_key, domain, desc in CONDITION_SPECS:
        m = meta_f10.get(ptb_key, {})
        if m.get("n_used", 0) == 0:
            continue
        s41 = extract_sim_features(pd.read_csv(os.path.join(SIM_V41, f"sim_{app_id}.csv"))[LEADS_SIM].values)
        s42 = extract_sim_features(pd.read_csv(os.path.join(SIM_V42, f"sim_{app_id}.csv"))[LEADS_SIM].values)
        s50 = extract_sim_features(pd.read_csv(os.path.join(SIM_V50, f"sim_{app_id}.csv"))[LEADS_SIM].values)
        q25, q50, q75 = arr_f10[f"{ptb_key}_q25"], arr_f10[f"{ptb_key}_q50"], arr_f10[f"{ptb_key}_q75"]

        r41, lag41, e41, _ = lag_aligned_metrics(q50, s41["med_beat"])
        r42, lag42, e42, _ = lag_aligned_metrics(q50, s42["med_beat"])
        r50, lag50, e50, per50 = lag_aligned_metrics(q50, s50["med_beat"])

        r_mae_41 = float(np.mean(np.abs(np.array(m["r_v1_v6_mean"]) - s41["r_v16"])))
        s_mae_41 = float(np.mean(np.abs(np.array(m["s_v1_v6_mean"]) - s41["s_v16"])))
        r_mae_50 = float(np.mean(np.abs(np.array(m["r_v1_v6_mean"]) - s50["r_v16"])))
        s_mae_50 = float(np.mean(np.abs(np.array(m["s_v1_v6_mean"]) - s50["s_v16"])))

        rows.append({
            "domain": domain, "app_id": app_id, "ptb_key": ptb_key, "desc": desc, "n_f10": m["n_used"],
            "r_v41": r41, "r_v42": r42, "r_v50": r50, "delta_r_50_41": r50 - r41,
            "rmse_v41": e41, "rmse_v42": e42, "rmse_v50": e50,
            "r_mae_v41": r_mae_41, "r_mae_v50": r_mae_50,
            "s_mae_v41": s_mae_41, "s_mae_v50": s_mae_50,
            "r_v16_v41": s41["r_v16"].tolist(), "s_v16_v41": s41["s_v16"].tolist(),
            "r_v16_v50": s50["r_v16"].tolist(), "s_v16_v50": s50["s_v16"].tolist(),
            "sokolow_ptb": m["sokolow_lyon_median"], "sokolow_v50": s50["sokolow"],
            "per_lead_r_v50": per50,
        })

        if ptb_key in ["PURE_NORM", "LVH", "CLBBB", "CRBBB_PURE", "RVH", "RAO_RAE", "IMI_ACUTE", "AMI_ACUTE", "AMI_CHRONIC", "NSTEMI_STD", "WPW", "PACE"]:
            b41 = np.roll(s41["med_beat"], int(round(lag41 * FS / 1000.0)), axis=0)
            b50 = np.roll(s50["med_beat"], int(round(lag50 * FS / 1000.0)), axis=0)
            plot_12lead_overlay_v50(
                q25, q50, q75, b41, b50,
                f"[Unseen Fold 10] {desc} (n={m['n_used']}) | Mean r: v4.1={r41:.3f} -> v5.0={r50:.3f} | RMSE: {e41:.3f} -> {e50:.3f} mV",
                os.path.join(OV_DIR, f"overlay_v50_{ptb_key}.png"),
                per50
            )

    print(f"{'DOMAIN':13s} | {'CONDITION':28s} | {'N10':3s} | {'v4.1':6s} | {'v4.2':6s} | {'v5.0':6s} | {'Δ(50-41)':8s} | {'E41':5s} | {'E50':5s}")
    print("-" * 102)
    for x in rows:
        print(f"{x['domain']:13s} | {x['desc']:28s} | {x['n_f10']:3d} | {x['r_v41']:6.3f} | {x['r_v42']:6.3f} | {x['r_v50']:6.3f} | {x['delta_r_50_41']:+8.3f} | {x['rmse_v41']:5.3f} | {x['rmse_v50']:5.3f}")

    r41 = np.array([x["r_v41"] for x in rows])
    r42 = np.array([x["r_v42"] for x in rows])
    r50 = np.array([x["r_v50"] for x in rows])
    e41 = np.array([x["rmse_v41"] for x in rows])
    e50 = np.array([x["rmse_v50"] for x in rows])
    large_mask = np.array([x["n_f10"] >= 15 for x in rows])

    _, p_r = stats.wilcoxon(r50, r41, alternative="greater")
    _, p_e = stats.wilcoxon(e50, e41, alternative="less")

    print("\n=== AGGREGATE UNSEEN FOLD-10 BENCHMARK ===")
    print(f"  ALL 35 CONDITIONS   : r v4.1={np.mean(r41):.3f} -> v4.2={np.mean(r42):.3f} -> v5.0={np.mean(r50):.3f} (median {np.median(r50):.3f}) | Improved {int(np.sum(r50>r41))}/35 | Wilcoxon p={p_r:.2e}")
    print(f"  ALL 35 RMSE (mV)    : v4.1={np.mean(e41):.3f} -> v5.0={np.mean(e50):.3f} (-{100*(1-np.mean(e50)/np.mean(e41)):.1f}%) | Improved {int(np.sum(e50<e41))}/35 | Wilcoxon p={p_e:.2e}")
    print(f"  LARGE COHORTS (n>=15, {int(large_mask.sum())} conds): r v4.1={np.mean(r41[large_mask]):.3f} -> v5.0={np.mean(r50[large_mask]):.3f} (median {np.median(r50[large_mask]):.3f}) | RMSE={np.mean(e50[large_mask]):.3f} mV")

    # Fig 2: Precordial V1-V6 Progression v4.1 vs v5.0 on unseen Fold 10
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.9), dpi=300)
    for ax, key, title in zip(axes, ["PURE_NORM", "LVH"], ["Normal Sinus Rhythm (Fold 10, n=655)", "LV Hypertrophy (Fold 10, n=175)"]):
        m = meta_f10[key]
        row = [x for x in rows if x["ptb_key"] == key][0]
        x = np.arange(6)
        ax.errorbar(x - 0.12, m["r_v1_v6_mean"], yerr=m["r_v1_v6_sd"], fmt="-o", capsize=4, color="#0284c7", label="PTB-XL F10 R (mean±SD)")
        ax.plot(x, row["r_v16_v41"], ":^", color="#f97316", lw=1.6, label=f"v4.1 R (MAE={row['r_mae_v41']:.2f})")
        ax.plot(x + 0.12, row["r_v16_v50"], "-s", color="#059669", lw=2.2, label=f"v5.0 R (MAE={row['r_mae_v50']:.2f})")
        ax.errorbar(x - 0.12, -np.array(m["s_v1_v6_mean"]), yerr=m["s_v1_v6_sd"], fmt="--o", capsize=4, color="#38bdf8", alpha=0.8, label="PTB-XL F10 -S (mean±SD)")
        ax.plot(x, -np.array(row["s_v16_v41"]), ":v", color="#fb923c", lw=1.5, label=f"v4.1 -S (MAE={row['s_mae_v41']:.2f})")
        ax.plot(x + 0.12, -np.array(row["s_v16_v50"]), "--d", color="#10b981", lw=2.2, label=f"v5.0 -S (MAE={row['s_mae_v50']:.2f})")
        ax.axhline(0, color="gray", lw=0.7, alpha=0.5)
        ax.set_xticks(x); ax.set_xticklabels(PRECORDIAL)
        ax.set_title(title); ax.set_ylabel("Amplitude (mV)"); ax.grid(True, alpha=0.2); ax.legend(fontsize=7.5, ncol=2)
    fig.suptitle("Precordial R/S Progression (V1-V6): v4.1 Baseline vs. v5.0 Kors-VCG on Unseen PTB-XL Fold 10", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_precordial_rs_v50.png"))
    plt.close(fig)

    # Fig 3: All 35 Conditions Dumbbell v4.1 vs v5.0 on unseen Fold 10
    ordered = sorted(rows, key=lambda d: (d["domain"], d["r_v50"]))
    y = np.arange(len(ordered))
    fig, ax = plt.subplots(figsize=(11.0, 11.4), dpi=300)
    for i, item in enumerate(ordered):
        col = "#059669" if item["r_v50"] >= item["r_v41"] else "#dc2626"
        ax.plot([item["r_v41"], item["r_v50"]], [i, i], color=col, lw=2.2, alpha=0.85)
    ax.scatter([d["r_v41"] for d in ordered], y, color="#f97316", s=45, zorder=5, label="v4.1 Baseline")
    ax.scatter([d["r_v50"] for d in ordered], y, color="#059669", s=55, zorder=6, label="v5.0 Kors-VCG")
    ax.axvline(0.90, color="#0284c7", ls="--", lw=1.0, alpha=0.5, label="r = 0.90 reference")
    ax.set_yticks(y)
    ax.set_yticklabels([f"[{d['domain'][:4]}] {d['desc']} (n={d['n_f10']})" for d in ordered], fontsize=8.5)
    ax.set_xlabel("12-Lead Average-Beat Pearson Correlation (r) on Unseen PTB-XL Fold 10")
    ax.set_title(f"Comprehensive 35-Condition Hold-Out Validation (Unseen PTB-XL Fold 10)\nMean r: v4.1={np.mean(r41):.3f} -> v5.0={np.mean(r50):.3f} | Large Cohorts (n>=15): {np.mean(r50[large_mask]):.3f} (Wilcoxon p={p_r:.2e})", fontsize=10.5)
    ax.set_xlim(0.0, 1.03)
    ax.grid(True, axis="x", alpha=0.25)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig3_all35_v41_vs_v50.png"))
    plt.close(fig)

    safety = check_72_cases(SIM_V50)
    print(f"\n=== 72-CASE SAFETY & PHYSICS AUDIT (v5.0) ===")
    print(f"  Passed: {safety['passed']}/{safety['total']} | Max Einthoven={safety['max_einthoven_mv']:.2e} mV | Max Goldberger={safety['max_goldberger_mv']:.2e} mV")

    out_json = os.path.join(FIG_DIR, "final_v50_holdout_f10.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "aggregate_f10": {
                "mean_r_v41": float(np.mean(r41)), "mean_r_v42": float(np.mean(r42)), "mean_r_v50": float(np.mean(r50)),
                "median_r_v50": float(np.median(r50)), "mean_r_v50_large_n15": float(np.mean(r50[large_mask])),
                "median_r_v50_large_n15": float(np.median(r50[large_mask])),
                "mean_rmse_v41": float(np.mean(e41)), "mean_rmse_v50": float(np.mean(e50)),
                "improved_r_count": int(np.sum(r50 > r41)), "improved_rmse_count": int(np.sum(e50 < e41)),
                "wilcoxon_r_p": float(p_r), "wilcoxon_rmse_p": float(p_e),
            },
            "conditions_f10": rows,
            "safety_72_v50": safety,
        }, f, indent=2)
    print("Saved v5.0 hold-out evaluation to:", out_json)
