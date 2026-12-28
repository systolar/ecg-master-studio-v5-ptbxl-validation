import argparse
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
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MultipleLocator

warnings.filterwarnings("ignore")

# Top-journal clinical publication styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "axes.labelcolor": "#1e293b",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "legend.framealpha": 0.94,
    "legend.edgecolor": "#cbd5e1",
    "savefig.dpi": 300,
    "savefig.facecolor": "white",
})

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASES_JSON = os.path.join(BASE_DIR, "snapshots", "v5.0_kors_vcg", "cases_db.json")
CACHE_DIR = os.path.join(BASE_DIR, "outputs", "ptbxl_cache")
SIM_V41 = os.path.join(BASE_DIR, "outputs", "sim_v41_baseline")
SIM_V42 = os.path.join(BASE_DIR, "outputs", "sim_v42_calibrated")
SIM_V50 = os.path.join(BASE_DIR, "outputs", "sim_v50_kors_vcg")
V50_RES = os.path.join(BASE_DIR, "outputs", "v50_research")
OUT_ROOT = os.path.join(BASE_DIR, "outputs", "paper_figures_v50")
MAIN_DIR = os.path.join(OUT_ROOT, "main_figures")
ALL35_DIR = os.path.join(OUT_ROOT, "overlays_all_35")
os.makedirs(MAIN_DIR, exist_ok=True)
os.makedirs(ALL35_DIR, exist_ok=True)

LEADS_SIM = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
# Standard AHA/ESC clinical 3x4 anatomical 12-lead layout
CLINICAL_GRID_LEADS = [
    "I",   "aVR", "V1", "V4",
    "II",  "aVL", "V2", "V5",
    "III", "aVF", "V3", "V6",
]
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

DOMAIN_SHORT = {
    "Rhythm": "Rhythm",
    "Conduction": "Cond.",
    "Hypertrophy": "Hypert.",
    "MI_Ischemia": "MI/Isch.",
    "Repolarization": "Repol.",
    "Ectopy_Pacing": "Pace/Ect.",
}

# Colorblind-safe clinical publication palette
C_PTB = "#0369a1"
C_IQR = "#38bdf8"
C_V41 = "#ea580c"
C_V42 = "#7c3aed"
C_V50 = "#059669"


def save_both(fig, stem):
    fig.savefig(os.path.join(MAIN_DIR, stem + ".png"), dpi=300)
    fig.savefig(os.path.join(MAIN_DIR, stem + ".pdf"))
    plt.close(fig)


def r_badge_colors(r_val):
    if r_val >= 0.85:
        return "#ecfdf5", "#065f46", "#a7f3d0"
    elif r_val >= 0.65:
        return "#fffbeb", "#92400e", "#fde68a"
    return "#fef2f2", "#991b1b", "#fecaca"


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


def extract_sim(sig_12):
    r_peaks = detect_r_peaks_rms(sig_12, FS)
    beats = []
    for rp in r_peaks:
        if rp - PRE_SMP >= 0 and rp + POST_SMP <= sig_12.shape[0]:
            seg = sig_12[rp - PRE_SMP : rp + POST_SMP, :].copy()
            seg -= np.median(seg[-20:, :], axis=0, keepdims=True)
            beats.append(seg)
    mb = np.median(np.stack(beats, axis=0), axis=0)
    c = PRE_SMP
    r_v16 = np.max(mb[c - 30 : c + 45, 6:12], axis=0)
    s_v16 = np.abs(np.minimum(0.0, np.min(mb[c : c + 50, 6:12], axis=0)))
    return mb, r_v16, s_v16


def best_lag_and_metrics(ptb_q50, sim_beat, max_lag=18):
    p50 = ptb_q50 - np.median(ptb_q50[-20:, :], axis=0, keepdims=True)
    best_lag, best_m = 0, -2.0
    for lag in range(-max_lag, max_lag + 1):
        aa, bb = (p50, sim_beat) if lag == 0 else ((p50[lag:], sim_beat[:-lag]) if lag > 0 else (p50[:lag], sim_beat[-lag:]))
        rs = [np.corrcoef(aa[:, k], bb[:, k])[0, 1] if (np.std(aa[:, k]) > 1e-6 and np.std(bb[:, k]) > 1e-6) else 0.0 for k in range(12)]
        m = float(np.mean(rs))
        if m > best_m:
            best_m, best_lag = m, lag
    aa, bb = (p50, sim_beat) if best_lag == 0 else ((p50[best_lag:], sim_beat[:-best_lag]) if best_lag > 0 else (p50[:best_lag], sim_beat[-best_lag:]))
    per = {}
    rmses = []
    for k, ld in enumerate(LEADS_SIM):
        per[ld] = float(np.corrcoef(aa[:, k], bb[:, k])[0, 1]) if (np.std(aa[:, k]) > 1e-6 and np.std(bb[:, k]) > 1e-6) else 0.0
        rmses.append(float(np.sqrt(np.mean((aa[:, k] - bb[:, k]) ** 2))))
    return float(np.mean(list(per.values()))), best_lag, float(np.mean(rmses)), per


def plot_single_12lead_overlay(idx_num, ptb_key, desc, n_f10, q25, q50, q75, b41, b42, b50, r41, r42, r50, e41, e50, per50):
    t_ms = (np.arange(WIN_LEN) - PRE_SMP) * 1000.0 / FS
    off = np.median(q50[-20:, :], axis=0, keepdims=True)
    p25, p50, p75 = q25 - off, q50 - off, q75 - off
    fig, axes = plt.subplots(3, 4, figsize=(15.2, 9.2), dpi=300, sharex=True)
    for cell_idx, (ax, ld) in enumerate(zip(axes.flat, CLINICAL_GRID_LEADS)):
        k = LEADS_SIM.index(ld)
        ax.fill_between(t_ms, p25[:, k], p75[:, k], color=C_IQR, alpha=0.25, label="PTB-XL Fold 10 IQR")
        ax.plot(t_ms, p50[:, k], color=C_PTB, lw=1.85, label="PTB-XL Fold 10 Median")
        ax.plot(t_ms, b41[:, k], color=C_V41, lw=1.0, ls=":", alpha=0.82, label="v4.1 Baseline")
        ax.plot(t_ms, b42[:, k], color=C_V42, lw=1.05, ls="-.", alpha=0.72, label="v4.2 Param-Cal")
        ax.plot(t_ms, b50[:, k], color=C_V50, lw=1.65, ls="--", label="v5.0 Kors-VCG")
        ax.axhline(0, color="#64748b", lw=0.55, alpha=0.45)
        ax.axvline(0, color="#94a3b8", lw=0.55, ls=":", alpha=0.50)
        ax.xaxis.set_major_locator(MultipleLocator(200))
        ax.xaxis.set_minor_locator(MultipleLocator(40))
        ax.grid(True, which="major", color="#cbd5e1", lw=0.55, alpha=0.55)
        ax.grid(True, which="minor", color="#e2e8f0", lw=0.30, alpha=0.40)
        ax.set_xlim(-250, 450)
        ax.set_title(ld, loc="left", fontsize=9.8, fontweight="bold", color="#0f172a", pad=4)
        bg, fg, ec = r_badge_colors(per50[ld])
        ax.text(
            0.99, 1.045, f"v5.0 r = {per50[ld]:.2f}", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8.0, fontweight="bold", color=fg,
            bbox=dict(boxstyle="round,pad=0.20", facecolor=bg, edgecolor=ec, lw=0.7),
        )
        if cell_idx >= 8:
            ax.set_xlabel("Time rel. R-peak (ms)", fontsize=8.5)
        if cell_idx % 4 == 0:
            ax.set_ylabel("Amplitude (mV)", fontsize=8.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(
        f"S{idx_num:02d}. {desc} — Unseen PTB-XL Fold 10 (n={n_f10})  |  "
        f"12-Lead r: v4.1={r41:.3f} → v4.2={r42:.3f} → v5.0={r50:.3f}  |  RMSE: {e41:.3f} → {e50:.3f} mV",
        fontsize=11.3, fontweight="bold", color="#0f172a", y=0.978
    )
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.942), ncol=5, fontsize=8.5, frameon=True)
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.065, top=0.875, wspace=0.22, hspace=0.32)
    out_png = os.path.join(ALL35_DIR, f"S{idx_num:02d}_{ptb_key}.png")
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def make_fig1_coverage_and_domains(rows, total_cases):
    """Fig 1: 72-case library breakdown (35 PTB-XL validated across 6 domains vs 37 rare/emergency gap)."""
    domains = ["Rhythm", "Conduction", "MI_Ischemia", "Hypertrophy", "Repolarization", "Ectopy_Pacing"]
    dom_labels = ["Sinus & SV\nRhythms", "Conduction\nBlocks & WPW", "MI &\nIschemia", "Chamber\nHypertrophy", "Repolarization\n& Drugs", "Ectopy &\nPacing"]
    counts = [sum(1 for r in rows if r["domain"] == d) for d in domains]
    f10_recs = [sum(r["n_f10"] for r in rows if r["domain"] == d) for d in domains]
    n_val = len(rows)
    n_gap = max(0, total_cases - n_val)
    total_f10 = sum(f10_recs)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.9), dpi=300, gridspec_kw={"width_ratios": [1.08, 1.42]})
    sizes = [n_val, n_gap]
    labels = [
        f"PTB-XL Validated\n({n_val} conditions, {100.0*n_val/total_cases:.1f}%)\nAcross 6 Clinical Domains",
        f"Rare / Emergency Gap\n({n_gap} conditions, {100.0*n_gap/total_cases:.1f}%)\nAbsent in PTB-XL\n(Brugada, TdP, VFib,\nDe Winter, HyperK, Osborn)"
    ]
    colors = [C_V50, "#64748b"]
    ax1.pie(
        sizes, labels=labels, colors=colors, startangle=90, radius=0.92,
        labeldistance=1.10,
        wedgeprops=dict(width=0.38, edgecolor="white", lw=2.2),
        textprops=dict(fontsize=8.3, color="#1e293b")
    )
    ax1.text(0, 0, f"{total_cases} Cases\nCatalog", ha="center", va="center", fontsize=11.0, fontweight="bold", color="#0f172a")
    ax1.set_title(f"(A) ECG Master Studio {total_cases}-Case Validation Coverage", fontsize=10.8, pad=8)

    x = np.arange(len(domains))
    bars = ax2.bar(x, counts, color=C_PTB, alpha=0.90, width=0.56, edgecolor="#075985", lw=0.7)
    for b, cnt, nrec in zip(bars, counts, f10_recs):
        ax2.text(
            b.get_x() + b.get_width() / 2, cnt + 0.28,
            f"{cnt} conds\n(n={nrec} F10)",
            ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0f172a"
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(dom_labels, fontsize=8.5)
    ax2.set_ylabel("Validated Conditions (count)", fontsize=9.2)
    ax2.set_ylim(0, max(counts) + 2.8)
    ax2.set_title(f"(B) {n_val} Validated Conditions & Unseen Fold-10 Records (Total n={total_f10:,})", fontsize=10.8, pad=8)
    ax2.grid(True, axis="y", color="#cbd5e1", alpha=0.45)

    fig.subplots_adjust(left=0.05, right=0.98, bottom=0.14, top=0.88, wspace=0.22)
    save_both(fig, "fig1_study_design_and_coverage")


def make_fig2_afib(arr_f10):
    ptb_rr = arr_f10["AFIB_rr_all"]
    ptb_norm = arr_f10["AFIB_rr_norm"]
    ptb_cv = arr_f10["AFIB_cv_rr"]

    def load_af(sim_dir):
        df = pd.read_csv(os.path.join(sim_dir, "afib_rr_cohort.csv"))
        d0 = df[df["mode"] == "default_hr"]
        sw = df[df["mode"] == "hr_sweep"]
        raw = d0["rr_s"].values
        norm_sw, cvs_sw, rr_n, rr_n1 = [], [], [], []
        for _, g in sw.groupby(["target_hr", "seed"]):
            r = g["rr_s"].values
            if len(r) >= 4:
                norm_sw.extend((r / np.mean(r)).tolist())
                cvs_sw.append(100.0 * np.std(r, ddof=1) / np.mean(r))
        for _, g in d0.groupby("seed"):
            r = g["rr_s"].values
            if len(r) >= 4:
                rr_n.extend(r[:-1].tolist())
                rr_n1.extend(r[1:].tolist())
        ks_r, _ = stats.ks_2samp(ptb_rr, raw)
        ks_n, _ = stats.ks_2samp(ptb_norm, np.array(norm_sw))
        return raw, np.array(norm_sw), np.median(cvs_sw), ks_r, ks_n, np.array(rr_n[:700]), np.array(rr_n1[:700])

    raw41, norm41, cv41, ksr41, ksn41, rn41, rn1_41 = load_af(SIM_V41)
    raw50, norm50, cv50, ksr50, ksn50, rn50, rn1_50 = load_af(SIM_V50)

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9), dpi=300)
    bins_raw = np.linspace(0.25, 1.65, 32)
    axes[0].hist(ptb_rr, bins=bins_raw, density=True, alpha=0.48, color=C_PTB, edgecolor="white", label=f"PTB-XL Fold 10 (n={len(ptb_rr):,})")
    axes[0].hist(raw41, bins=bins_raw, density=True, histtype="step", lw=1.9, ls="--", color=C_V41, label=f"Baseline v4.1 (α=2.4, KS-D={ksr41:.3f})")
    axes[0].hist(raw50, bins=bins_raw, density=True, alpha=0.46, color=C_V50, edgecolor="white", label=f"Calibrated v4.2 & v5.0 (α=5.0, KS-D={ksr50:.3f})")
    y0_hi = axes[0].get_ylim()[1]
    axes[0].set_ylim(0, y0_hi * 1.26)
    axes[0].set_title("(A) Raw AFib RR Interval Distribution", fontsize=10.5)
    axes[0].set_xlabel("RR Interval (s)"); axes[0].set_ylabel("Probability Density")
    axes[0].legend(fontsize=7.6, loc="upper right"); axes[0].grid(True, alpha=0.22)

    bins_n = np.linspace(0.4, 1.8, 32)
    axes[1].hist(ptb_norm, bins=bins_n, density=True, alpha=0.48, color=C_PTB, edgecolor="white", label=f"PTB-XL Fold 10 (CV={np.median(ptb_cv):.1f}%)")
    axes[1].hist(norm41, bins=bins_n, density=True, histtype="step", lw=1.9, ls="--", color=C_V41, label=f"Baseline v4.1 (D={ksn41:.3f}, CV={cv41:.1f}%)")
    axes[1].hist(norm50, bins=bins_n, density=True, alpha=0.46, color=C_V50, edgecolor="white", label=f"Calibrated v4.2 & v5.0 (D={ksn50:.3f}, CV={cv50:.1f}%)")
    y1_hi = axes[1].get_ylim()[1]
    axes[1].set_ylim(0, y1_hi * 1.28)
    axes[1].set_title("(B) Rate-Normalized Within-Patient RR (RR / Mean RR)", fontsize=10.5)
    axes[1].set_xlabel("Normalized RR Interval"); axes[1].set_ylabel("Probability Density")
    axes[1].legend(fontsize=7.5, loc="upper right"); axes[1].grid(True, alpha=0.22)

    axes[2].scatter(rn41, rn1_41, s=10, alpha=0.34, color=C_V41, label="Baseline v4.1 (rrMin=0.30s, α=2.4)")
    axes[2].scatter(rn50, rn1_50, s=10, alpha=0.38, color=C_V50, label="Calibrated v4.2 & v5.0 (rrMin=0.34s, α=5.0)")
    axes[2].plot([0.28, 1.42], [0.28, 1.42], "k--", lw=0.85, alpha=0.5)
    axes[2].set_xlim(0.25, 1.45); axes[2].set_ylim(0.25, 1.45)
    axes[2].set_title("(C) AFib Poincaré Plot ($\\mathrm{RR}_n$ vs. $\\mathrm{RR}_{n+1}$)", fontsize=10.5)
    axes[2].set_xlabel("$\\mathrm{RR}_n$ (s)"); axes[2].set_ylabel("$\\mathrm{RR}_{n+1}$ (s)")
    axes[2].legend(fontsize=8.0, loc="upper left"); axes[2].grid(True, alpha=0.22)

    fig.tight_layout(pad=1.5)
    save_both(fig, "fig2_afib_rr_and_poincare")


def make_fig3_precordial_ablation(meta_f10, rows):
    """Fig 3 (Option B): Clean V1-V6 precordial R/S progression comparing PTB-XL Fold 10 vs v4.1 Baseline vs v5.0 Kors-VCG."""
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.5), dpi=300)
    panels = [
        ("PURE_NORM", f"(A) Normal Sinus Rhythm (Unseen Fold 10, n={meta_f10['PURE_NORM']['n_used']})"),
        ("LVH", f"(B) LV Hypertrophy (Unseen Fold 10, n={meta_f10['LVH']['n_used']})"),
    ]
    for idx_p, (ax, (key, title)) in enumerate(zip(axes, panels)):
        m = meta_f10[key]
        row = [x for x in rows if x["ptb_key"] == key][0]
        x = np.arange(6)
        ax.errorbar(x - 0.13, m["r_v1_v6_mean"], yerr=m["r_v1_v6_sd"], fmt="-o", capsize=4, color=C_PTB, lw=1.95, label="PTB-XL R (mean ± SD)")
        ax.plot(x, row["r_v16_v41"], ":^", color=C_V41, lw=1.65, ms=6.0, label="v4.1 Baseline R")
        ax.plot(x + 0.13, row["r_v16_v50"], "-s", color=C_V50, lw=2.3, ms=6.0, label="v5.0 Kors-VCG R")

        ax.errorbar(x - 0.13, -np.array(m["s_v1_v6_mean"]), yerr=m["s_v1_v6_sd"], fmt="--o", capsize=4, color=C_IQR, lw=1.75, label="PTB-XL −S (mean ± SD)")
        ax.plot(x, -np.array(row["s_v16_v41"]), ":v", color="#fb923c", lw=1.55, ms=6.0, label="v4.1 Baseline −S")
        ax.plot(x + 0.13, -np.array(row["s_v16_v50"]), "--d", color="#10b981", lw=2.3, ms=6.0, label="v5.0 Kors-VCG −S")

        ax.axhline(0, color="#64748b", lw=0.75, alpha=0.55)
        ax.set_xticks(x); ax.set_xticklabels(PRECORDIAL, fontsize=9.2)
        ax.set_title(title, fontsize=10.5, pad=6)
        ax.set_ylabel("Amplitude (mV)", fontsize=9.2)
        ax.grid(True, alpha=0.22)

        mae_txt = (
            f"R-wave MAE: {row['r_mae_v41']:.2f} → {row['r_mae_v50']:.2f} mV\n"
            f"S-wave MAE: {row['s_mae_v41']:.2f} → {row['s_mae_v50']:.2f} mV"
        )
        ax.text(
            0.97, 0.04, mae_txt, transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8.2, color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.36", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.8)
        )
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin - 0.24 * (ymax - ymin) if idx_p == 1 else ymin - 0.12 * (ymax - ymin), ymax + 0.08 * (ymax - ymin))

    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Precordial R/S Progression Validation: v4.1 Baseline vs. v5.0 Kors-VCG (Unseen PTB-XL Fold 10)", fontsize=12.0, fontweight="bold", y=0.975)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.922), ncol=3, fontsize=8.4, frameon=True)
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.09, top=0.785, wspace=0.18)
    save_both(fig, "fig3_precordial_rs_ablation")


def make_fig4_all35_ablation(rows, human_ceil):
    dom_order = ["Conduction", "Ectopy_Pacing", "Hypertrophy", "MI_Ischemia", "Repolarization", "Rhythm"]
    ordered = sorted(rows, key=lambda d: (dom_order.index(d["domain"]), d["r_v50"]))
    y = np.arange(len(ordered))
    r41 = np.array([x["r_v41"] for x in rows])
    r42 = np.array([x["r_v42"] for x in rows])
    r50 = np.array([x["r_v50"] for x in rows])
    large = np.array([x["n_f10"] >= 15 for x in rows])
    n_imp = int(np.sum(r50 > r41))
    _, p_r = stats.wilcoxon(r50, r41, alternative="greater")

    fig, ax = plt.subplots(figsize=(12.2, 12.2), dpi=300)

    # Subtle alternating domain band shading + horizontal separators
    prev_dom = None
    band_start = 0
    band_idx = 0
    for i, item in enumerate(ordered):
        if prev_dom is not None and item["domain"] != prev_dom:
            if band_idx % 2 == 1:
                ax.axhspan(band_start - 0.5, i - 0.5, color="#f8fafc", zorder=0)
            ax.axhline(i - 0.5, color="#cbd5e1", lw=0.75, ls="-", zorder=1)
            band_start = i
            band_idx += 1
        prev_dom = item["domain"]
    if band_idx % 2 == 1:
        ax.axhspan(band_start - 0.5, len(ordered) - 0.5, color="#f8fafc", zorder=0)

    for i, item in enumerate(ordered):
        lo = min(item["r_v41"], item["r_v42"], item["r_v50"])
        hi = max(item["r_v41"], item["r_v42"], item["r_v50"])
        col = C_V50 if item["r_v50"] >= item["r_v41"] else "#dc2626"
        ax.plot([lo, hi], [i, i], color=col, lw=2.0, alpha=0.70, zorder=3)
        hc = human_ceil.get(item["ptb_key"])
        if hc:
            ax.scatter([hc["median_human_r"]], [i], marker="D", s=36, facecolors="none", edgecolors="#0f172a", lw=1.35, zorder=7)

    ax.scatter([d["r_v41"] for d in ordered], y, color=C_V41, s=46, zorder=4, label=f"v4.1 Heuristic Baseline (mean={np.mean(r41):.3f})")
    ax.scatter([d["r_v42"] for d in ordered], y, color=C_V42, s=44, marker="^", zorder=5, label=f"v4.2 Scalar Param-Cal (mean={np.mean(r42):.3f})")
    ax.scatter([d["r_v50"] for d in ordered], y, color=C_V50, s=60, zorder=6, label=f"v5.0 Kors-VCG (mean={np.mean(r50):.3f}; n ≥ 15: {np.mean(r50[large]):.3f})")
    ax.scatter([], [], marker="D", s=36, facecolors="none", edgecolors="#0f172a", lw=1.35, label="Real Human Inter-Patient LOPO Median (Fold 10)")
    ax.axvline(0.90, color=C_PTB, ls="--", lw=1.05, alpha=0.55)
    ax.text(0.905, -0.78, "r = 0.90", fontsize=8.0, color=C_PTB, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels([f"[{DOMAIN_SHORT[d['domain']]}]  {d['desc']} (n={d['n_f10']})" for d in ordered], fontsize=8.4)
    ax.set_xlabel("12-Lead Average-Beat Pearson Correlation (r) on Unseen PTB-XL Fold 10", fontsize=9.5)
    e41 = np.array([x["rmse_v41"] for x in rows])
    e50 = np.array([x["rmse_v50"] for x in rows])
    pct_red = 100.0 * (1.0 - np.mean(e50) / np.mean(e41))
    fig.suptitle(
        f"35-Condition Ablation Study on Unseen PTB-XL Fold 10: v4.1 → v4.2 → v5.0\n"
        f"Improved {n_imp}/{len(rows)} conditions vs. v4.1 (Wilcoxon p={p_r:.2e}); RMSE reduced {pct_red:.1f}% ({np.mean(e41):.3f} → {np.mean(e50):.3f} mV)",
        fontsize=11.0, fontweight="bold", color="#0f172a", x=0.50, y=0.978
    )
    ax.set_xlim(0.0, 1.03)
    ax.set_ylim(-1.0, len(ordered) - 0.3)
    ax.grid(True, axis="x", color="#cbd5e1", alpha=0.45)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.055), ncol=2, fontsize=8.5, frameon=True)
    fig.subplots_adjust(left=0.31, right=0.975, bottom=0.105, top=0.915)
    save_both(fig, "fig4_all35_ablation_progression")


def make_fig5_torso_and_domains(P_prec_v50, rows):
    P_prec_v42 = np.array([
        [-0.38, +0.12, +0.52, +0.94, +1.22, +1.14],
        [-0.05, +0.05, +0.20, +0.34, +0.38, +0.34],
        [+0.92, +1.08, +1.02, +0.76, +0.36, -0.14],
    ])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2), dpi=300)
    x = np.arange(6)
    ax1.plot(x, P_prec_v42[0], ":o", color=C_V41, lw=1.5, label="Legacy X (L–R, v4.1/4.2)")
    ax1.plot(x, P_prec_v50[0], "-s", color=C_V41, lw=2.3, label="Kors-VCG X (L–R, v5.0)")
    ax1.plot(x, P_prec_v42[1], ":o", color=C_PTB, lw=1.5, label="Legacy Y (I–S, v4.1/4.2)")
    ax1.plot(x, P_prec_v50[1], "-s", color=C_PTB, lw=2.3, label="Kors-VCG Y (I–S, v5.0)")
    ax1.plot(x, P_prec_v42[2], ":o", color=C_V50, lw=1.5, label="Legacy Z (A–P, v4.1/4.2)")
    ax1.plot(x, P_prec_v50[2], "-s", color=C_V50, lw=2.3, label="Kors-VCG Z (A–P, v5.0)")
    ax1.axhline(0, color="#64748b", lw=0.75, alpha=0.55)
    ax1.set_xticks(x); ax1.set_xticklabels(PRECORDIAL, fontsize=9.2)
    ax1.set_ylabel("3D Dipole Projection Weight", fontsize=9.2)
    ax1.set_title("(A) Precordial Thoracic Transfer Matrix (V1–V6)", fontsize=10.8, pad=8)
    ax1.set_ylim(-1.45, 1.48)
    ax1.grid(True, alpha=0.22); ax1.legend(fontsize=7.6, ncol=2, loc="lower right")

    domains = ["Rhythm", "Conduction", "Hypertrophy", "MI_Ischemia", "Repolarization", "Ectopy_Pacing"]
    dom_counts = [sum(1 for r in rows if r["domain"] == d) for d in domains]
    dlabels = [
        f"Rhythm\n({dom_counts[0]})", f"Conduction\n({dom_counts[1]})", f"Hypertrophy\n({dom_counts[2]})",
        f"MI/Ischemia\n({dom_counts[3]})", f"Repol/Drugs\n({dom_counts[4]})", f"Ectopy/Pace\n({dom_counts[5]})"
    ]
    m41 = [np.mean([r["r_v41"] for r in rows if r["domain"] == d]) for d in domains]
    m42 = [np.mean([r["r_v42"] for r in rows if r["domain"] == d]) for d in domains]
    m50 = [np.mean([r["r_v50"] for r in rows if r["domain"] == d]) for d in domains]

    xd = np.arange(len(domains))
    w = 0.25
    ax2.bar(xd - w, m41, w, color=C_V41, alpha=0.88, label="v4.1 Heuristic Baseline")
    ax2.bar(xd,     m42, w, color=C_V42, alpha=0.88, label="v4.2 Param-Cal")
    ax2.bar(xd + w, m50, w, color=C_V50, alpha=0.94, label="v5.0 Kors-VCG")
    for xi, v in zip(xd + w, m50):
        ax2.text(xi, v + 0.018, f"{v:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#065f46")
    ax2.set_xticks(xd); ax2.set_xticklabels(dlabels, fontsize=8.5)
    ax2.set_ylim(0, 1.18)
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_ylabel("Mean 12-Lead Pearson r (Fold 10)", fontsize=9.2)
    ax2.set_title("(B) Domain-Level Ablation Progression (Unseen Fold 10)", fontsize=10.8, pad=8)
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(fontsize=8.0, loc="upper center", ncol=3, frameon=True)

    fig.tight_layout(pad=1.5)
    save_both(fig, "fig5_kors_torso_matrix_and_domains")


def make_fig6_composite_showcase(arr_f10, meta_f10, cache_beats):
    """Fig 6 (Option B): Clean 4x4 composite comparing PTB-XL Fold 10 vs v4.1 Baseline vs v5.0 Kors-VCG across II, V1, V2, V5."""
    showcase = [
        ("PURE_NORM", f"Normal Sinus Rhythm (n={meta_f10['PURE_NORM']['n_used']})"),
        ("LVH", f"LV Hypertrophy (n={meta_f10['LVH']['n_used']})"),
        ("CLBBB", f"Complete LBBB (n={meta_f10['CLBBB']['n_used']})"),
        ("AMI_CHRONIC", f"Chronic Anterior MI (n={meta_f10['AMI_CHRONIC']['n_used']})"),
    ]
    lead_idxs = [1, 6, 7, 10]  # II, V1, V2, V5
    lead_names = ["II", "V1", "V2", "V5"]
    t_ms = (np.arange(WIN_LEN) - PRE_SMP) * 1000.0 / FS

    fig, axes = plt.subplots(4, 4, figsize=(14.6, 10.8), dpi=300, sharex=True)
    for r_idx, (pk, label) in enumerate(showcase):
        q25, q50, q75 = arr_f10[f"{pk}_q25"], arr_f10[f"{pk}_q50"], arr_f10[f"{pk}_q75"]
        off = np.median(q50[-20:, :], axis=0, keepdims=True)
        p25, p50, p75 = q25 - off, q50 - off, q75 - off
        b41, _b42, b50, _per42, per50 = cache_beats[pk]
        for c_idx, (li, ln) in enumerate(zip(lead_idxs, lead_names)):
            ax = axes[r_idx, c_idx]
            ax.fill_between(t_ms, p25[:, li], p75[:, li], color=C_IQR, alpha=0.27, label="PTB-XL Fold 10 IQR")
            ax.plot(t_ms, p50[:, li], color=C_PTB, lw=1.95, label="PTB-XL Fold 10 Median")
            ax.plot(t_ms, b41[:, li], color=C_V41, lw=1.20, ls=":", alpha=0.88, label="v4.1 Baseline")
            ax.plot(t_ms, b50[:, li], color=C_V50, lw=1.80, ls="--", label="v5.0 Kors-VCG")
            ax.axhline(0, color="#64748b", lw=0.55, alpha=0.45)
            ax.axvline(0, color="#94a3b8", lw=0.55, ls=":", alpha=0.45)
            ax.xaxis.set_major_locator(MultipleLocator(200))
            ax.xaxis.set_minor_locator(MultipleLocator(40))
            ax.grid(True, which="major", color="#cbd5e1", lw=0.5, alpha=0.5)
            ax.grid(True, which="minor", color="#e2e8f0", lw=0.28, alpha=0.35)
            ax.set_xlim(-250, 450)
            ax.set_title(ln, loc="left", fontsize=9.4, fontweight="bold", color="#0f172a", pad=4)
            bg, fg, ec = r_badge_colors(per50[ln])
            ax.text(
                0.99, 1.04, f"v5.0 r = {per50[ln]:.2f}", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=7.8, fontweight="bold", color=fg,
                bbox=dict(boxstyle="round,pad=0.18", facecolor=bg, edgecolor=ec, lw=0.65),
            )
            if c_idx == 0:
                ax.set_ylabel(f"{label}\n(mV)", fontsize=8.4, fontweight="bold")
            if r_idx == 3:
                ax.set_xlabel("Time rel. R-peak (ms)", fontsize=8.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle("Representative Waveform Overlays on Unseen PTB-XL Fold 10: v4.1 Baseline vs. v5.0 Kors-VCG", fontsize=12.4, fontweight="bold", color="#0f172a", y=0.980)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.948), ncol=4, fontsize=8.7, frameon=True)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.055, top=0.895, wspace=0.20, hspace=0.34)
    save_both(fig, "fig6_multi_pathology_showcase")


def make_figS1_v41_vs_v42_ablation(arr_f10, meta_f10, rows, cache_beats):
    """Fig S1: Dedicated intermediate ablation figure comparing PTB-XL Fold 10 vs v4.1 Baseline vs v4.2 Scalar Param-Cal."""
    fig = plt.figure(figsize=(14.6, 15.6), dpi=300)

    # Top section (Part A): 1x2 Precordial R/S progression (NORM & LVH) including BOTH v4.2 R and v4.2 -S
    gs_top = GridSpec(1, 2, figure=fig, left=0.075, right=0.985, top=0.885, bottom=0.650, wspace=0.18)
    panels = [
        ("PURE_NORM", f"Normal Sinus Rhythm (Fold 10, n={meta_f10['PURE_NORM']['n_used']})"),
        ("LVH", f"LV Hypertrophy (Fold 10, n={meta_f10['LVH']['n_used']})"),
    ]
    top_axes = []
    for idx_p, (key, title) in enumerate(panels):
        ax = fig.add_subplot(gs_top[0, idx_p])
        top_axes.append(ax)
        m = meta_f10[key]
        row = [x for x in rows if x["ptb_key"] == key][0]
        x = np.arange(6)
        ax.errorbar(x - 0.13, m["r_v1_v6_mean"], yerr=m["r_v1_v6_sd"], fmt="-o", capsize=4, color=C_PTB, lw=1.9, label="PTB-XL R (mean ± SD)")
        ax.plot(x, row["r_v16_v41"], ":^", color=C_V41, lw=1.6, ms=5.8, label="v4.1 Baseline R")
        ax.plot(x + 0.13, row["r_v16_v42"], "-.s", color=C_V42, lw=2.1, ms=5.8, label="v4.2 Param-Cal R")

        ax.errorbar(x - 0.13, -np.array(m["s_v1_v6_mean"]), yerr=m["s_v1_v6_sd"], fmt="--o", capsize=4, color=C_IQR, lw=1.7, label="PTB-XL −S (mean ± SD)")
        ax.plot(x, -np.array(row["s_v16_v41"]), ":v", color="#fb923c", lw=1.5, ms=5.8, label="v4.1 Baseline −S")
        ax.plot(x + 0.13, -np.array(row["s_v16_v42"]), "--d", color="#a78bfa", lw=2.1, ms=5.8, label="v4.2 Param-Cal −S")

        ax.axhline(0, color="#64748b", lw=0.75, alpha=0.55)
        ax.set_xticks(x); ax.set_xticklabels(PRECORDIAL, fontsize=9.2)
        ax.set_title(title, fontsize=10.2, pad=6)
        ax.set_ylabel("Amplitude (mV)", fontsize=9.0)
        ax.grid(True, alpha=0.22)

        mae_txt = (
            f"R-wave MAE: {row['r_mae_v41']:.2f} → {row['r_mae_v42']:.2f} mV\n"
            f"S-wave MAE: {row['s_mae_v41']:.2f} → {row['s_mae_v42']:.2f} mV"
        )
        ax.text(
            0.97, 0.04, mae_txt, transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8.0, color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.34", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.8)
        )
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin - 0.25 * (ymax - ymin) if idx_p == 1 else ymin - 0.14 * (ymax - ymin), ymax + 0.08 * (ymax - ymin))

    # Bottom section (Part B): 4x4 Representative Pathology Overlays (PTB-XL vs v4.1 vs v4.2)
    gs_bot = GridSpec(4, 4, figure=fig, left=0.075, right=0.985, top=0.525, bottom=0.040, wspace=0.20, hspace=0.36)
    showcase = [
        ("PURE_NORM", f"Normal Sinus Rhythm (n={meta_f10['PURE_NORM']['n_used']})"),
        ("LVH", f"LV Hypertrophy (n={meta_f10['LVH']['n_used']})"),
        ("CLBBB", f"Complete LBBB (n={meta_f10['CLBBB']['n_used']})"),
        ("AMI_CHRONIC", f"Chronic Anterior MI (n={meta_f10['AMI_CHRONIC']['n_used']})"),
    ]
    lead_idxs = [1, 6, 7, 10]
    lead_names = ["II", "V1", "V2", "V5"]
    t_ms = (np.arange(WIN_LEN) - PRE_SMP) * 1000.0 / FS

    bot_ax00 = None
    for r_idx, (pk, label) in enumerate(showcase):
        q25, q50, q75 = arr_f10[f"{pk}_q25"], arr_f10[f"{pk}_q50"], arr_f10[f"{pk}_q75"]
        off = np.median(q50[-20:, :], axis=0, keepdims=True)
        p25, p50, p75 = q25 - off, q50 - off, q75 - off
        b41, b42, _b50, per42, _per50 = cache_beats[pk]
        for c_idx, (li, ln) in enumerate(zip(lead_idxs, lead_names)):
            ax = fig.add_subplot(gs_bot[r_idx, c_idx], sharex=bot_ax00 if (r_idx > 0 or c_idx > 0) else None)
            if r_idx == 0 and c_idx == 0:
                bot_ax00 = ax
            ax.fill_between(t_ms, p25[:, li], p75[:, li], color=C_IQR, alpha=0.27, label="PTB-XL Fold 10 IQR")
            ax.plot(t_ms, p50[:, li], color=C_PTB, lw=1.90, label="PTB-XL Fold 10 Median")
            ax.plot(t_ms, b41[:, li], color=C_V41, lw=1.15, ls=":", alpha=0.88, label="v4.1 Baseline")
            ax.plot(t_ms, b42[:, li], color=C_V42, lw=1.70, ls="-.", alpha=0.92, label="v4.2 Scalar Param-Cal")
            ax.axhline(0, color="#64748b", lw=0.55, alpha=0.45)
            ax.axvline(0, color="#94a3b8", lw=0.55, ls=":", alpha=0.45)
            ax.xaxis.set_major_locator(MultipleLocator(200))
            ax.xaxis.set_minor_locator(MultipleLocator(40))
            ax.grid(True, which="major", color="#cbd5e1", lw=0.5, alpha=0.5)
            ax.grid(True, which="minor", color="#e2e8f0", lw=0.28, alpha=0.35)
            ax.set_xlim(-250, 450)
            ax.set_title(ln, loc="left", fontsize=9.2, fontweight="bold", color="#0f172a", pad=4)
            bg, fg, ec = r_badge_colors(per42[ln])
            ax.text(
                0.99, 1.04, f"v4.2 r = {per42[ln]:.2f}", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=7.6, fontweight="bold", color=fg,
                bbox=dict(boxstyle="round,pad=0.18", facecolor=bg, edgecolor=ec, lw=0.65),
            )
            if c_idx == 0:
                ax.set_ylabel(f"{label}\n(mV)", fontsize=8.3, fontweight="bold")
            if r_idx == 3:
                ax.set_xlabel("Time rel. R-peak (ms)", fontsize=8.5)
            else:
                plt.setp(ax.get_xticklabels(), visible=False)

    # Clean figure headers & dedicated non-overlapping section legends
    fig.text(
        0.5, 0.985,
        "Supplementary Figure S1: Intermediate Scalar Calibration Ablation (v4.1 Baseline → v4.2 Param-Cal)",
        ha="center", va="top", fontsize=12.6, fontweight="bold", color="#0f172a"
    )
    fig.text(
        0.5, 0.961,
        "(A) Precordial V1–V6 R/S Progression (PTB-XL Fold 10 vs. v4.1 Baseline vs. v4.2 Scalar Param-Cal)",
        ha="center", va="top", fontsize=10.6, fontweight="bold", color="#1e293b"
    )
    h_top, l_top = top_axes[0].get_legend_handles_labels()
    fig.legend(h_top, l_top, loc="upper center", bbox_to_anchor=(0.5, 0.942), ncol=3, fontsize=8.3, frameon=True)

    # Subtle visual divider between Part A and Part B
    fig.add_artist(plt.Line2D([0.05, 0.985], [0.606, 0.606], transform=fig.transFigure, color="#cbd5e1", lw=1.0))

    fig.text(
        0.5, 0.593,
        "(B) Representative 4-Pathology Waveform Overlays (PTB-XL Fold 10 vs. v4.1 Baseline vs. v4.2 Scalar Param-Cal)",
        ha="center", va="top", fontsize=10.6, fontweight="bold", color="#1e293b"
    )
    h_bot, l_bot = bot_ax00.get_legend_handles_labels()
    fig.legend(h_bot, l_bot, loc="upper center", bbox_to_anchor=(0.5, 0.573), ncol=4, fontsize=8.5, frameon=True)

    save_both(fig, "figS1_v41_vs_v42_ablation_curves")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate paper figures (Figs 1-6, Fig S1, 35 overlays, Table 1).")
    parser.add_argument("--only-ablation-figs", action="store_true", help="Regenerate only Fig 3, Fig 6, and Fig S1 (fast).")
    parser.add_argument("--only-fig4", action="store_true", help="Regenerate only Fig 4 with Fold-10 LOPO real-human ceilings.")
    args = parser.parse_args()

    cases_db = json.load(open(CASES_JSON, "r", encoding="utf-8"))
    arr_f10 = np.load(os.path.join(CACHE_DIR, "ptbxl_cache_f10.npz"), allow_pickle=True)
    meta_f10 = json.load(open(os.path.join(CACHE_DIR, "ptbxl_cache_f10.json"), "r", encoding="utf-8"))
    ceil_data = json.load(open(os.path.join(V50_RES, "v50_physics_ceiling.json"), "r", encoding="utf-8"))
    P_prec_v50 = np.array(ceil_data["P_prec_v50"])
    loo_ceil_path = os.path.join(V50_RES, "v50_f10_loo_human_ceiling.json")
    human_ceil = json.load(open(loo_ceil_path, "r", encoding="utf-8"))["human_ceiling_f10_loo"]

    showcase_keys = {"PURE_NORM", "LVH", "CLBBB", "AMI_CHRONIC"}
    rows = []
    cache_beats = {}
    if args.only_fig4:
        print("Fig-4-only mode: loading exact Fold-10 metrics + Fold-10 LOPO human ceilings to regenerate Fig 4 (300 DPI PNG + PDF)...")
        holdout = json.load(open(os.path.join(OUT_ROOT, "final_v50_holdout_f10.json"), "r", encoding="utf-8"))
        make_fig4_all35_ablation(holdout["conditions_f10"], human_ceil)
        print(f"DONE! Regenerated fig4_all35_ablation_progression (.png + .pdf) in {MAIN_DIR}")
        raise SystemExit(0)
    elif args.only_ablation_figs:
        print("Fast mode: extracting 4 showcase pathologies to regenerate Fig 3, Fig 6, and Fig S1 (300 DPI PNG + PDF)...")
    else:
        print("Generating ALL 35 individual 12-lead overlays (300 DPI) + collecting exact metrics...")

    for idx_num, (app_id, ptb_key, domain, desc) in enumerate(CONDITION_SPECS, start=1):
        if args.only_ablation_figs and ptb_key not in showcase_keys:
            continue
        m = meta_f10[ptb_key]
        q25, q50, q75 = arr_f10[f"{ptb_key}_q25"], arr_f10[f"{ptb_key}_q50"], arr_f10[f"{ptb_key}_q75"]
        b41, r16_41, s16_41 = extract_sim(pd.read_csv(os.path.join(SIM_V41, f"sim_{app_id}.csv"))[LEADS_SIM].values)
        b42, r16_42, s16_42 = extract_sim(pd.read_csv(os.path.join(SIM_V42, f"sim_{app_id}.csv"))[LEADS_SIM].values)
        b50, r16_50, s16_50 = extract_sim(pd.read_csv(os.path.join(SIM_V50, f"sim_{app_id}.csv"))[LEADS_SIM].values)

        r41, lag41, e41, _ = best_lag_and_metrics(q50, b41)
        r42, lag42, e42, per42 = best_lag_and_metrics(q50, b42)
        r50, lag50, e50, per50 = best_lag_and_metrics(q50, b50)

        b41_al = np.roll(b41, lag41, axis=0)
        b42_al = np.roll(b42, lag42, axis=0)
        b50_al = np.roll(b50, lag50, axis=0)
        cache_beats[ptb_key] = (b41_al, b42_al, b50_al, per42, per50)

        if not args.only_ablation_figs:
            plot_single_12lead_overlay(idx_num, ptb_key, desc, m["n_used"], q25, q50, q75, b41_al, b42_al, b50_al, r41, r42, r50, e41, e50, per50)

        rows.append({
            "idx": idx_num, "domain": domain, "app_id": app_id, "ptb_key": ptb_key, "desc": desc, "n_f10": m["n_used"],
            "r_v41": r41, "r_v42": r42, "r_v50": r50, "delta_r_50_41": r50 - r41,
            "rmse_v41": e41, "rmse_v42": e42, "rmse_v50": e50,
            "r_mae_v41": float(np.mean(np.abs(np.array(m["r_v1_v6_mean"]) - r16_41))),
            "r_mae_v42": float(np.mean(np.abs(np.array(m["r_v1_v6_mean"]) - r16_42))),
            "r_mae_v50": float(np.mean(np.abs(np.array(m["r_v1_v6_mean"]) - r16_50))),
            "s_mae_v41": float(np.mean(np.abs(np.array(m["s_v1_v6_mean"]) - s16_41))),
            "s_mae_v42": float(np.mean(np.abs(np.array(m["s_v1_v6_mean"]) - s16_42))),
            "s_mae_v50": float(np.mean(np.abs(np.array(m["s_v1_v6_mean"]) - s16_50))),
            "r_v16_v41": r16_41.tolist(), "r_v16_v42": r16_42.tolist(), "r_v16_v50": r16_50.tolist(),
            "s_v16_v41": s16_41.tolist(), "s_v16_v42": s16_42.tolist(), "s_v16_v50": s16_50.tolist(),
        })

    if args.only_ablation_figs:
        make_fig2_afib(arr_f10)
        make_fig3_precordial_ablation(meta_f10, rows)
        make_fig6_composite_showcase(arr_f10, meta_f10, cache_beats)
        make_figS1_v41_vs_v42_ablation(arr_f10, meta_f10, rows, cache_beats)
        print(f"DONE! Regenerated Fig 2, Fig 3, Fig 6, and Fig S1 (PNG 300 DPI + PDF) in {MAIN_DIR}")
    else:
        print("Generating 6 main publication figures + Fig S1 (PNG 300 DPI + Vector PDF)...")
        make_fig1_coverage_and_domains(rows, len(cases_db))
        make_fig2_afib(arr_f10)
        make_fig3_precordial_ablation(meta_f10, rows)
        make_fig4_all35_ablation(rows, human_ceil)
        make_fig5_torso_and_domains(P_prec_v50, rows)
        make_fig6_composite_showcase(arr_f10, meta_f10, cache_beats)
        make_figS1_v41_vs_v42_ablation(arr_f10, meta_f10, rows, cache_beats)

        tbl = pd.DataFrame([{
            "No": r["idx"], "Domain": r["domain"], "App_Case_ID": r["app_id"], "PTBXL_Cohort": r["ptb_key"],
            "Condition": r["desc"], "Fold10_N": r["n_f10"],
            "r_v41": round(r["r_v41"], 4), "r_v42": round(r["r_v42"], 4), "r_v50": round(r["r_v50"], 4),
            "Delta_r": round(r["delta_r_50_41"], 4),
            "RMSE_v41_mV": round(r["rmse_v41"], 4), "RMSE_v42_mV": round(r["rmse_v42"], 4), "RMSE_v50_mV": round(r["rmse_v50"], 4),
        } for r in rows])
        tbl_path = os.path.join(MAIN_DIR, "table1_all35_ablation_f10.csv")
        tbl.to_csv(tbl_path, index=False)
        print(f"DONE! Saved 35 overlays in {ALL35_DIR} and 6 main figures + Fig S1 (PNG+PDF) + Table 1 CSV in {MAIN_DIR}")
