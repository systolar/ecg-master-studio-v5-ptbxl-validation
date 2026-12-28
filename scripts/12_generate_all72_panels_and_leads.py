import os
# Prevent BLAS/OpenMP thread oversubscription across parallel worker processes
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
import subprocess
import sys
import tempfile
import time
import warnings
import numpy as np
import pandas as pd
from scipy import ndimage, signal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.ticker import MultipleLocator

warnings.filterwarnings("ignore")

# Top-journal clinical publication styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.8,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.75,
    "axes.titleweight": "bold",
    "axes.labelcolor": "#1e293b",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "legend.framealpha": 0.95,
    "legend.edgecolor": "#cbd5e1",
    "savefig.facecolor": "white",
})

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASES_JSON = os.path.join(BASE_DIR, "snapshots", "v5.0_kors_vcg", "cases_db.json")
CACHE_DIR = os.path.join(BASE_DIR, "outputs", "ptbxl_cache")
SIM_V41 = os.path.join(BASE_DIR, "outputs", "sim_v41_baseline")
SIM_V42 = os.path.join(BASE_DIR, "outputs", "sim_v42_calibrated")
SIM_V50 = os.path.join(BASE_DIR, "outputs", "sim_v50_kors_vcg")

OUT_ROOT = os.path.join(BASE_DIR, "outputs", "paper_figures_v50", "all_72_cases")
PANELS_DIR = os.path.join(OUT_ROOT, "panels_12lead")
PER_LEAD_DIR = os.path.join(OUT_ROOT, "per_lead")
MANIFEST_PATH = os.path.join(OUT_ROOT, "manifest_72_cases.csv")

LEADS_SIM = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
# Standard AHA/ESC clinical 3x4 anatomical 12-lead grid
CLINICAL_GRID_LEADS = [
    "I",   "aVR", "V1", "V4",
    "II",  "aVL", "V2", "V5",
    "III", "aVF", "V3", "V6",
]
FS = 500
PRE_SMP, POST_SMP = 125, 225
WIN_LEN = PRE_SMP + POST_SMP

# Exact 35 PTB-XL matched conditions (identical mapping to 10_final_v50_holdout_evaluation.py & 11_generate_all_paper_figures.py)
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
PTB_MAP = {app_id: (ptb_key, domain, desc) for app_id, ptb_key, domain, desc in CONDITION_SPECS}

# Clinically tailored strip durations (seconds) for the 37 rare/emergency non-PTB-XL conditions
RARE_STRIP_DURATION_S = {
    # Multi-beat arrhythmic / block / twisting / pacing-failure / alternans / artifact
    "mobitz_2": 5.0,
    "pacer_fail_capture": 5.0,
    "ashman_afib": 5.0,
    "torsades": 5.0,
    "vfib": 4.0,
    "vtach": 4.0,
    "asystole": 4.0,
    "elec_alternans": 4.0,
    "mat": 4.0,
    "wap": 4.0,
    "tremor_artifact": 4.0,
    "junctional": 4.0,
    "pea_arrest": 4.0,
    "hypothermia_osborn": 4.0,
    "aivr": 4.0,
    "ddd_pacemaker": 3.0,
    "aai_pacemaker": 3.0,
    # Standard 2.5s clinical 12-lead ECG traces for morphology-centric conditions
    # (default fallback is 2.5s)
}

# Colorblind-safe publication palette
C_PTB = "#0369a1"
C_IQR = "#38bdf8"
C_V41 = "#ea580c"
C_V42 = "#7c3aed"
C_V50 = "#059669"

# Clinical ECG millimeter paper styling (subtle rose-pink grid + crisp charcoal ink)
ECG_PAPER_BG = "#fffdfc"
ECG_GRID_MINOR = "#f3d1d1"
ECG_GRID_MAJOR = "#dfa3a3"
ECG_TRACE_INK = "#0f172a"


# ---------------------------------------------------------------------------
# Exact PTB-XL Fold-10 beat extraction & lag alignment (matches script 10 & 11)
# ---------------------------------------------------------------------------
def detect_r_peaks_rms(sig_12, fs=FS):
    import neurokit2 as nk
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


def extract_sim_median_beat(sig_12):
    r_peaks = detect_r_peaks_rms(sig_12, FS)
    beats = []
    for rp in r_peaks:
        if rp - PRE_SMP >= 0 and rp + POST_SMP <= sig_12.shape[0]:
            seg = sig_12[rp - PRE_SMP : rp + POST_SMP, :].copy()
            seg -= np.median(seg[-20:, :], axis=0, keepdims=True)
            beats.append(seg)
    return np.median(np.stack(beats, axis=0), axis=0)


def best_lag_and_metrics(ptb_q50, sim_beat, max_lag=18):
    p50 = ptb_q50 - np.median(ptb_q50[-20:, :], axis=0, keepdims=True)
    best_lag, best_m = 0, -2.0
    for lag in range(-max_lag, max_lag + 1):
        if lag == 0:
            aa, bb = p50, sim_beat
        elif lag > 0:
            aa, bb = p50[lag:], sim_beat[:-lag]
        else:
            aa, bb = p50[:lag], sim_beat[-lag:]
        rs = [
            np.corrcoef(aa[:, k], bb[:, k])[0, 1]
            if (np.std(aa[:, k]) > 1e-6 and np.std(bb[:, k]) > 1e-6)
            else 0.0
            for k in range(12)
        ]
        m = float(np.mean(rs))
        if m > best_m:
            best_m, best_lag = m, lag

    if best_lag == 0:
        aa, bb = p50, sim_beat
    elif best_lag > 0:
        aa, bb = p50[best_lag:], sim_beat[:-best_lag]
    else:
        aa, bb = p50[:best_lag], sim_beat[-best_lag:]

    per_r = {}
    per_rmse = {}
    for k, ld in enumerate(LEADS_SIM):
        per_r[ld] = (
            float(np.corrcoef(aa[:, k], bb[:, k])[0, 1])
            if (np.std(aa[:, k]) > 1e-6 and np.std(bb[:, k]) > 1e-6)
            else 0.0
        )
        per_rmse[ld] = float(np.sqrt(np.mean((aa[:, k] - bb[:, k]) ** 2)))
    return (
        float(np.mean(list(per_r.values()))),
        best_lag,
        float(np.mean(list(per_rmse.values()))),
        per_r,
        per_rmse,
    )


# ---------------------------------------------------------------------------
# Fast, clinically accurate measurements across all 72 cases (incl. emergencies)
# ---------------------------------------------------------------------------
def detect_beats_clinical(sig_12, cid, fs=FS):
    is_pacer = ("pacer" in cid) or ("pacemaker" in cid)
    sig_clean = ndimage.median_filter(sig_12, size=(9, 1)) if is_pacer else sig_12
    lo_f = 2.0 if cid in ("vtach", "aivr") else 5.0
    hi_f = 18.0 if cid == "tremor_artifact" else 24.0
    sos = signal.butter(3, [lo_f, hi_f], btype="bandpass", fs=fs, output="sos")
    bp = signal.sosfiltfilt(sos, sig_clean, axis=0)
    rms = np.sqrt(np.mean(bp ** 2, axis=1))
    win = max(3, int(0.065 * fs))
    env = np.convolve(rms, np.ones(win) / win, mode="same")
    hi_val = float(np.percentile(env, 99.0))
    med_val = float(np.median(env))
    if hi_val < 0.02:
        return np.array([], dtype=int)
    min_dist = int(0.24 * fs)
    prom_fac = 0.35 if cid in ("hyperkalemia", "tremor_artifact") else 0.25
    prom = max(prom_fac * (hi_val - med_val), 0.015)
    peaks, _ = signal.find_peaks(
        env,
        distance=min_dist,
        prominence=prom,
        height=med_val + prom_fac * (hi_val - med_val),
    )
    refined = []
    half = int(0.045 * fs)
    n = len(rms)
    for p in peaks:
        lo, hi = max(0, p - half), min(n, p + half + 1)
        refined.append(lo + int(np.argmax(rms[lo:hi])))
    return np.array(refined, dtype=int)


def measure_clinical_metrics(cid, sig_12):
    e_err = float(np.max(np.abs(sig_12[:, 1] - (sig_12[:, 0] + sig_12[:, 2]))))
    g_err = float(np.max(np.abs(sig_12[:, 3] + sig_12[:, 4] + sig_12[:, 5])))
    finite_ok = bool(np.all(np.isfinite(sig_12)))
    p2p_ii = float(np.max(sig_12[:, 1]) - np.min(sig_12[:, 1]))
    physics_pass = bool(
        finite_ok
        and e_err < 1e-4
        and g_err < 1e-4
        and (p2p_ii < 0.05 if cid == "asystole" else p2p_ii > 0.001)
    )

    if cid == "asystole" or (float(np.max(sig_12) - np.min(sig_12)) < 0.05):
        return {
            "hr_bpm": 0.0,
            "hr_str": "0 bpm (Asystole)",
            "qrs_ms": np.nan,
            "qrs_str": "N/A",
            "axis_deg": np.nan,
            "axis_str": "N/A",
            "e_err": e_err,
            "g_err": g_err,
            "physics_pass": physics_pass,
            "r_peaks": np.array([], dtype=int),
        }

    if cid in ("vfib", "torsades"):
        f, pxx = signal.welch(sig_12[:, 1], fs=FS, nperseg=min(2048, len(sig_12)))
        mask = (f >= 2.0) & (f <= 9.0)
        dom_bpm = float(f[mask][np.argmax(pxx[mask])]) * 60.0 if np.any(mask) else np.nan
        tag = "Chaotic VF" if cid == "vfib" else "Polymorphic TdP"
        hr_str = f"~{dom_bpm:.0f}/min ({tag})" if np.isfinite(dom_bpm) else tag
        return {
            "hr_bpm": dom_bpm,
            "hr_str": hr_str,
            "qrs_ms": np.nan,
            "qrs_str": "N/A (Chaotic)" if cid == "vfib" else "Wide/Polymorphic",
            "axis_deg": np.nan,
            "axis_str": "Undetermined" if cid == "vfib" else "Twisting",
            "e_err": e_err,
            "g_err": g_err,
            "physics_pass": physics_pass,
            "r_peaks": np.array([], dtype=int),
        }

    r_peaks = detect_beats_clinical(sig_12, cid, FS)
    if len(r_peaks) >= 2:
        span_s = (r_peaks[-1] - r_peaks[0]) / float(FS)
        hr_bpm = 60.0 * (len(r_peaks) - 1) / span_s
        hr_str = f"{hr_bpm:.1f} bpm"
    else:
        hr_bpm = np.nan
        hr_str = "N/A"

    is_noisy_or_pacer = ("pacer" in cid) or ("pacemaker" in cid) or (cid == "tremor_artifact")
    sig_clean = ndimage.median_filter(sig_12, size=(9, 1)) if is_noisy_or_pacer else sig_12
    beats = []
    for rp in r_peaks:
        if rp - PRE_SMP >= 0 and rp + POST_SMP <= sig_clean.shape[0]:
            beats.append(sig_clean[rp - PRE_SMP : rp + POST_SMP, :].copy())

    if len(beats) > 0:
        mb = np.median(np.stack(beats, axis=0), axis=0)
        lp_cut = 20.0 if cid == "tremor_artifact" else 30.0
        sos_lp = signal.butter(3, lp_cut, btype="lowpass", fs=FS, output="sos")
        mb_lp = signal.sosfiltfilt(sos_lp, mb, axis=0)
        dv = np.diff(mb_lp, axis=0, prepend=mb_lp[0:1, :]) * FS
        vel_rms = np.sqrt(np.mean(dv ** 2, axis=1))
        vel_sm = np.convolve(vel_rms, np.ones(7) / 7.0, mode="same")
        c = PRE_SMP
        lo_s, hi_s = max(0, c - 50), min(len(vel_sm), c + 55)
        sub_v = vel_sm[lo_s:hi_s]
        pk_v = float(np.max(sub_v))
        thr_fac = 0.24 if cid == "tremor_artifact" else 0.14
        thr = max(thr_fac * pk_v, 0.9)
        above = np.where(sub_v > thr)[0]
        if len(above) >= 2:
            q_on = lo_s + max(0, int(above[0]) - 2)
            q_off = lo_s + min(len(sub_v) - 1, int(above[-1]) + 2)
            qrs_ms = (q_off - q_on) * 1000.0 / FS
        else:
            q_on, q_off, qrs_ms = c - 20, c + 20, 80.0
        seg_I = mb_lp[q_on : q_off + 1, 0] - mb_lp[q_on, 0]
        seg_aVF = mb_lp[q_on : q_off + 1, 5] - mb_lp[q_on, 5]
        net_I = float(np.sum(seg_I))
        net_aVF = float(np.sum(seg_aVF))
        axis_deg = float(np.degrees(np.arctan2(net_aVF * (2.0 / np.sqrt(3.0)), net_I)))
        qrs_str = f"{qrs_ms:.0f} ms"
        axis_str = f"{axis_deg:+.0f}°"
    else:
        qrs_ms, axis_deg = np.nan, np.nan
        qrs_str, axis_str = "N/A", "N/A"

    return {
        "hr_bpm": hr_bpm,
        "hr_str": hr_str,
        "qrs_ms": qrs_ms,
        "qrs_str": qrs_str,
        "axis_deg": axis_deg,
        "axis_str": axis_str,
        "e_err": e_err,
        "g_err": g_err,
        "physics_pass": physics_pass,
        "r_peaks": r_peaks,
    }


# ---------------------------------------------------------------------------
# Smart clinically informative strip window selector for the 37 rare/emergency cases
# ---------------------------------------------------------------------------
def select_clinical_window(cid, sig_12, r_peaks, win_s):
    n_tot = sig_12.shape[0]
    win_n = min(n_tot, int(round(win_s * FS)))
    if win_n >= n_tot:
        return 0, n_tot

    start = int(0.5 * FS)

    if cid == "mobitz_2" and len(r_peaks) >= 3:
        # Center on the longest RR gap (dropped QRS beat!)
        rrs = np.diff(r_peaks)
        idx_max = int(np.argmax(rrs))
        mid = int((r_peaks[idx_max] + r_peaks[idx_max + 1]) // 2)
        start = mid - win_n // 2
    elif cid == "pacer_fail_capture" and len(r_peaks) >= 2:
        # Center on largest RR gap (failed capture beat!)
        rrs = np.diff(r_peaks)
        idx_max = int(np.argmax(rrs))
        mid = int((r_peaks[idx_max] + r_peaks[idx_max + 1]) // 2)
        start = mid - win_n // 2
    elif cid == "ashman_afib" and len(r_peaks) >= 3:
        # Center around the beat with largest V1 positive energy (aberrant RBBB Ashman beat)
        best_p, best_e = int(r_peaks[len(r_peaks) // 2]), -1.0
        for p in r_peaks:
            lo, hi = max(0, p - 40), min(n_tot, p + 60)
            v1_seg = sig_12[lo:hi, 6]
            e = float(np.max(v1_seg) - np.min(v1_seg))
            if e > best_e:
                best_e, best_p = e, int(p)
        start = best_p - win_n // 2
    elif cid in ("vfib", "torsades", "asystole"):
        start = int(0.5 * FS)
    elif len(r_peaks) >= 2:
        # Start cleanly ~0.28s before the first R-peak after t=0.5s so beats are framed nicely
        cands = r_peaks[r_peaks >= int(0.55 * FS)]
        if len(cands) > 0:
            start = int(cands[0]) - int(0.28 * FS)

    start = max(0, min(start, n_tot - win_n))
    return start, start + win_n


# ---------------------------------------------------------------------------
# Styling helpers
# ---------------------------------------------------------------------------
def fit_single_lead_title(name_en, ld):
    title = f"{name_en} — Lead {ld}"
    n = len(title)
    if n <= 46:
        return title, 9.0
    if n <= 56:
        return title, 8.2
    if n <= 66:
        return title, 7.5
    return title, 7.0


def r_badge_colors(r_val):
    if r_val >= 0.85:
        return "#ecfdf5", "#065f46", "#a7f3d0"
    elif r_val >= 0.65:
        return "#fffbeb", "#92400e", "#fde68a"
    return "#fef2f2", "#991b1b", "#fecaca"


def apply_clinical_ecg_grid(ax, t_start_s, t_end_s, y_min, y_max, is_asystole=False):
    ax.set_facecolor(ECG_PAPER_BG)
    ax.set_xlim(t_start_s, t_end_s)

    if is_asystole:
        y_lo, y_hi = -1.0, 1.0
    else:
        span = max(y_max - y_min, 0.4)
        pad = 0.16 * span
        raw_lo = y_min - pad
        raw_hi = y_max + pad
        if (raw_hi - raw_lo) < 1.5:
            mid = 0.5 * (raw_hi + raw_lo)
            raw_lo, raw_hi = mid - 0.75, mid + 0.75
        y_lo = np.floor(raw_lo * 2.0) / 2.0
        y_hi = np.ceil(raw_hi * 2.0) / 2.0

    ax.set_ylim(y_lo, y_hi)

    win_s = t_end_s - t_start_s
    ax.xaxis.set_major_locator(MultipleLocator(0.5 if win_s > 3.5 else 0.4))
    y_span = y_hi - y_lo
    y_major = 0.5 if y_span <= 3.5 else 1.0
    y_minor = 0.1 if y_span <= 4.5 else 0.2
    ax.yaxis.set_major_locator(MultipleLocator(y_major))
    ax.grid(False)

    # Fast, crisp LineCollection ECG millimeter grid: 40 ms / 0.1 mV minor + 200 ms / 0.5 mV major
    minor_segs = []
    xs_min = np.arange(np.ceil(t_start_s / 0.04) * 0.04, t_end_s + 1e-6, 0.04)
    for xg in xs_min:
        minor_segs.append(((xg, y_lo), (xg, y_hi)))
    ys_min = np.arange(np.ceil(y_lo / y_minor) * y_minor, y_hi + 1e-6, y_minor)
    for yg in ys_min:
        minor_segs.append(((t_start_s, yg), (t_end_s, yg)))
    ax.add_collection(LineCollection(minor_segs, colors=ECG_GRID_MINOR, linewidths=0.34, alpha=0.72, zorder=0))

    major_segs = []
    xs_maj = np.arange(np.ceil(t_start_s / 0.2) * 0.2, t_end_s + 1e-6, 0.2)
    for xg in xs_maj:
        major_segs.append(((xg, y_lo), (xg, y_hi)))
    ys_maj = np.arange(np.ceil(y_lo / 0.5) * 0.5, y_hi + 1e-6, 0.5)
    for yg in ys_maj:
        major_segs.append(((t_start_s, yg), (t_end_s, yg)))
    ax.add_collection(LineCollection(major_segs, colors=ECG_GRID_MAJOR, linewidths=0.62, alpha=0.82, zorder=1))
    ax.axhline(0.0, color="#c97b7b", lw=0.72, alpha=0.65, zorder=1)

    for sp in ("top", "right"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color("#d8b4b4")
        ax.spines[sp].set_linewidth(0.65)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#94a3b8")
        ax.spines[sp].set_linewidth(0.75)


def apply_overlay_grid(ax, y_min, y_max):
    ax.set_facecolor("#ffffff")
    ax.set_xlim(-250, 450)
    span = max(y_max - y_min, 0.15)
    y_lo, y_hi = y_min - 0.12 * span, y_max + 0.14 * span
    ax.set_ylim(y_lo, y_hi)
    ax.xaxis.set_major_locator(MultipleLocator(200))
    ax.grid(True, which="major", color="#cbd5e1", lw=0.55, alpha=0.55, zorder=0)
    # Lightweight subtle 40 ms vertical clinical minor lines without tick clutter
    minor_x = [((xg, y_lo), (xg, y_hi)) for xg in np.arange(-240, 441, 40)]
    ax.add_collection(LineCollection(minor_x, colors="#e2e8f0", linewidths=0.30, alpha=0.45, zorder=0))
    ax.axhline(0.0, color="#64748b", lw=0.55, alpha=0.45, zorder=1)
    ax.axvline(0.0, color="#94a3b8", lw=0.55, ls=":", alpha=0.55, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ---------------------------------------------------------------------------
# Renderers: PTB-XL Validated Case (12-Lead Panel + 12 Single-Lead PNGs)
# ---------------------------------------------------------------------------
def render_ptbxl_case(case_idx, case_meta, ptb_info, ptb_data, lead_dpi):
    cid = case_meta["id"]
    name_en = case_meta["nameEn"]
    cat_en = case_meta["categoryEn"]
    ptb_key, domain, desc = ptb_info
    n_f10 = ptb_data["n_f10"]
    q25, q50, q75 = ptb_data["q25"], ptb_data["q50"], ptb_data["q75"]

    sig_v41 = pd.read_csv(os.path.join(SIM_V41, f"sim_{cid}.csv"))[LEADS_SIM].values
    sig_v42 = pd.read_csv(os.path.join(SIM_V42, f"sim_{cid}.csv"))[LEADS_SIM].values
    sig_v50 = pd.read_csv(os.path.join(SIM_V50, f"sim_{cid}.csv"))[LEADS_SIM].values

    clin = measure_clinical_metrics(cid, sig_v50)

    b41 = extract_sim_median_beat(sig_v41)
    b42 = extract_sim_median_beat(sig_v42)
    b50 = extract_sim_median_beat(sig_v50)

    r41, lag41, e41, _, _ = best_lag_and_metrics(q50, b41)
    r42, lag42, e42, _, _ = best_lag_and_metrics(q50, b42)
    r50, lag50, e50, per50_r, per50_rmse = best_lag_and_metrics(q50, b50)

    b41_al = np.roll(b41, lag41, axis=0)
    b42_al = np.roll(b42, lag42, axis=0)
    b50_al = np.roll(b50, lag50, axis=0)

    t_ms = (np.arange(WIN_LEN) - PRE_SMP) * 1000.0 / FS
    off = np.median(q50[-20:, :], axis=0, keepdims=True)
    p25, p50, p75 = q25 - off, q50 - off, q75 - off

    # --- 1) Full 12-Lead Panel (300 DPI, standard clinical 3x4 layout) ---
    fig, axes = plt.subplots(3, 4, figsize=(15.6, 9.6), dpi=300, sharex=True)
    for cell_idx, (ax, ld) in enumerate(zip(axes.flat, CLINICAL_GRID_LEADS)):
        k = LEADS_SIM.index(ld)
        ax.fill_between(t_ms, p25[:, k], p75[:, k], color=C_IQR, alpha=0.26, label="PTB-XL Fold 10 IQR", zorder=2)
        ax.plot(t_ms, p50[:, k], color=C_PTB, lw=1.85, label="PTB-XL Fold 10 Median", zorder=3)
        ax.plot(t_ms, b41_al[:, k], color=C_V41, lw=0.95, ls=":", alpha=0.82, label="v4.1 Baseline", zorder=4)
        ax.plot(t_ms, b42_al[:, k], color=C_V42, lw=1.00, ls="-.", alpha=0.72, label="v4.2 Param-Cal", zorder=5)
        ax.plot(t_ms, b50_al[:, k], color=C_V50, lw=1.65, ls="--", label="v5.0 Kors-VCG", zorder=6)

        ymin = min(float(np.min(p25[:, k])), float(np.min(b41_al[:, k])), float(np.min(b42_al[:, k])), float(np.min(b50_al[:, k])))
        ymax = max(float(np.max(p75[:, k])), float(np.max(b41_al[:, k])), float(np.max(b42_al[:, k])), float(np.max(b50_al[:, k])))
        apply_overlay_grid(ax, ymin, ymax)

        ax.set_title(ld, loc="left", fontsize=9.8, fontweight="bold", color="#0f172a", pad=4)
        bg, fg, ec = r_badge_colors(per50_r[ld])
        ax.text(
            0.99, 1.045, f"r = {per50_r[ld]:.2f}", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8.0, fontweight="bold", color=fg,
            bbox=dict(boxstyle="round,pad=0.20", facecolor=bg, edgecolor=ec, lw=0.7),
        )
        if cell_idx >= 8:
            ax.set_xlabel("Time rel. R-peak (ms)", fontsize=8.4)
        if cell_idx % 4 == 0:
            ax.set_ylabel("Amplitude (mV)", fontsize=8.4)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    panel_title = f"Case {case_idx:02d}/72 — {name_en}  [PTB-XL Fold 10 Validated, n={n_f10}]"
    title_fs = 12.2 if len(panel_title) <= 92 else 11.1
    fig.text(
        0.5, 0.972, panel_title,
        ha="center", va="top", fontsize=title_fs, fontweight="bold", color="#0f172a"
    )
    metrics_bar = (
        f"12-Lead r: v4.1={r41:.3f} → v4.2={r42:.3f} → v5.0={r50:.3f} (Δr={r50-r41:+.3f})   |   "
        f"RMSE: {e41:.3f} → {e50:.3f} mV   |   "
        f"HR: {clin['hr_str']}   |   QRS: {clin['qrs_str']}   |   Axis: {clin['axis_str']}   |   "
        f"Einthoven: {clin['e_err']:.1e} mV"
    )
    bar_fs = 8.7 if len(metrics_bar) <= 138 else 8.0
    fig.text(
        0.5, 0.934, metrics_bar,
        ha="center", va="top", fontsize=bar_fs, color="#1e293b",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.8)
    )
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.896), ncol=5, fontsize=8.4, frameon=True)
    phys_tag = "PASS" if clin["physics_pass"] else "CHECK"
    fig.text(
        0.5, 0.012,
        f"Category: {cat_en}  •  PTB-XL Cohort: {ptb_key} ({domain})  •  Goldberger err: {clin['g_err']:.1e} mV ({phys_tag})  •  "
        f"Standard 3×4 Clinical Layout  •  Grid: 200 ms major / 40 ms minor  •  ECG Master Studio v5.0",
        ha="center", va="bottom", fontsize=7.6, color="#64748b"
    )
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.075, top=0.825, wspace=0.22, hspace=0.34)
    panel_fname = f"{case_idx:02d}_{cid}_12lead.png"
    panel_path = os.path.join(PANELS_DIR, panel_fname)
    fig.savefig(panel_path, dpi=300, pil_kwargs={"compress_level": 3})
    plt.close(fig)

    # --- 2) Individual 12 Per-Lead Overlay PNGs ---
    lead_out_dir = os.path.join(PER_LEAD_DIR, cid)
    os.makedirs(lead_out_dir, exist_ok=True)
    for k, ld in enumerate(LEADS_SIM):
        fig_l, ax_l = plt.subplots(figsize=(5.4, 3.2), dpi=lead_dpi)
        ax_l.fill_between(t_ms, p25[:, k], p75[:, k], color=C_IQR, alpha=0.28, label="PTB-XL IQR", zorder=2)
        ax_l.plot(t_ms, p50[:, k], color=C_PTB, lw=1.8, label="PTB-XL Med", zorder=3)
        ax_l.plot(t_ms, b41_al[:, k], color=C_V41, lw=0.95, ls=":", alpha=0.85, label="v4.1", zorder=4)
        ax_l.plot(t_ms, b42_al[:, k], color=C_V42, lw=1.00, ls="-.", alpha=0.75, label="v4.2", zorder=5)
        ax_l.plot(t_ms, b50_al[:, k], color=C_V50, lw=1.65, ls="--", label="v5.0", zorder=6)

        ymin = min(float(np.min(p25[:, k])), float(np.min(b41_al[:, k])), float(np.min(b42_al[:, k])), float(np.min(b50_al[:, k])))
        ymax = max(float(np.max(p75[:, k])), float(np.max(b41_al[:, k])), float(np.max(b42_al[:, k])), float(np.max(b50_al[:, k])))
        apply_overlay_grid(ax_l, ymin, ymax)

        title_l, title_l_fs = fit_single_lead_title(name_en, ld)
        fig_l.text(0.5, 0.968, title_l, ha="center", va="top", fontsize=title_l_fs, fontweight="bold", color="#0f172a")
        sub_l = f"Case {case_idx:02d}/72 • PTB-XL F10 (n={n_f10}) • v5.0 r={per50_r[ld]:.2f} • RMSE={per50_rmse[ld]:.3f} mV • HR {clin['hr_str']}"
        sub_fs = 7.0 if len(sub_l) <= 82 else 6.3
        fig_l.text(
            0.5, 0.892, sub_l,
            ha="center", va="top", fontsize=sub_fs, color="#475569"
        )
        h_l, lab_l = ax_l.get_legend_handles_labels()
        fig_l.legend(h_l, lab_l, loc="upper center", bbox_to_anchor=(0.5, 0.835), ncol=5, fontsize=6.6, frameon=True, columnspacing=0.9, handlelength=1.6)
        ax_l.set_xlabel("Time rel. R-peak (ms)", fontsize=7.8)
        ax_l.set_ylabel("Amplitude (mV)", fontsize=7.8)
        ax_l.tick_params(labelsize=7.3)
        fig_l.subplots_adjust(left=0.13, right=0.97, bottom=0.15, top=0.72)
        fig_l.savefig(os.path.join(lead_out_dir, f"{cid}_{ld}.png"), dpi=lead_dpi, pil_kwargs={"compress_level": 3})
        plt.close(fig_l)

    cfg = case_meta.get("config", {})
    return {
        "case_no": f"{case_idx:02d}",
        "case_id": cid,
        "name_en": name_en,
        "category_en": cat_en,
        "validation_type": "PTB-XL Validated",
        "ptbxl_cohort": ptb_key,
        "ptbxl_domain": domain,
        "fold10_n": int(n_f10),
        "render_mode": "Median-Beat Overlay (700 ms)",
        "panel_path": os.path.relpath(panel_path, OUT_ROOT).replace("\\", "/"),
        "per_lead_dir": os.path.relpath(lead_out_dir, OUT_ROOT).replace("\\", "/"),
        "per_lead_count": 12,
        "target_hr_bpm": case_meta.get("heartRate"),
        "measured_hr_bpm": round(clin["hr_bpm"], 2) if np.isfinite(clin["hr_bpm"]) else "",
        "config_qrs_ms": int(round(cfg.get("qrsDuration", 0.085) * 1000)),
        "measured_qrs_ms": round(clin["qrs_ms"], 1) if np.isfinite(clin["qrs_ms"]) else "",
        "config_axis_deg": case_meta.get("axisDegrees"),
        "measured_axis_deg": round(clin["axis_deg"], 1) if np.isfinite(clin["axis_deg"]) else "",
        "einthoven_max_err_mv": f"{clin['e_err']:.2e}",
        "goldberger_max_err_mv": f"{clin['g_err']:.2e}",
        "physics_pass": clin["physics_pass"],
        "r_v41": round(r41, 4),
        "r_v42": round(r42, 4),
        "r_v50": round(r50, 4),
        "delta_r_50_41": round(r50 - r41, 4),
        "rmse_v41_mv": round(e41, 4),
        "rmse_v42_mv": round(e42, 4),
        "rmse_v50_mv": round(e50, 4),
    }


# ---------------------------------------------------------------------------
# Renderers: Rare / Emergency Non-PTB-XL Case (12-Lead Strip + 12 Single-Lead PNGs)
# ---------------------------------------------------------------------------
def render_rare_case(case_idx, case_meta, lead_dpi):
    cid = case_meta["id"]
    name_en = case_meta["nameEn"]
    cat_en = case_meta["categoryEn"]
    criteria = case_meta.get("criteriaEn") or []
    key_crit = criteria[0] if len(criteria) > 0 else ""
    if len(key_crit) > 138:
        key_crit = key_crit[:135] + "..."

    df = pd.read_csv(os.path.join(SIM_V50, f"sim_{cid}.csv"))
    sig_v50 = df[LEADS_SIM].values
    clin = measure_clinical_metrics(cid, sig_v50)

    win_s = RARE_STRIP_DURATION_S.get(cid, 2.5)
    i0, i1 = select_clinical_window(cid, sig_v50, clin["r_peaks"], win_s)
    seg = sig_v50[i0:i1, :]
    t_rel = np.arange(seg.shape[0]) / float(FS)
    actual_win_s = t_rel[-1]
    is_asys = (cid == "asystole")

    # --- 1) Full 12-Lead Clinical ECG Plate (300 DPI, clinical 3x4 layout) ---
    fig, axes = plt.subplots(3, 4, figsize=(15.6, 9.6), dpi=300, sharex=True)
    for cell_idx, (ax, ld) in enumerate(zip(axes.flat, CLINICAL_GRID_LEADS)):
        k = LEADS_SIM.index(ld)
        y = seg[:, k]
        apply_clinical_ecg_grid(ax, 0.0, actual_win_s, float(np.min(y)), float(np.max(y)), is_asystole=is_asys)
        ax.plot(t_rel, y, color=ECG_TRACE_INK, lw=1.28, solid_joinstyle="round", zorder=4)

        # Clean lead badge inside top-left corner of clinical strip box
        ax.text(
            0.022, 0.94, ld, transform=ax.transAxes,
            ha="left", va="top", fontsize=9.2, fontweight="bold", color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#ffffff", edgecolor="#cbd5e1", alpha=0.88, lw=0.6),
            zorder=6,
        )
        p2p_ld = float(np.max(y) - np.min(y))
        ax.text(
            0.98, 0.94, f"p-p {p2p_ld:.2f} mV", transform=ax.transAxes,
            ha="right", va="top", fontsize=7.0, color="#475569",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#ffffff", edgecolor="none", alpha=0.78),
            zorder=6,
        )
        if cell_idx >= 8:
            ax.set_xlabel("Time (s)", fontsize=8.4)
        if cell_idx % 4 == 0:
            ax.set_ylabel("mV", fontsize=8.4)
        ax.tick_params(labelsize=7.6)

    panel_title = f"Case {case_idx:02d}/72 — {name_en}  [Rare / Emergency — Non-PTB-XL Catalog]"
    title_fs = 12.2 if len(panel_title) <= 92 else 11.0
    fig.text(
        0.5, 0.972, panel_title,
        ha="center", va="top", fontsize=title_fs, fontweight="bold", color="#0f172a"
    )
    phys_tag = "PASS" if clin["physics_pass"] else "CHECK"
    metrics_bar = (
        f"Category: {cat_en}   |   Strip: {win_s:.1f}s   |   "
        f"HR: {clin['hr_str']}   |   QRS: {clin['qrs_str']}   |   Axis: {clin['axis_str']}   |   "
        f"Einthoven: {clin['e_err']:.1e} mV   |   Goldberger: {clin['g_err']:.1e} mV ({phys_tag})"
    )
    bar_fs = 8.6 if len(metrics_bar) <= 138 else 7.8
    fig.text(
        0.5, 0.934, metrics_bar,
        ha="center", va="top", fontsize=bar_fs, color="#1e293b",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.8)
    )
    if key_crit:
        fig.text(
            0.5, 0.892, f"Diagnostic Hallmark: {key_crit}",
            ha="center", va="top", fontsize=8.5, style="italic", color="#334155"
        )
    fig.text(
        0.5, 0.012,
        f"Standard 3×4 Clinical Layout (I–III | aVR–aVF | V1–V3 | V4–V6)  •  "
        f"Millimeter ECG Grid: 200 ms / 0.5 mV major, 40 ms / 0.1 mV minor  •  Simulated 500 Hz  •  ECG Master Studio v5.0",
        ha="center", va="bottom", fontsize=7.6, color="#64748b"
    )
    fig.subplots_adjust(left=0.052, right=0.985, bottom=0.072, top=0.855, wspace=0.16, hspace=0.22)
    panel_fname = f"{case_idx:02d}_{cid}_12lead.png"
    panel_path = os.path.join(PANELS_DIR, panel_fname)
    fig.savefig(panel_path, dpi=300, pil_kwargs={"compress_level": 3})
    plt.close(fig)

    # --- 2) Individual 12 Per-Lead Clinical Strip PNGs ---
    lead_out_dir = os.path.join(PER_LEAD_DIR, cid)
    os.makedirs(lead_out_dir, exist_ok=True)
    short_hr = clin["hr_str"].replace(" (Polymorphic TdP)", "").replace(" (Chaotic VF)", " (VF)").replace(" (Asystole)", "")
    short_qrs = clin["qrs_str"].replace("Wide/Polymorphic", "Wide").replace("N/A (Chaotic)", "N/A")
    short_ax = clin["axis_str"].replace("Undetermined", "N/A")
    sub_rare = f"Case {case_idx:02d}/72 • {cat_en} • HR {short_hr} • QRS {short_qrs} • Axis {short_ax}"
    if len(sub_rare) > 84:
        sub_rare = f"Case {case_idx:02d}/72 • HR {short_hr} • QRS {short_qrs} • Axis {short_ax} • Einthoven {clin['e_err']:.1e} mV"
    sub_rare_fs = 7.0 if len(sub_rare) <= 78 else 6.4
    for k, ld in enumerate(LEADS_SIM):
        y = seg[:, k]
        fig_l, ax_l = plt.subplots(figsize=(5.4, 3.2), dpi=lead_dpi)
        apply_clinical_ecg_grid(ax_l, 0.0, actual_win_s, float(np.min(y)), float(np.max(y)), is_asystole=is_asys)
        ax_l.plot(t_rel, y, color=ECG_TRACE_INK, lw=1.42, solid_joinstyle="round", zorder=4)

        title_l, title_l_fs = fit_single_lead_title(name_en, ld)
        fig_l.text(0.5, 0.965, title_l, ha="center", va="top", fontsize=title_l_fs, fontweight="bold", color="#0f172a")
        fig_l.text(
            0.5, 0.885, sub_rare,
            ha="center", va="top", fontsize=sub_rare_fs, color="#475569"
        )
        p2p_ld = float(np.max(y) - np.min(y))
        ax_l.text(
            0.985, 0.94, f"p-p {p2p_ld:.2f} mV", transform=ax_l.transAxes,
            ha="right", va="top", fontsize=7.0, color="#334155",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="#ffffff", edgecolor="#cbd5e1", alpha=0.86, lw=0.5),
            zorder=6,
        )
        ax_l.set_xlabel("Time (s)  [Grid: 200 ms / 0.5 mV major, 40 ms / 0.1 mV minor]", fontsize=7.2)
        ax_l.set_ylabel("Amplitude (mV)", fontsize=7.8)
        ax_l.tick_params(labelsize=7.3)
        fig_l.subplots_adjust(left=0.13, right=0.97, bottom=0.16, top=0.81)
        fig_l.savefig(os.path.join(lead_out_dir, f"{cid}_{ld}.png"), dpi=lead_dpi, pil_kwargs={"compress_level": 3})
        plt.close(fig_l)

    cfg = case_meta.get("config", {})
    return {
        "case_no": f"{case_idx:02d}",
        "case_id": cid,
        "name_en": name_en,
        "category_en": cat_en,
        "validation_type": "Rare/Emergency",
        "ptbxl_cohort": "",
        "ptbxl_domain": "",
        "fold10_n": "",
        "render_mode": f"Clinical Strip ({win_s:.1f}s)",
        "panel_path": os.path.relpath(panel_path, OUT_ROOT).replace("\\", "/"),
        "per_lead_dir": os.path.relpath(lead_out_dir, OUT_ROOT).replace("\\", "/"),
        "per_lead_count": 12,
        "target_hr_bpm": case_meta.get("heartRate"),
        "measured_hr_bpm": round(clin["hr_bpm"], 2) if np.isfinite(clin["hr_bpm"]) else "",
        "config_qrs_ms": int(round(cfg.get("qrsDuration", 0.085) * 1000)),
        "measured_qrs_ms": round(clin["qrs_ms"], 1) if np.isfinite(clin["qrs_ms"]) else "",
        "config_axis_deg": case_meta.get("axisDegrees"),
        "measured_axis_deg": round(clin["axis_deg"], 1) if np.isfinite(clin["axis_deg"]) else "",
        "einthoven_max_err_mv": f"{clin['e_err']:.2e}",
        "goldberger_max_err_mv": f"{clin['g_err']:.2e}",
        "physics_pass": clin["physics_pass"],
        "r_v41": "",
        "r_v42": "",
        "r_v50": "",
        "delta_r_50_41": "",
        "rmse_v41_mv": "",
        "rmse_v42_mv": "",
        "rmse_v50_mv": "",
    }


def process_one_case(task_args):
    case_idx, case_meta, ptb_info, ptb_data, lead_dpi = task_args
    if ptb_info is not None:
        return render_ptbxl_case(case_idx, case_meta, ptb_info, ptb_data, lead_dpi)
    return render_rare_case(case_idx, case_meta, lead_dpi)


def main():
    parser = argparse.ArgumentParser(description="Generate all 72 12-lead ECG panels + 864 per-lead PNGs.")
    parser.add_argument("--subset", type=str, default="", help="Comma-separated case IDs to run (default: all 72).")
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 4), help="Parallel worker subprocess shards.")
    parser.add_argument("--lead-dpi", type=int, default=250, help="DPI for individual per-lead PNGs (default: 250).")
    parser.add_argument("--worker-shard", type=str, default="", help=argparse.SUPPRESS)
    parser.add_argument("--shard-out", type=str, default="", help=argparse.SUPPRESS)
    args = parser.parse_args()

    t0 = time.time()
    os.makedirs(PANELS_DIR, exist_ok=True)
    os.makedirs(PER_LEAD_DIR, exist_ok=True)

    cases_db = json.load(open(CASES_JSON, "r", encoding="utf-8"))
    subset_ids = set(x.strip() for x in args.subset.split(",") if x.strip()) if args.subset else None

    selected = [(idx, c) for idx, c in enumerate(cases_db, start=1) if (subset_ids is None or c["id"] in subset_ids)]

    # Coordinator mode: fan out clean OS-level worker subprocess shards (Windows-safe, zero pickle deadlocks)
    if not args.worker_shard and args.workers > 1 and len(selected) > 2:
        n_shards = min(args.workers, len(selected))
        print(
            f"Rendering {len(selected)} cases ({len(selected)} panels @ 300 DPI + "
            f"{len(selected)*12} per-lead PNGs @ {args.lead_dpi} DPI) across {n_shards} parallel shards...",
            flush=True,
        )
        tmp_dir = tempfile.mkdtemp(prefix="ecg72_shards_")
        procs = []
        shard_files = []
        for s_idx in range(n_shards):
            out_json = os.path.join(tmp_dir, f"shard_{s_idx}.json")
            shard_files.append(out_json)
            cmd = [
                sys.executable, "-u", os.path.abspath(__file__),
                "--workers", "1",
                "--lead-dpi", str(args.lead_dpi),
                "--worker-shard", f"{s_idx}/{n_shards}",
                "--shard-out", out_json,
            ]
            if args.subset:
                cmd += ["--subset", args.subset]
            procs.append(subprocess.Popen(cmd))

        rc_fail = False
        for p in procs:
            rc = p.wait()
            if rc != 0:
                rc_fail = True
        if rc_fail:
            raise RuntimeError("One or more worker shards failed!")

        rows = []
        for sf in shard_files:
            with open(sf, "r", encoding="utf-8") as f:
                rows.extend(json.load(f))
            try:
                os.remove(sf)
            except OSError:
                pass
        try:
            os.rmdir(tmp_dir)
        except OSError:
            pass
    else:
        arr_f10 = np.load(os.path.join(CACHE_DIR, "ptbxl_cache_f10.npz"), allow_pickle=True)
        meta_f10 = json.load(open(os.path.join(CACHE_DIR, "ptbxl_cache_f10.json"), "r", encoding="utf-8"))

        if args.worker_shard:
            s_idx, n_shards = map(int, args.worker_shard.split("/"))
            my_items = [item for pos, item in enumerate(selected) if pos % n_shards == s_idx]
        else:
            print(
                f"Rendering {len(selected)} cases ({len(selected)} panels @ 300 DPI + "
                f"{len(selected)*12} per-lead PNGs @ {args.lead_dpi} DPI) using 1 worker...",
                flush=True,
            )
            my_items = selected

        rows = []
        for idx, c in my_items:
            cid = c["id"]
            ptb_info = PTB_MAP.get(cid)
            ptb_data = None
            if ptb_info is not None:
                pk = ptb_info[0]
                ptb_data = {
                    "n_f10": meta_f10[pk]["n_used"],
                    "q25": arr_f10[f"{pk}_q25"],
                    "q50": arr_f10[f"{pk}_q50"],
                    "q75": arr_f10[f"{pk}_q75"],
                }
            r = process_one_case((idx, c, ptb_info, ptb_data, args.lead_dpi))
            rows.append(r)
            print(f"  [{r['case_no']}] {r['case_id']:22s} ({r['validation_type']:16s}) -> OK", flush=True)

        if args.shard_out:
            with open(args.shard_out, "w", encoding="utf-8") as f:
                json.dump(rows, f)
            return

    rows.sort(key=lambda d: int(d["case_no"]))
    tmp_manifest = os.path.join(OUT_ROOT, "manifest_subset_test.csv")
    if subset_ids is None:
        pd.DataFrame(rows).to_csv(MANIFEST_PATH, index=False, encoding="utf-8")
        if os.path.exists(tmp_manifest):
            try:
                os.remove(tmp_manifest)
            except OSError:
                pass
        print(f"Saved manifest ({len(rows)} cases) -> {MANIFEST_PATH}", flush=True)
    else:
        pd.DataFrame(rows).to_csv(tmp_manifest, index=False, encoding="utf-8")
        print(f"Saved subset test manifest ({len(rows)} cases) -> {tmp_manifest}", flush=True)

    elapsed = time.time() - t0
    print(f"Completed {len(rows)} panels + {len(rows)*12} individual lead PNGs in {elapsed:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
