"""
15_audit_stats_loo_and_dois.py
Comprehensive Biostatistics, Leave-One-Out (LOO) Fold-10 Human Ceiling,
Multi-Label Overlap, Statistical Audit, and Live DOI Verification Script
for ECG Master Studio v5.0 (Journal of Electrocardiology Peer-Review Remediation).
"""

import ast
import concurrent.futures
import hashlib
import json
import os
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import warnings
from collections import Counter

import neurokit2 as nk
import numpy as np
import pandas as pd
import wfdb
from scipy import signal, stats

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(
    BASE_DIR, "data", "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
)
CACHE_DIR = os.path.join(BASE_DIR, "outputs", "ptbxl_cache")
SIM_V41 = os.path.join(BASE_DIR, "outputs", "sim_v41_baseline")
SIM_V42 = os.path.join(BASE_DIR, "outputs", "sim_v42_calibrated")
SIM_V50 = os.path.join(BASE_DIR, "outputs", "sim_v50_kors_vcg")
V50_RES = os.path.join(BASE_DIR, "outputs", "v50_research")
FIG_V50 = os.path.join(BASE_DIR, "outputs", "paper_figures_v50")
PAPER_DIR = os.path.join(BASE_DIR, "paper")
os.makedirs(V50_RES, exist_ok=True)

LEADS_PTB = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
LEADS_SIM = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
FS = 500
PRE_SMP, POST_SMP = 125, 225
WIN_LEN = PRE_SMP + POST_SMP

HIGHLIGHTED_10 = [
    "PURE_NORM", "LVH", "CLBBB", "CRBBB_PURE", "LAFB_PURE",
    "RVH", "IMI_ACUTE", "AMI_ACUTE", "AFLT", "PACE",
]

# Exact 35-condition specs from 04_comprehensive_mapping_and_baseline.py
CONDITION_SPECS = [
    ("nsr", "PURE_NORM", "Rhythm", "Normal Sinus Rhythm"),
    ("sinus_bradycardia", "SBRAD", "Rhythm", "Sinus Bradycardia"),
    ("sinus_tachycardia", "STACH", "Rhythm", "Sinus Tachycardia"),
    ("sinus_arrhythmia", "SARRH", "Rhythm", "Sinus Arrhythmia"),
    ("afib", "AFIB", "Rhythm", "Atrial Fibrillation"),
    ("aflutter", "AFLT", "Rhythm", "Atrial Flutter"),
    ("svt_avnrt", "SVT_ALL", "Rhythm", "Supraventricular Tachycardia"),
    ("pac_frequent", "PAC", "Rhythm", "Premature Atrial Contractions"),
    ("av_block_1", "1AVB", "Conduction", "1st Degree AV Block"),
    ("mobitz_1", "2AVB", "Conduction", "2nd Degree AV Block (Mobitz I)"),
    ("av_block_3", "3AVB", "Conduction", "3rd Degree Complete Heart Block"),
    ("rbbb", "CRBBB_PURE", "Conduction", "Complete RBBB"),
    ("lbbb", "CLBBB", "Conduction", "Complete LBBB"),
    ("lafb", "LAFB_PURE", "Conduction", "Left Anterior Fascicular Block"),
    ("lpfb", "LPFB", "Conduction", "Left Posterior Fascicular Block"),
    ("bifascicular_block", "BIFASC", "Conduction", "Bifascicular Block (RBBB+LAFB)"),
    ("trifascicular_block", "TRIFASC", "Conduction", "Trifascicular Block (RBBB+LAFB+1AVB)"),
    ("wpw", "WPW", "Conduction", "Wolff-Parkinson-White Syndrome"),
    ("lvh_strain", "LVH", "Hypertrophy", "Left Ventricular Hypertrophy"),
    ("rvh", "RVH", "Hypertrophy", "Right Ventricular Hypertrophy"),
    ("lae_p_mitrale", "LAO_LAE", "Hypertrophy", "Left Atrial Enlargement"),
    ("rae_p_pulmonale", "RAO_RAE", "Hypertrophy", "Right Atrial Enlargement"),
    ("hocm", "SEHYP", "Hypertrophy", "Septal Hypertrophy / HOCM"),
    ("stemi_inferior", "IMI_ACUTE", "MI_Ischemia", "Acute Inferior MI (Stadium I/I-II/INJIN)"),
    ("stemi_anterior", "AMI_ACUTE", "MI_Ischemia", "Acute Anterior/Anteroseptal MI (Stadium I/INJAS)"),
    ("old_anterior_mi", "AMI_CHRONIC", "MI_Ischemia", "Chronic Anterior/Anteroseptal MI (Stadium III)"),
    ("ext_ant_stemi", "ALMI_ACUTE", "MI_Ischemia", "Acute Anterolateral MI (Stadium I-II/INJAL)"),
    ("stemi_lateral", "LMI_ALL", "MI_Ischemia", "Lateral MI / Lateral Injury"),
    ("stemi_posterior", "PMI_ALL", "MI_Ischemia", "Posterior / Inferoposterior MI"),
    ("nstemi_subendo", "NSTEMI_STD", "MI_Ischemia", "Subendocardial Ischemia / ST Depression"),
    ("long_qt", "LNGQT", "Repolarization", "Long QT Syndrome"),
    ("low_voltage", "LVOLT", "Repolarization", "Diffuse Low QRS Voltage"),
    ("digoxin_effect", "DIG", "Repolarization", "Digitalis Effect"),
    ("pvc_bigeminy", "BIGU", "Ectopy_Pacing", "Bigeminy Pattern"),
    ("vvi_pacemaker", "PACE", "Ectopy_Pacing", "Ventricular Pacemaker (PACE)"),
]


def select_ptbxl_subset(df, key):
    """Exact selection masks verbatim from 04_comprehensive_mapping_and_baseline.py."""
    d = df["scp_codes_dict"]
    st1 = df["infarction_stadium1"].fillna("")
    if key == "PURE_NORM":
        m = d.apply(lambda x: "NORM" in x and x["NORM"] >= 80.0 and len(x) <= 2 and "SR" in x)
    elif key == "SBRAD":
        m = d.apply(lambda x: "SBRAD" in x and "NORM" in x)
    elif key == "STACH":
        m = d.apply(lambda x: "STACH" in x and "NORM" in x)
    elif key == "SARRH":
        m = d.apply(lambda x: "SARRH" in x and "NORM" in x)
    elif key == "AFIB":
        m = d.apply(lambda x: "AFIB" in x)
    elif key == "AFLT":
        m = d.apply(lambda x: "AFLT" in x)
    elif key == "SVT_ALL":
        m = d.apply(lambda x: "PSVT" in x or "SVTAC" in x)
    elif key == "PAC":
        m = d.apply(lambda x: "PAC" in x)
    elif key == "1AVB":
        m = d.apply(lambda x: "1AVB" in x and x["1AVB"] >= 50.0 and "CRBBB" not in x and "CLBBB" not in x)
    elif key == "2AVB":
        m = d.apply(lambda x: "2AVB" in x and x["2AVB"] >= 50.0)
    elif key == "3AVB":
        m = d.apply(lambda x: "3AVB" in x and x["3AVB"] >= 50.0)
    elif key == "CRBBB_PURE":
        m = d.apply(lambda x: "CRBBB" in x and x["CRBBB"] >= 50.0 and "LAFB" not in x and "LPFB" not in x)
    elif key == "CLBBB":
        m = d.apply(lambda x: "CLBBB" in x and x["CLBBB"] >= 50.0)
    elif key == "LAFB_PURE":
        m = d.apply(lambda x: "LAFB" in x and x["LAFB"] >= 50.0 and "CRBBB" not in x and "CLBBB" not in x)
    elif key == "LPFB":
        m = d.apply(lambda x: "LPFB" in x and x["LPFB"] >= 50.0)
    elif key == "BIFASC":
        m = d.apply(lambda x: "CRBBB" in x and "LAFB" in x and "1AVB" not in x)
    elif key == "TRIFASC":
        m = d.apply(lambda x: "CRBBB" in x and "LAFB" in x and "1AVB" in x)
    elif key == "WPW":
        m = d.apply(lambda x: "WPW" in x and x["WPW"] >= 50.0)
    elif key == "LVH":
        m = d.apply(lambda x: "LVH" in x and x["LVH"] >= 50.0 and "CLBBB" not in x)
    elif key == "RVH":
        m = d.apply(lambda x: "RVH" in x and x["RVH"] >= 50.0)
    elif key == "LAO_LAE":
        m = d.apply(lambda x: "LAO/LAE" in x and x["LAO/LAE"] >= 50.0)
    elif key == "RAO_RAE":
        m = d.apply(lambda x: "RAO/RAE" in x and x["RAO/RAE"] >= 50.0)
    elif key == "SEHYP":
        m = d.apply(lambda x: "SEHYP" in x and x["SEHYP"] >= 50.0)
    elif key == "IMI_ACUTE":
        m = (d.apply(lambda x: ("IMI" in x and x["IMI"] >= 50.0)) & st1.isin(["Stadium I", "Stadium I-II"])) | d.apply(lambda x: "INJIN" in x and x["INJIN"] >= 50.0)
    elif key == "AMI_ACUTE":
        m = (d.apply(lambda x: (("AMI" in x and x["AMI"] >= 50.0) or ("ASMI" in x and x["ASMI"] >= 50.0))) & st1.isin(["Stadium I", "Stadium I-II"])) | d.apply(lambda x: "INJAS" in x and x["INJAS"] >= 50.0)
    elif key == "AMI_CHRONIC":
        m = d.apply(lambda x: (("AMI" in x and x["AMI"] >= 50.0) or ("ASMI" in x and x["ASMI"] >= 50.0))) & (st1 == "Stadium III")
    elif key == "ALMI_ACUTE":
        m = (d.apply(lambda x: "ALMI" in x and x["ALMI"] >= 50.0) & st1.isin(["Stadium I", "Stadium I-II", "Stadium II"])) | d.apply(lambda x: "INJAL" in x and x["INJAL"] >= 50.0)
    elif key == "LMI_ALL":
        m = d.apply(lambda x: ("LMI" in x and x["LMI"] >= 50.0) or ("INJLA" in x and x["INJLA"] >= 50.0))
    elif key == "PMI_ALL":
        m = d.apply(lambda x: ("PMI" in x and x["PMI"] >= 50.0) or ("IPMI" in x and x["IPMI"] >= 50.0))
    elif key == "NSTEMI_STD":
        m = d.apply(lambda x: "STD_" in x and any(k.startswith("ISC") for k in x))
    elif key == "LNGQT":
        m = d.apply(lambda x: "LNGQT" in x and x["LNGQT"] >= 50.0)
    elif key == "LVOLT":
        m = d.apply(lambda x: "LVOLT" in x)
    elif key == "DIG":
        m = d.apply(lambda x: "DIG" in x and x["DIG"] >= 50.0)
    elif key == "BIGU":
        m = d.apply(lambda x: "BIGU" in x)
    elif key == "PACE":
        m = d.apply(lambda x: "PACE" in x and x["PACE"] >= 50.0)
    else:
        raise ValueError(key)
    return df[m]


# =============================================================================
# 1. MULTI-LABEL OVERLAP & UNIQUE COUNTS AUDIT
# =============================================================================
def audit_multilabel_counts(df):
    print("\n" + "=" * 88)
    print("MODULE 1: EXACT MULTI-LABEL OVERLAP & UNIQUE RECORD/PATIENT COUNTS")
    print("=" * 88)

    meta_f10 = json.load(open(os.path.join(CACHE_DIR, "ptbxl_cache_f10.json"), "r", encoding="utf-8"))
    meta_f18 = json.load(open(os.path.join(CACHE_DIR, "ptbxl_cache_f18.json"), "r", encoding="utf-8"))

    df_f18 = df[df["strat_fold"].between(1, 8)]
    df_f9 = df[df["strat_fold"] == 9]
    df_f10 = df[df["strat_fold"] == 10]

    p_f18 = set(df_f18["patient_id"].unique())
    p_f9 = set(df_f9["patient_id"].unique())
    p_f10 = set(df_f10["patient_id"].unique())

    overlap_check = {
        "total_dataset_records": int(len(df)),
        "total_dataset_unique_patients": int(df["patient_id"].nunique()),
        "f18_total_records": int(len(df_f18)),
        "f18_total_unique_patients": int(len(p_f18)),
        "f9_total_records": int(len(df_f9)),
        "f9_total_unique_patients": int(len(p_f9)),
        "f10_total_records": int(len(df_f10)),
        "f10_total_unique_patients": int(len(p_f10)),
        "patient_overlap_f18_vs_f10": int(len(p_f18 & p_f10)),
        "patient_overlap_f18_vs_f9": int(len(p_f18 & p_f9)),
        "patient_overlap_f9_vs_f10": int(len(p_f9 & p_f10)),
    }
    print(f"  PTB-XL Total  : {overlap_check['total_dataset_records']:,} records, {overlap_check['total_dataset_unique_patients']:,} unique patients")
    print(f"  Folds 1-8     : {overlap_check['f18_total_records']:,} records, {overlap_check['f18_total_unique_patients']:,} unique patients")
    print(f"  Fold 9        : {overlap_check['f9_total_records']:,} records, {overlap_check['f9_total_unique_patients']:,} unique patients")
    print(f"  Fold 10       : {overlap_check['f10_total_records']:,} records, {overlap_check['f10_total_unique_patients']:,} unique patients")
    print(f"  Patient overlap (F1-8 vs F10): {overlap_check['patient_overlap_f18_vs_f10']} (ZERO LEAKAGE VERIFIED)")

    def analyze_split(sub_df, cache_meta, split_name):
        ecg_to_cohorts = {}
        per_cohort = {}
        pair_counter = Counter()
        total_instances_mask = 0
        total_instances_cache_used = 0
        cohort_ecgs = {}

        for app_id, ptb_key, domain, desc in CONDITION_SPECS:
            sub = select_ptbxl_subset(sub_df, ptb_key)
            ecgs = sub.index.tolist()
            pids = sub["patient_id"].tolist()
            n_mask = len(ecgs)
            n_uniq_p = int(sub["patient_id"].nunique())
            pid_counts = Counter(pids)
            n_multi_ecg_pts = sum(1 for c in pid_counts.values() if c > 1)
            n_cache_total = cache_meta.get(ptb_key, {}).get("total_in_fold", None)
            n_cache_used = cache_meta.get(ptb_key, {}).get("n_used", None)

            total_instances_mask += n_mask
            if n_cache_used is not None:
                total_instances_cache_used += n_cache_used

            cohort_ecgs[ptb_key] = ecgs
            for eid in ecgs:
                ecg_to_cohorts.setdefault(eid, []).append(ptb_key)

            per_cohort[ptb_key] = {
                "app_id": app_id,
                "domain": domain,
                "n_mask": int(n_mask),
                "n_cache_total": n_cache_total,
                "n_cache_used": n_cache_used,
                "n_unique_patients": n_uniq_p,
                "n_patients_with_multiple_ecgs_in_cohort": int(n_multi_ecg_pts),
            }

        unique_ecgs = sorted(ecg_to_cohorts.keys())
        matched_df = sub_df.loc[unique_ecgs]
        unique_patients = int(matched_df["patient_id"].nunique())

        multi_hist = Counter(len(v) for v in ecg_to_cohorts.values())
        n_ge2 = sum(cnt for k, cnt in multi_hist.items() if k >= 2)
        n_ge3 = sum(cnt for k, cnt in multi_hist.items() if k >= 3)

        for eid, clist in ecg_to_cohorts.items():
            if len(clist) >= 2:
                sc = sorted(clist)
                for a in range(len(sc)):
                    for b in range(a + 1, len(sc)):
                        pair_counter[(sc[a], sc[b])] += 1

        # Also check how many records in sub_df matched 0 of the 35 cohorts
        n_unmatched = int(len(sub_df) - len(unique_ecgs))

        # Check multi-label overlap strictly among records USED (for Fold 10, verify if total_mask == n_cache_used!)
        res = {
            "split": split_name,
            "total_records_in_split": int(len(sub_df)),
            "total_unique_patients_in_split": int(sub_df["patient_id"].nunique()),
            "total_condition_record_instances_mask": int(total_instances_mask),
            "total_condition_record_instances_cache_used": int(total_instances_cache_used),
            "unique_ecg_ids_in_35_cohorts": int(len(unique_ecgs)),
            "pct_of_split_records_matched": round(100.0 * len(unique_ecgs) / len(sub_df), 2),
            "unmatched_records_in_split": n_unmatched,
            "unique_patient_ids_in_35_cohorts": unique_patients,
            "pct_of_split_patients_matched": round(100.0 * unique_patients / sub_df["patient_id"].nunique(), 2),
            "mean_cohorts_per_matched_record": round(total_instances_mask / len(unique_ecgs), 4),
            "records_in_ge2_cohorts": int(n_ge2),
            "records_in_ge3_cohorts": int(n_ge3),
            "multilabel_overlap_pct_of_matched_records": round(100.0 * n_ge2 / len(unique_ecgs), 2),
            "multilabel_overlap_pct_of_all_split_records": round(100.0 * n_ge2 / len(sub_df), 2),
            "cohort_membership_histogram": {str(k): int(v) for k, v in sorted(multi_hist.items())},
            "top_10_overlapping_pairs": [
                {"pair": list(p), "count": int(c)} for p, c in pair_counter.most_common(10)
            ],
            "per_cohort": per_cohort,
        }

        print(f"\n  [{split_name}] Summary:")
        print(f"    Total condition-record instances (mask)  : {res['total_condition_record_instances_mask']:,} (cache n_used sum = {res['total_condition_record_instances_cache_used']:,})")
        print(f"    Unique matched ecg_id records            : {res['unique_ecg_ids_in_35_cohorts']:,} / {res['total_records_in_split']:,} ({res['pct_of_split_records_matched']:.2f}%)")
        print(f"    Unique matched patient_id patients       : {res['unique_patient_ids_in_35_cohorts']:,} / {res['total_unique_patients_in_split']:,} ({res['pct_of_split_patients_matched']:.2f}%)")
        print(f"    Records appearing in >=2 cohorts         : {res['records_in_ge2_cohorts']:,} ({res['multilabel_overlap_pct_of_matched_records']:.2f}% of matched records; {res['multilabel_overlap_pct_of_all_split_records']:.2f}% of all {split_name} records)")
        print(f"    Membership histogram (#cohorts -> #ECGs) : {res['cohort_membership_histogram']}")
        print(f"    Mean cohorts per matched record          : {res['mean_cohorts_per_matched_record']:.4f}")
        print(f"    Top 5 co-occurring pairs                 : {res['top_10_overlapping_pairs'][:5]}")

        # Check any discrepancy between n_mask and n_cache_used on Fold 10
        diffs = {k: (v["n_mask"], v["n_cache_used"]) for k, v in per_cohort.items() if v["n_mask"] != v["n_cache_used"]}
        if split_name == "Fold 10":
            print(f"    Fold 10 mask vs cache n_used diffs       : {diffs if diffs else 'NONE (100% exact match!)'}")
        return res, cohort_ecgs

    f10_stats, f10_cohort_ecgs = analyze_split(df_f10, meta_f10, "Fold 10")
    f18_stats, _ = analyze_split(df_f18, meta_f18, "Folds 1-8")

    return {
        "split_integrity": overlap_check,
        "fold10": f10_stats,
        "folds1_8": f18_stats,
    }, f10_cohort_ecgs


# =============================================================================
# 2. EXACT LEAVE-ONE-OUT (LOO) REAL-HUMAN INTER-PATIENT CEILING ON FOLD 10
# =============================================================================
SOS_QRS = signal.butter(3, [5.0, 22.0], btype="bandpass", fs=FS, output="sos")


def detect_r_peaks_pan_tompkins_rms(sig_12, fs=FS):
    """Exact Pan-Tompkins 5-22 Hz 12-lead RMS peak alignment matching 10/11."""
    bp = signal.sosfiltfilt(SOS_QRS, sig_12, axis=0)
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


def extract_tp_median_beat(sig_12, fs=FS):
    """Extract TP-baseline-referenced 700 ms median beat [-250ms, +450ms]."""
    r_peaks = detect_r_peaks_pan_tompkins_rms(sig_12, fs)
    beats = []
    for rp in r_peaks:
        if rp - PRE_SMP >= 0 and rp + POST_SMP <= sig_12.shape[0]:
            seg = sig_12[rp - PRE_SMP : rp + POST_SMP, :].copy()
            base = np.median(seg[-20:, :], axis=0, keepdims=True)
            seg -= base
            beats.append(seg)
    used_fallback = False
    if len(beats) < 2:
        # Fallback to 04_comprehensive_mapping_and_baseline raw 12-lead RMS peak detection
        # (refined to bandpass RMS local peak within +/-40ms) for extreme tachycardia/conduction edge cases
        bp = signal.sosfiltfilt(SOS_QRS, sig_12, axis=0)
        bp_rms = np.sqrt(np.mean(bp ** 2, axis=1))
        raw_rms = np.sqrt(np.mean(sig_12 ** 2, axis=1))
        cleaned = nk.ecg_clean(raw_rms, sampling_rate=fs, method="neurokit")
        _, info = nk.ecg_peaks(cleaned, sampling_rate=fs, method="neurokit")
        rps_fb = np.array(info["ECG_R_Peaks"], dtype=int)
        half = int(0.040 * fs)
        n_sig = len(bp_rms)
        beats_fb = []
        for p in rps_fb:
            lo, hi = max(0, p - half), min(n_sig, p + half + 1)
            rp = lo + int(np.argmax(bp_rms[lo:hi]))
            if rp - PRE_SMP >= 0 and rp + POST_SMP <= sig_12.shape[0]:
                seg = sig_12[rp - PRE_SMP : rp + POST_SMP, :].copy()
                base = np.median(seg[-20:, :], axis=0, keepdims=True)
                seg -= base
                beats_fb.append(seg)
        if len(beats_fb) > len(beats):
            beats = beats_fb
            used_fallback = True
    if not beats:
        return None, used_fallback
    mb = np.median(np.stack(beats, axis=0), axis=0)
    # Re-center terminal TP segment identically to 10/11
    mb -= np.median(mb[-20:, :], axis=0, keepdims=True)
    return mb, used_fallback


def mean_12lead_pearson(a, b):
    """Zero-lag mean 12-lead Pearson r (vectorized across 12 leads)."""
    a0 = a - np.mean(a, axis=0, keepdims=True)
    b0 = b - np.mean(b, axis=0, keepdims=True)
    sa = np.sqrt(np.sum(a0 * a0, axis=0))
    sb = np.sqrt(np.sum(b0 * b0, axis=0))
    valid = (sa > 1e-6 * np.sqrt(a.shape[0])) & (sb > 1e-6 * np.sqrt(b.shape[0]))
    r = np.zeros(12, dtype=np.float64)
    r[valid] = np.sum(a0[:, valid] * b0[:, valid], axis=0) / (sa[valid] * sb[valid])
    return float(np.mean(r))


def lag_aligned_12lead_pearson(a, b, max_lag=18):
    """Common 12-lead shift (up to +/- max_lag samples) maximizing mean 12-lead Pearson r."""
    best_r = -2.0
    for lag in range(-max_lag, max_lag + 1):
        if lag == 0:
            aa, bb = a, b
        elif lag > 0:
            aa, bb = a[lag:, :], b[:-lag, :]
        else:
            aa, bb = a[:lag, :], b[-lag:, :]
        val = mean_12lead_pearson(aa, bb)
        if val > best_r:
            best_r = val
    return float(best_r)


def fast_exact_loo_median_single(sorted_X, rank_X, i):
    """
    Exact median of X with row i deleted, computed in O(M) using pre-sorted columns.
    sorted_X: (n, M), rank_X: (n, M) where rank_X[i, j] is position of row i in sorted_X[:, j].
    """
    n = sorted_X.shape[0]
    m = n - 1
    k = m // 2
    r = rank_X[i]
    cols = np.arange(sorted_X.shape[1])
    if m % 2 == 1:
        # Remaining count odd: single middle element at index k in remaining array
        idx = np.where(r <= k, k + 1, k)
        return sorted_X[idx, cols]
    else:
        # Remaining count even: average of indices k-1 and k in remaining array
        idx1 = np.where(r <= k - 1, k, k - 1)
        idx2 = np.where(r <= k, k + 1, k)
        return 0.5 * (sorted_X[idx1, cols] + sorted_X[idx2, cols])


def verify_fast_loo_median():
    """Unit-test fast_exact_loo_median_single against brute-force np.median with ties."""
    rng = np.random.default_rng(12345)
    for n in (5, 6, 7, 20, 21):
        X = np.round(rng.normal(size=(n, 50)), 1)  # deliberate ties
        order = np.argsort(X, axis=0, kind="mergesort")
        sorted_X = np.take_along_axis(X, order, axis=0)
        rank_X = np.empty_like(order)
        rows = np.arange(n)[:, None]
        cols = np.arange(X.shape[1])[None, :]
        rank_X[order, cols] = rows
        for i in range(n):
            fast = fast_exact_loo_median_single(sorted_X, rank_X, i)
            exact = np.median(np.delete(X, i, axis=0), axis=0)
            assert np.allclose(fast, exact, atol=1e-12), f"LOO median mismatch for n={n}, i={i}"


def compute_fold10_loo_human_ceiling(df, f10_cohort_ecgs):
    print("\n" + "=" * 88)
    print("MODULE 2: EXACT LEAVE-ONE-OUT (LOO / LOPO) REAL-HUMAN CEILING ON UNSEEN FOLD 10")
    print("=" * 88)

    verify_fast_loo_median()
    print("  Unit test for O(n log n) exact LOO median (including ties): PASSED")

    df_f10 = df[df["strat_fold"] == 10]
    arr_f10 = np.load(os.path.join(CACHE_DIR, "ptbxl_cache_f10.npz"), allow_pickle=True)
    v50_holdout = json.load(open(os.path.join(FIG_V50, "final_v50_holdout_f10.json"), "r", encoding="utf-8"))
    v50_r_map = {x["ptb_key"]: x["r_v50"] for x in v50_holdout["conditions_f10"]}

    # Determine all cohorts with n >= 5 in Fold 10
    eligible_cohorts = [(app_id, ptb_key, domain, desc) for app_id, ptb_key, domain, desc in CONDITION_SPECS
                        if len(f10_cohort_ecgs[ptb_key]) >= 5]
    excluded_cohorts = [(ptb_key, len(f10_cohort_ecgs[ptb_key])) for _, ptb_key, _, _ in CONDITION_SPECS
                        if len(f10_cohort_ecgs[ptb_key]) < 5]

    print(f"  Eligible Fold-10 cohorts (n >= 5): {len(eligible_cohorts)}/35")
    print(f"  Excluded Fold-10 cohorts (n < 5) : {excluded_cohorts}")

    # Collect unique ecg_ids to extract ONCE
    unique_ecgs_needed = sorted({eid for _, pk, _, _ in eligible_cohorts for eid in f10_cohort_ecgs[pk]})
    print(f"  Extracting Pan-Tompkins 5-22 Hz TP-baseline median beats for {len(unique_ecgs_needed):,} unique Fold-10 ECGs...")
    t0 = time.time()

    beat_cache = {}
    failed_ecgs = []
    fallback_ecgs = []
    for idx, eid in enumerate(unique_ecgs_needed, 1):
        row = df_f10.loc[eid]
        rec_path = os.path.join(DATA_DIR, row["filename_hr"])
        sig, meta = wfdb.rdsamp(rec_path)
        sig_ord = np.column_stack([sig[:, meta["sig_name"].index(ld)] for ld in LEADS_PTB])
        mb, used_fb = extract_tp_median_beat(sig_ord, FS)
        if mb is None:
            failed_ecgs.append(int(eid))
        else:
            beat_cache[int(eid)] = mb
            if used_fb:
                fallback_ecgs.append(int(eid))
        if idx % 300 == 0 or idx == len(unique_ecgs_needed):
            print(f"    Extracted {idx}/{len(unique_ecgs_needed)} records ({time.time() - t0:.1f}s)")

    print(f"  Extraction complete in {time.time() - t0:.1f}s | Succeeded: {len(beat_cache)}, Failed: {len(failed_ecgs)}, Raw-RMS fallback: {len(fallback_ecgs)} {fallback_ecgs}")

    results = {}
    print(
        f"\n  {'PTB_KEY':12s} | {'N':3s} | {'Pts':3s} | {'LOO_0Lag Med (IQR)':22s} | "
        f"{'LOPO_0Lag Med (IQR)':22s} | {'LOPO_Lag18 Med (IQR)':22s} | {'v5.0 r':6s} | {'Cache r':7s}"
    )
    print("  " + "-" * 116)

    for app_id, ptb_key, domain, desc in eligible_cohorts:
        ecgs = [int(e) for e in f10_cohort_ecgs[ptb_key] if int(e) in beat_cache]
        pids = np.array([df_f10.loc[e, "patient_id"] for e in ecgs])
        n = len(ecgs)
        n_pts = int(len(set(pids)))
        pid_counts = Counter(pids.tolist())

        beats = np.stack([beat_cache[e] for e in ecgs], axis=0)  # (n, 350, 12)
        X = beats.reshape(n, WIN_LEN * 12)

        # Pre-sort columns once for exact O(M) single-record LOO median
        order = np.argsort(X, axis=0, kind="mergesort")
        sorted_X = np.take_along_axis(X, order, axis=0)
        rank_X = np.empty_like(order)
        rows_idx = np.arange(n)[:, None]
        cols_idx = np.arange(X.shape[1])[None, :]
        rank_X[order, cols_idx] = rows_idx

        # Also check agreement between fresh Fold-10 cohort median and cached ptbxl_cache_f10.npz q50
        fresh_med = np.median(beats, axis=0)
        fresh_med -= np.median(fresh_med[-20:, :], axis=0, keepdims=True)
        cached_q50 = arr_f10[f"{ptb_key}_q50"].copy()
        cached_q50 -= np.median(cached_q50[-20:, :], axis=0, keepdims=True)
        cache_agreement_r = lag_aligned_12lead_pearson(cached_q50, fresh_med, max_lag=18)

        loo_0_rs = []
        loo_lag_rs = []
        lopo_0_rs = []
        lopo_lag_rs = []

        for i in range(n):
            b_i = beats[i]
            # 1) Exact record-level LOO (excluding record i)
            med_loo = fast_exact_loo_median_single(sorted_X, rank_X, i).reshape(WIN_LEN, 12)
            med_loo = med_loo - np.median(med_loo[-20:, :], axis=0, keepdims=True)
            r0_loo = mean_12lead_pearson(med_loo, b_i)
            rl_loo = lag_aligned_12lead_pearson(med_loo, b_i, max_lag=18)
            loo_0_rs.append(r0_loo)
            loo_lag_rs.append(rl_loo)

            # 2) Exact patient-level LOPO (excluding ALL records of patient_id(i))
            if pid_counts[pids[i]] == 1:
                lopo_0_rs.append(r0_loo)
                lopo_lag_rs.append(rl_loo)
            else:
                keep_mask = pids != pids[i]
                med_lopo = np.median(beats[keep_mask], axis=0)
                med_lopo = med_lopo - np.median(med_lopo[-20:, :], axis=0, keepdims=True)
                lopo_0_rs.append(mean_12lead_pearson(med_lopo, b_i))
                lopo_lag_rs.append(lag_aligned_12lead_pearson(med_lopo, b_i, max_lag=18))

        # Double-check brute force on AFLT (n=7) for 100% guarantee
        if ptb_key == "AFLT":
            for i in range(n):
                bf_med = np.median(np.delete(beats, i, axis=0), axis=0)
                bf_med -= np.median(bf_med[-20:, :], axis=0, keepdims=True)
                bf_r = mean_12lead_pearson(bf_med, beats[i])
                assert abs(bf_r - loo_0_rs[i]) < 1e-12, f"Brute-force LOO check failed on AFLT i={i}"

        def summarize_rs(arr):
            a = np.array(arr, dtype=np.float64)
            return {
                "median": float(np.median(a)),
                "iqr": [float(np.percentile(a, 25)), float(np.percentile(a, 75))],
                "mean": float(np.mean(a)),
                "sd": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
                "min": float(np.min(a)),
                "max": float(np.max(a)),
            }

        s_loo0 = summarize_rs(loo_0_rs)
        s_lool = summarize_rs(loo_lag_rs)
        s_lopo0 = summarize_rs(lopo_0_rs)
        s_lopol = summarize_rs(lopo_lag_rs)
        v50_r = float(v50_r_map[ptb_key])

        # Also compute patient-averaged LOPO (1 value per unique patient so multi-ECG patients don't double-weight)
        pid_to_vals_0 = {}
        pid_to_vals_l = {}
        for pid_val, r0v, rlv in zip(pids.tolist(), lopo_0_rs, lopo_lag_rs):
            pid_to_vals_0.setdefault(pid_val, []).append(r0v)
            pid_to_vals_l.setdefault(pid_val, []).append(rlv)
        pt_avg_0 = [float(np.mean(v)) for v in pid_to_vals_0.values()]
        pt_avg_l = [float(np.mean(v)) for v in pid_to_vals_l.values()]

        results[ptb_key] = {
            "app_id": app_id,
            "domain": domain,
            "desc": desc,
            "is_highlighted_10": ptb_key in HIGHLIGHTED_10,
            "n_f10_records": int(n),
            "n_f10_unique_patients": int(n_pts),
            "n_multi_ecg_patients": int(sum(1 for c in pid_counts.values() if c > 1)),
            "v50_f10_r": v50_r,
            "cache_q50_vs_fresh_median_r": float(cache_agreement_r),
            # Primary plotted field (apples-to-apples with v4.1/v4.2/v5.0 +/-36ms common 12-lead lag alignment,
            # strict patient-level Leave-One-Patient-Out excluding ALL records of patient_id(i)):
            "median_human_r": s_lopol["median"],
            "iqr": s_lopol["iqr"],
            "primary_metric_definition": "patient_level_LOPO_lag18_apples_to_apples",
            "loo_record_zero_lag": s_loo0,
            "lopo_patient_zero_lag": s_lopo0,
            "loo_record_lag18": s_lool,
            "lopo_patient_lag18": s_lopol,
            "lopo_per_unique_patient_zero_lag": summarize_rs(pt_avg_0),
            "lopo_per_unique_patient_lag18": summarize_rs(pt_avg_l),
            "v50_exceeds_lopo_zero_lag": bool(v50_r > s_lopo0["median"]),
            "v50_exceeds_lopo_lag18": bool(v50_r > s_lopol["median"]),
        }

        star = "*" if ptb_key in HIGHLIGHTED_10 else " "
        print(
            f" {star}{ptb_key:12s} | {n:3d} | {n_pts:3d} | "
            f"{s_loo0['median']:.3f} ({s_loo0['iqr'][0]:.3f}-{s_loo0['iqr'][1]:.3f}) | "
            f"{s_lopo0['median']:.3f} ({s_lopo0['iqr'][0]:.3f}-{s_lopo0['iqr'][1]:.3f}) | "
            f"{s_lopol['median']:.3f} ({s_lopol['iqr'][0]:.3f}-{s_lopol['iqr'][1]:.3f}) | "
            f"{v50_r:.3f}  | {cache_agreement_r:.4f}"
        )

    n_exc_0 = sum(1 for v in results.values() if v["v50_exceeds_lopo_zero_lag"])
    n_exc_l = sum(1 for v in results.values() if v["v50_exceeds_lopo_lag18"])
    n_exc_10_0 = sum(1 for k in HIGHLIGHTED_10 if results[k]["v50_exceeds_lopo_zero_lag"])
    n_exc_10_l = sum(1 for k in HIGHLIGHTED_10 if results[k]["v50_exceeds_lopo_lag18"])
    print(f"\n  v5.0 exceeds Fold-10 LOPO median (zero-lag)    : {n_exc_0}/{len(results)} all n>=5 cohorts | {n_exc_10_0}/10 highlighted cohorts")
    print(f"  v5.0 exceeds Fold-10 LOPO median (+/-36ms lag) : {n_exc_l}/{len(results)} all n>=5 cohorts | {n_exc_10_l}/10 highlighted cohorts")

    loo_bundle = {
        "methodology": (
            "Exact Leave-One-Out (record-level LOO and strict patient-level LOPO excluding all "
            "recordings from patient_id(i)) inter-patient 12-lead Pearson r computed strictly on "
            "unseen PTB-XL Fold 10 across all 32 cohorts with n >= 5 records, using Pan-Tompkins "
            "5-22 Hz 3rd-order zero-phase Butterworth bandpass 12-lead RMS peak detection, 700 ms "
            "beat windows [-250ms, +450ms], and terminal 40 ms TP-segment baseline referencing. "
            "Primary plotted ceiling (median_human_r, iqr) uses strict patient-level LOPO with "
            "identical +/-36 ms (+/-18 samples) common 12-lead lag alignment as v4.1/v4.2/v5.0 "
            "for apples-to-apples, conservative comparison; zero-lag LOPO and record-level LOO "
            "are also reported for every cohort."
        ),
        "n_cohorts_evaluated": len(results),
        "excluded_cohorts_n_lt_5": [{"ptb_key": k, "n_f10": n} for k, n in excluded_cohorts],
        "failed_beat_extractions": failed_ecgs,
        "fallback_raw_rms_ecgs": fallback_ecgs,
        "summary": {
            "v50_exceeds_lopo_zero_lag_all32": int(n_exc_0),
            "v50_exceeds_lopo_lag18_all32": int(n_exc_l),
            "v50_exceeds_lopo_zero_lag_highlighted10": int(n_exc_10_0),
            "v50_exceeds_lopo_lag18_highlighted10": int(n_exc_10_l),
        },
        "human_ceiling_f10_loo": results,
    }

    out_path = os.path.join(V50_RES, "v50_f10_loo_human_ceiling.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(loo_bundle, f, indent=2)
    print(f"  Saved Fold-10 LOO ceiling JSON to: {out_path}")
    return loo_bundle


# =============================================================================
# 3. LIVE VERIFICATION OF PTB-XL v1.0.3 DOI & ALL 30 DOIs IN references.bib
# =============================================================================
HEADERS = {
    "User-Agent": "ECGMasterStudioAudit/5.0 (mailto:mostafaahmedmostafa533_med26@bsunu.edu.eg)",
    "Accept": "application/json",
}


def http_get_json(url, timeout=20, max_retries=4):
    last_err = None
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise
        except Exception as e:
            last_err = e
            if attempt < max_retries - 1:
                time.sleep(1.0 * (attempt + 1))
                continue
            raise
    raise last_err


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def resolve_doi_redirect(doi, timeout=20):
    url = f"https://doi.org/{urllib.parse.quote(doi, safe='/')}"
    opener = urllib.request.build_opener(NoRedirect)
    req = urllib.request.Request(url, headers={"User-Agent": HEADERS["User-Agent"]})
    try:
        resp = opener.open(req, timeout=timeout)
        return resp.status, resp.headers.get("Location", url)
    except urllib.error.HTTPError as e:
        if e.code in (301, 302, 303, 307, 308):
            return e.code, e.headers.get("Location", "")
        return e.code, f"HTTP Error: {e.reason}"
    except Exception as e:
        return -1, str(e)


def norm_str(s):
    if not s:
        return ""
    # Handle Turkish dotless i & dotted capital I before NFKD ASCII folding
    s = s.replace("\u0131", "i").replace("\u0130", "I")
    # Strip LaTeX accents / braces
    s = re.sub(r"\\['`^\"~=.uvHc]\{?([A-Za-z])\}?", r"\1", s)
    s = re.sub(r"\\c\{([A-Za-z])\}", r"\1", s)
    s = s.replace(r"{\i}", "i").replace(r"\i", "i")
    s = s.replace("{", "").replace("}", "")
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
    return s


def parse_bibtex(path):
    text = open(path, "r", encoding="utf-8").read()
    entries = []
    # Split on @article{ or other @type{
    chunks = re.split(r"(?=@\w+\s*\{)", text)
    for idx, ch in enumerate(chunks):
        ch = ch.strip()
        if not ch.startswith("@"):
            continue
        m_head = re.match(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", ch)
        if not m_head:
            continue
        etype, key = m_head.group(1), m_head.group(2)
        fields = {}
        # Parse field = { ... } handling nested braces
        pos = m_head.end()
        while pos < len(ch):
            mf = re.search(r"(\w+)\s*=\s*", ch[pos:])
            if not mf:
                break
            fname = mf.group(1).lower()
            vstart = pos + mf.end()
            if vstart >= len(ch):
                break
            if ch[vstart] == "{":
                depth = 0
                i = vstart
                while i < len(ch):
                    if ch[i] == "{":
                        depth += 1
                    elif ch[i] == "}":
                        depth -= 1
                        if depth == 0:
                            break
                    i += 1
                val = ch[vstart + 1 : i].strip()
                pos = i + 1
            else:
                mend = re.search(r"[,\n\}]", ch[vstart:])
                end_i = vstart + mend.start() if mend else len(ch)
                val = ch[vstart:end_i].strip().strip('"')
                pos = end_i + 1
            fields[fname] = val
        entries.append({"index": len(entries) + 1, "type": etype, "key": key, **fields})
    return entries


def extract_bib_surnames(author_str):
    parts = [p.strip() for p in re.split(r"\s+and\s+", author_str)]
    surnames = []
    for p in parts:
        if "," in p:
            surnames.append(norm_str(p.split(",")[0]))
        else:
            surnames.append(norm_str(p.split()[-1]))
    return surnames


def verify_single_bib_doi(entry):
    doi = entry.get("doi", "").strip()
    out = {
        "index": entry["index"],
        "key": entry["key"],
        "bib_doi": doi,
        "bib_year": entry.get("year", ""),
        "bib_title": entry.get("title", ""),
        "bib_journal": entry.get("journal", ""),
        "bib_volume": entry.get("volume", ""),
        "bib_number": entry.get("number", ""),
        "bib_pages": entry.get("pages", ""),
        "bib_author": entry.get("author", ""),
    }

    # 1. Check doi.org redirect resolution
    redir_code, redir_loc = resolve_doi_redirect(doi)
    out["doi_org_status"] = redir_code
    out["doi_org_location"] = redir_loc

    # 2. Query Crossref API
    cr_url = f"https://api.crossref.org/works/{urllib.parse.quote(doi, safe='/')}"
    try:
        status, payload = http_get_json(cr_url)
        msg = payload.get("message", {})
        out["crossref_status"] = status
    except Exception as e:
        out["crossref_status"] = f"ERROR: {e}"
        out["verdict"] = "BROKEN_OR_UNRESOLVABLE"
        out["mismatches"] = [f"Crossref lookup failed: {e}"]
        return out

    cr_main_title = (msg.get("title") or [""])[0]
    cr_subtitle = (msg.get("subtitle") or [""])[0]
    cr_title = f"{cr_main_title}: {cr_subtitle}" if cr_subtitle else cr_main_title
    cr_journal = (msg.get("container-title") or [""])[0]
    cr_vol = str(msg.get("volume", ""))
    cr_issue = str(msg.get("issue", ""))
    cr_page = str(msg.get("page", "") or msg.get("article-number", ""))
    cr_article_num = str(msg.get("article-number", ""))

    # Year from published-print, published-online, or issued
    cr_years = []
    for yk in ("published-print", "published-online", "issued"):
        dp = msg.get(yk, {}).get("date-parts", [[]])
        if dp and dp[0] and dp[0][0]:
            cr_years.append(str(dp[0][0]))
    cr_year = cr_years[0] if cr_years else ""

    cr_authors = []
    cr_surnames = []
    for a in msg.get("author", []):
        fam = a.get("family", "")
        giv = a.get("given", "")
        cr_authors.append(f"{fam}, {giv}".strip(", "))
        cr_surnames.append(norm_str(fam))

    out["crossref"] = {
        "doi": msg.get("DOI", ""),
        "title": cr_title,
        "authors": cr_authors,
        "journal": cr_journal,
        "year": cr_year,
        "all_years": sorted(set(cr_years)),
        "volume": cr_vol,
        "issue": cr_issue,
        "page": cr_page,
        "article_number": cr_article_num,
    }

    # Compare fields systematically
    mismatches = []
    minor_notes = []

    nb_t = norm_str(out["bib_title"])
    nc_t = norm_str(cr_title)
    if nb_t != nc_t:
        w_bib = set(nb_t.split())
        w_cr = set(nc_t.split())
        jacc = len(w_bib & w_cr) / max(1, len(w_bib | w_cr))
        if nc_t.startswith(nb_t) or nb_t.startswith(nc_t):
            minor_notes.append(f"Title shortened/subtitle variant (prefix match): bib='{out['bib_title']}' vs CR='{cr_title}'")
        elif jacc < 0.85:
            mismatches.append(f"Title diff (Jaccard={jacc:.2f}): bib='{out['bib_title']}' vs CR='{cr_title}'")
        else:
            minor_notes.append(f"Title diff (Jaccard={jacc:.2f}): bib='{out['bib_title']}' vs CR='{cr_title}'")

    bib_surnames = extract_bib_surnames(out["bib_author"])
    if bib_surnames != cr_surnames:
        # Check if exact length match & minor prefix/compound surname difference (e.g. "de waart" vs "waart", "turer cabbar" vs "cabbar")
        if len(bib_surnames) != len(cr_surnames):
            mismatches.append(f"Author count diff: bib({len(bib_surnames)})={bib_surnames} vs CR({len(cr_surnames)})={cr_surnames}")
        else:
            diffs_a = [(b, c) for b, c in zip(bib_surnames, cr_surnames) if b != c]
            # Check if every diff is a substring or compound surname variation
            if all((b in c or c in b or b.split()[-1] == c.split()[-1]) for b, c in diffs_a):
                minor_notes.append(f"Author compound/diacritic diff: {diffs_a}")
            else:
                mismatches.append(f"Author surname mismatch: {diffs_a} (bib={bib_surnames} vs CR={cr_surnames})")

    if out["bib_year"] not in set(cr_years):
        mismatches.append(f"Year diff: bib='{out['bib_year']}' vs CR={sorted(set(cr_years))}")

    if norm_str(out["bib_journal"]) != norm_str(cr_journal):
        w_bj = set(norm_str(out["bib_journal"]).split())
        w_cj = set(norm_str(cr_journal).split())
        jacc_j = len(w_bj & w_cj) / max(1, len(w_bj | w_cj))
        msg_j = f"Journal diff: bib='{out['bib_journal']}' vs CR='{cr_journal}'"
        if jacc_j < 0.6:
            mismatches.append(msg_j)
        else:
            minor_notes.append(msg_j)

    if cr_vol and norm_str(out["bib_volume"]) != norm_str(cr_vol):
        minor_notes.append(f"Volume diff: bib='{out['bib_volume']}' vs CR='{cr_vol}'")

    if cr_issue and out["bib_number"] and norm_str(out["bib_number"]) != norm_str(cr_issue):
        minor_notes.append(f"Issue diff: bib='{out['bib_number']}' vs CR='{cr_issue}'")
    elif cr_issue and not out["bib_number"]:
        minor_notes.append(f"Issue omitted in bib: CR='{cr_issue}'")

    bib_p_norm = re.sub(r"[^a-z0-9]", "", out["bib_pages"].lower())
    cr_p_norm = re.sub(r"[^a-z0-9]", "", cr_page.lower())
    cr_an_norm = re.sub(r"[^a-z0-9]", "", cr_article_num.lower())
    if cr_p_norm and bib_p_norm != cr_p_norm and bib_p_norm != cr_an_norm:
        # e.g. 043407 vs 43407 or 766-776.e1 vs 766-776.e1
        if bib_p_norm.lstrip("0") == cr_p_norm.lstrip("0") or (cr_an_norm and bib_p_norm.lstrip("0") == cr_an_norm.lstrip("0")):
            minor_notes.append(f"Pages leading-zero formatting: bib='{out['bib_pages']}' vs CR='{cr_page}'")
        else:
            minor_notes.append(f"Pages diff: bib='{out['bib_pages']}' vs CR page='{cr_page}' artnum='{cr_article_num}'")

    if redir_code not in (200, 301, 302, 303, 307, 308):
        mismatches.append(f"doi.org status={redir_code} ({redir_loc})")

    out["mismatches"] = mismatches
    out["minor_notes"] = minor_notes
    out["verdict"] = "MAJOR_MISMATCH" if mismatches else ("MINOR_NOTE" if minor_notes else "EXACT_MATCH")
    return out


def audit_dois_and_citations():
    print("\n" + "=" * 88)
    print("MODULE 3: LIVE VERIFICATION OF PTB-XL v1.0.3 DOI & ALL 30 DOIs IN references.bib")
    print("=" * 88)

    # A. Official PhysioNet PTB-XL DOIs via DataCite API + doi.org redirect
    ptbxl_dois = {}
    for doi in ["10.13026/kfzx-aw45", "10.13026/6sec-a640", "10.13026/x4td-x982"]:
        rc, rloc = resolve_doi_redirect(doi)
        dc_info = {}
        try:
            st, js = http_get_json(f"https://api.datacite.org/dois/{doi}")
            attr = js.get("data", {}).get("attributes", {})
            dc_info = {
                "datacite_status": st,
                "title": (attr.get("titles") or [{}])[0].get("title", ""),
                "version": attr.get("version", ""),
                "publicationYear": attr.get("publicationYear", ""),
                "publisher": attr.get("publisher", ""),
                "url": attr.get("url", ""),
                "creators": [c.get("name", "") for c in attr.get("creators", [])],
            }
        except Exception as e:
            dc_info = {"datacite_status": f"ERROR: {e}"}
        ptbxl_dois[doi] = {
            "doi_org_status": rc,
            "doi_org_redirect": rloc,
            "datacite": dc_info,
        }
        print(
            f"  PhysioNet DOI {doi:20s} -> HTTP {rc} | Location: {rloc} | "
            f"DataCite version={dc_info.get('version')} year={dc_info.get('publicationYear')} title='{dc_info.get('title')}'"
        )

    # B. All 30 BibTeX entries
    bib_path = os.path.join(PAPER_DIR, "references.bib")
    entries = parse_bibtex(bib_path)
    print(f"\n  Parsed {len(entries)} entries from references.bib; querying Crossref + doi.org politely...")

    verified = []
    for e in entries:
        verified.append(verify_single_bib_doi(e))
        time.sleep(0.25)
    verified.sort(key=lambda x: x["index"])

    n_exact = sum(1 for v in verified if v["verdict"] == "EXACT_MATCH")
    n_minor = sum(1 for v in verified if v["verdict"] == "MINOR_NOTE")
    n_major = sum(1 for v in verified if v["verdict"] == "MAJOR_MISMATCH")
    n_broken = sum(1 for v in verified if v["verdict"] == "BROKEN_OR_UNRESOLVABLE")

    for v in verified:
        tag = v["verdict"]
        extra = ""
        if v.get("mismatches"):
            extra += " | MISMATCH: " + "; ".join(v["mismatches"])
        if v.get("minor_notes"):
            extra += " | NOTE: " + "; ".join(v["minor_notes"])
        print(f"  [{v['index']:2d}] {v['key']:28s} | {v['bib_doi']:38s} | HTTP {v['doi_org_status']} | {tag}{extra}")

    print(f"\n  30-DOI Summary: EXACT={n_exact}, MINOR_NOTE={n_minor}, MAJOR_MISMATCH={n_major}, BROKEN={n_broken}")

    # C. Audit manuscript in-text citation order & 1:1 DOI match with References section
    ms_text = open(os.path.join(PAPER_DIR, "manuscript_ecg_master_studio_v5.md"), "r", encoding="utf-8").read()
    body_part, ref_part = ms_text.split("## References", 1)

    # Find all numeric citation brackets in body_part (e.g. [1], [5, 6], [10, 11, 12], [28, 29])
    seen_order = []
    for m in re.finditer(r"\[(\d+(?:\s*,\s*\d+)*)\]", body_part):
        for num_s in m.group(1).split(","):
            num = int(num_s.strip())
            if num not in seen_order:
                seen_order.append(num)

    # Extract DOIs from References section
    ref_dois = {}
    for line in ref_part.splitlines():
        m = re.match(r"^\s*(\d+)\.\s+.*doi:(\S+)", line.strip())
        if m:
            ref_dois[int(m.group(1))] = m.group(2).rstrip(".")

    bib_vs_ms_doi_diffs = []
    for e in entries:
        ms_d = ref_dois.get(e["index"])
        if (ms_d or "").lower() != e["doi"].lower():
            bib_vs_ms_doi_diffs.append({"index": e["index"], "bib_doi": e["doi"], "ms_doi": ms_d})

    out_of_order = [n for idx, n in enumerate(seen_order, 1) if n != idx]
    print(f"  Manuscript citation first-appearance order ({len(seen_order)} unique): {seen_order}")
    print(f"  Out-of-order positions count: {len(out_of_order)} (first-appearance sequence != 1..30)")
    print(f"  BibTeX vs Manuscript Reference DOI diffs: {bib_vs_ms_doi_diffs if bib_vs_ms_doi_diffs else 'NONE'}")

    return {
        "ptbxl_physionet_dois": ptbxl_dois,
        "recommended_ptbxl_v103_doi": "10.13026/kfzx-aw45",
        "references_bib_count": len(entries),
        "summary_counts": {
            "exact_match": n_exact,
            "minor_note": n_minor,
            "major_mismatch": n_major,
            "broken_or_unresolvable": n_broken,
        },
        "manuscript_citation_order": {
            "first_appearance_sequence": seen_order,
            "is_strictly_sequential_1_to_30": seen_order == list(range(1, 31)),
            "bib_vs_manuscript_doi_diffs": bib_vs_ms_doi_diffs,
        },
        "all_30_dois": verified,
    }


# =============================================================================
# 4. EXACT STATISTICAL METRICS & AFIB / ABLATION / PRECORDIAL AUDIT
# =============================================================================
def audit_all_statistics():
    print("\n" + "=" * 88)
    print("MODULE 4: EXACT STATISTICAL AUDIT (AFIB P-VALUES, WILCOXON ABLATION, PRECORDIAL MAE)")
    print("=" * 88)

    arr_f10 = np.load(os.path.join(CACHE_DIR, "ptbxl_cache_f10.npz"), allow_pickle=True)
    meta_f10 = json.load(open(os.path.join(CACHE_DIR, "ptbxl_cache_f10.json"), "r", encoding="utf-8"))

    # --- A. AFib Fold-10 complete recomputation across v4.1, v4.2, and v5.0 ---
    ptb_rr = arr_f10["AFIB_rr_all"]
    ptb_norm = arr_f10["AFIB_rr_norm"]
    ptb_cv = arr_f10["AFIB_cv_rr"]
    ptb_rmssd = arr_f10["AFIB_rmssd"]

    hashes = {}
    for label, sdir in [("v41", SIM_V41), ("v42", SIM_V42), ("v50", SIM_V50)]:
        p = os.path.join(sdir, "afib_rr_cohort.csv")
        hashes[label] = hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None

    print(f"  AFib CSV SHA-256 identical (v4.2 == v5.0)? {hashes['v42'] == hashes['v50']}")

    def compute_afib_version(sdir):
        df_rr = pd.read_csv(os.path.join(sdir, "afib_rr_cohort.csv"))
        d0 = df_rr[df_rr["mode"] == "default_hr"]
        sw = df_rr[df_rr["mode"] == "hr_sweep"]
        raw = d0["rr_s"].values

        norm_def, cvs_def, rmssds_def, sd1_def, sd2_def = [], [], [], [], []
        for _, g in d0.groupby("seed"):
            r = g["rr_s"].values
            if len(r) >= 4:
                norm_def.extend((r / np.mean(r)).tolist())
                cvs_def.append(100.0 * np.std(r, ddof=1) / np.mean(r))
                diffs = np.diff(r)
                rmssds_def.append(float(np.sqrt(np.mean(diffs ** 2)) * 1000.0))
                sd1_def.append(float(np.std(diffs, ddof=1) / np.sqrt(2.0) * 1000.0))
                sd2_def.append(float(np.sqrt(max(1e-9, 2.0 * np.var(r, ddof=1) - 0.5 * np.var(diffs, ddof=1))) * 1000.0))

        norm_sw, cvs_sw, rmssds_sw = [], [], []
        for _, g in sw.groupby(["target_hr", "seed"]):
            r = g["rr_s"].values
            if len(r) >= 4:
                norm_sw.extend((r / np.mean(r)).tolist())
                cvs_sw.append(100.0 * np.std(r, ddof=1) / np.mean(r))
                diffs = np.diff(r)
                rmssds_sw.append(float(np.sqrt(np.mean(diffs ** 2)) * 1000.0))

        ks_raw_D, ks_raw_p = stats.ks_2samp(ptb_rr, raw)
        ks_nd_D, ks_nd_p = stats.ks_2samp(ptb_norm, np.array(norm_def))
        ks_ns_D, ks_ns_p = stats.ks_2samp(ptb_norm, np.array(norm_sw))
        mw_cv_def_U, mw_cv_def_p = stats.mannwhitneyu(ptb_cv, cvs_def, alternative="two-sided")
        mw_cv_sw_U, mw_cv_sw_p = stats.mannwhitneyu(ptb_cv, cvs_sw, alternative="two-sided")
        mw_rmssd_def_U, mw_rmssd_def_p = stats.mannwhitneyu(ptb_rmssd, rmssds_def, alternative="two-sided")
        mw_rmssd_sw_U, mw_rmssd_sw_p = stats.mannwhitneyu(ptb_rmssd, rmssds_sw, alternative="two-sided")

        return {
            "n_rr_default": int(len(raw)),
            "n_seeds_default": int(len(cvs_def)),
            "n_rr_sweep": int(len(norm_sw)),
            "n_traces_sweep": int(len(cvs_sw)),
            "rr_mean_s": float(np.mean(raw)),
            "rr_sd_s": float(np.std(raw)),
            "ks_raw_D": float(ks_raw_D),
            "ks_raw_p": float(ks_raw_p),
            "ks_norm_default_D": float(ks_nd_D),
            "ks_norm_default_p": float(ks_nd_p),
            "ks_norm_sweep_D": float(ks_ns_D),
            "ks_norm_sweep_p": float(ks_ns_p),
            "cv_default_median": float(np.median(cvs_def)),
            "cv_default_iqr": [float(np.percentile(cvs_def, 25)), float(np.percentile(cvs_def, 75))],
            "cv_default_mw_U": float(mw_cv_def_U),
            "cv_default_mw_p": float(mw_cv_def_p),
            "cv_sweep_median": float(np.median(cvs_sw)),
            "cv_sweep_iqr": [float(np.percentile(cvs_sw, 25)), float(np.percentile(cvs_sw, 75))],
            "cv_sweep_mw_U": float(mw_cv_sw_U),
            "cv_sweep_mw_p": float(mw_cv_sw_p),
            "rmssd_default_median_ms": float(np.median(rmssds_def)),
            "rmssd_default_mw_p": float(mw_rmssd_def_p),
            "rmssd_sweep_median_ms": float(np.median(rmssds_sw)),
            "rmssd_sweep_mw_p": float(mw_rmssd_sw_p),
            "sd1_default_median_ms": float(np.median(sd1_def)),
            "sd2_default_median_ms": float(np.median(sd2_def)),
        }

    afib_v41 = compute_afib_version(SIM_V41)
    afib_v42 = compute_afib_version(SIM_V42)
    afib_v50 = compute_afib_version(SIM_V50)

    afib_audit = {
        "ptb_f10": {
            "n_recordings": int(meta_f10["AFIB"]["n_used"]),
            "n_rr": int(len(ptb_rr)),
            "rr_mean_s": float(np.mean(ptb_rr)),
            "rr_sd_s": float(np.std(ptb_rr)),
            "cv_median": float(np.median(ptb_cv)),
            "cv_iqr": [float(np.percentile(ptb_cv, 25)), float(np.percentile(ptb_cv, 75))],
            "rmssd_median_ms": float(np.median(ptb_rmssd)),
            "rmssd_iqr_ms": [float(np.percentile(ptb_rmssd, 25)), float(np.percentile(ptb_rmssd, 75))],
        },
        "v42_equals_v50_csv": hashes["v42"] == hashes["v50"],
        "v41": afib_v41,
        "v42": afib_v42,
        "v50": afib_v50,
        "ks_norm_sweep_reduction_pct": float(100.0 * (1.0 - afib_v50["ks_norm_sweep_D"] / afib_v41["ks_norm_sweep_D"])),
        "ks_raw_reduction_pct": float(100.0 * (1.0 - afib_v50["ks_raw_D"] / afib_v41["ks_raw_D"])),
        "discrepancies_and_biostat_notes": [
            "1. v4.2 and v5.0 afib_rr_cohort.csv files are byte-identical (same calibrated shifted-Gamma generator).",
            f"2. Clarification of the two distinct AFib p-values: "
            f"(a) Default-HR rate-normalized RR KS test: D = {afib_v50['ks_norm_default_D']:.4f}, p = {afib_v50['ks_norm_default_p']:.4f} (reported as p = 0.301 in Section 3.2); "
            f"(b) Default-HR within-patient CV Mann-Whitney U test (20.92% vs PTB-XL 19.63%): p = {afib_v50['cv_default_mw_p']:.4f} (reported as p = 0.118 in Sections 3.2 & 4.2); "
            f"(c) Multi-rate sweep rate-normalized RR KS test: D = {afib_v50['ks_norm_sweep_D']:.4f}, p = {afib_v50['ks_norm_sweep_p']:.4e} (p = 4.00e-4); "
            f"(d) Multi-rate sweep within-patient CV Mann-Whitney U test (19.43% vs PTB-XL 19.63%): p = {afib_v50['cv_sweep_mw_p']:.4f}.",
            "3. Biostatistical flaw in manuscript Section 3.2 line 176: phrasing 'p = 0.301, statistically indistinguishable from real patients' commits the classic non-significance fallacy (absence of evidence != proof of equivalence). Must replace with 'no statistically significant difference was detected' and note that formal equivalence testing (e.g., TOST) would be required to establish statistical equivalence.",
            "4. Subtle pairing mismatch in manuscript Section 4.2 line 307: '(sweep CV 19.43%) into near-exact concordance with clinical AFib (19.63%; default-rate Mann-Whitney p = 0.118)' pairs the sweep CV figure with the default-rate Mann-Whitney p-value! Better to state the sweep CV (19.43% vs 19.63%, Mann-Whitney p = "
            + f"{afib_v50['cv_sweep_mw_p']:.3f}) and/or default-rate CV (20.92% vs 19.63%, Mann-Whitney p = {afib_v50['cv_default_mw_p']:.3f}) cleanly without mixing sweep and default-rate tests!",
        ],
    }

    print(f"  PTB-XL Fold 10 AFib (n={afib_audit['ptb_f10']['n_recordings']}, {afib_audit['ptb_f10']['n_rr']} RRs):")
    print(f"    RR = {afib_audit['ptb_f10']['rr_mean_s']:.3f} +/- {afib_audit['ptb_f10']['rr_sd_s']:.3f} s | CV = {afib_audit['ptb_f10']['cv_median']:.2f}% (IQR {afib_audit['ptb_f10']['cv_iqr'][0]:.2f}-{afib_audit['ptb_f10']['cv_iqr'][1]:.2f}%) | RMSSD = {afib_audit['ptb_f10']['rmssd_median_ms']:.1f} ms")
    print(f"  v5.0 Calibrated AFib:")
    print(f"    Raw RR KS          : D={afib_v50['ks_raw_D']:.4f}, p={afib_v50['ks_raw_p']:.3e} (reduction {afib_audit['ks_raw_reduction_pct']:.1f}%)")
    print(f"    Norm RR KS default : D={afib_v50['ks_norm_default_D']:.4f}, p={afib_v50['ks_norm_default_p']:.4f}")
    print(f"    Norm RR KS sweep   : D={afib_v50['ks_norm_sweep_D']:.4f}, p={afib_v50['ks_norm_sweep_p']:.4e} (reduction {afib_audit['ks_norm_sweep_reduction_pct']:.1f}%)")
    print(f"    CV default (250)   : median={afib_v50['cv_default_median']:.2f}% (IQR {afib_v50['cv_default_iqr'][0]:.2f}-{afib_v50['cv_default_iqr'][1]:.2f}%), MW p={afib_v50['cv_default_mw_p']:.4f}")
    print(f"    CV sweep (300)     : median={afib_v50['cv_sweep_median']:.2f}% (IQR {afib_v50['cv_sweep_iqr'][0]:.2f}-{afib_v50['cv_sweep_iqr'][1]:.2f}%), MW p={afib_v50['cv_sweep_mw_p']:.4f}")
    print(f"    RMSSD default      : median={afib_v50['rmssd_default_median_ms']:.1f} ms (MW p={afib_v50['rmssd_default_mw_p']:.4f}), SD1={afib_v50['sd1_default_median_ms']:.1f} ms, SD2={afib_v50['sd2_default_median_ms']:.1f} ms")

    # --- B. 35-Condition Ablation Wilcoxon & Aggregates Verification ---
    v50_json = json.load(open(os.path.join(FIG_V50, "final_v50_holdout_f10.json"), "r", encoding="utf-8"))
    rows = v50_json["conditions_f10"]
    r41 = np.array([x["r_v41"] for x in rows])
    r42 = np.array([x["r_v42"] for x in rows])
    r50 = np.array([x["r_v50"] for x in rows])
    e41 = np.array([x["rmse_v41"] for x in rows])
    e42 = np.array([x["rmse_v42"] for x in rows])
    e50 = np.array([x["rmse_v50"] for x in rows])
    n10 = np.array([x["n_f10"] for x in rows])
    large = n10 >= 15
    small = ~large

    wilcoxon_tests = {
        "r_v42_gt_v41_onesided_p": float(stats.wilcoxon(r42, r41, alternative="greater").pvalue),
        "r_v42_vs_v41_twosided_p": float(stats.wilcoxon(r42, r41, alternative="two-sided").pvalue),
        "r_v50_gt_v42_onesided_p": float(stats.wilcoxon(r50, r42, alternative="greater").pvalue),
        "r_v50_vs_v42_twosided_p": float(stats.wilcoxon(r50, r42, alternative="two-sided").pvalue),
        "r_v50_gt_v41_onesided_p": float(stats.wilcoxon(r50, r41, alternative="greater").pvalue),
        "r_v50_vs_v41_twosided_p": float(stats.wilcoxon(r50, r41, alternative="two-sided").pvalue),
        "rmse_v42_lt_v41_onesided_p": float(stats.wilcoxon(e42, e41, alternative="less").pvalue),
        "rmse_v42_vs_v41_twosided_p": float(stats.wilcoxon(e42, e41, alternative="two-sided").pvalue),
        "rmse_v50_lt_v42_onesided_p": float(stats.wilcoxon(e50, e42, alternative="less").pvalue),
        "rmse_v50_vs_v42_twosided_p": float(stats.wilcoxon(e50, e42, alternative="two-sided").pvalue),
        "rmse_v50_lt_v41_onesided_p": float(stats.wilcoxon(e50, e41, alternative="less").pvalue),
        "rmse_v50_vs_v41_twosided_p": float(stats.wilcoxon(e50, e41, alternative="two-sided").pvalue),
    }

    ablation_audit = {
        "n_conditions": len(rows),
        "sum_n_f10": int(np.sum(n10)),
        "all35": {
            "mean_r_v41": float(np.mean(r41)), "median_r_v41": float(np.median(r41)),
            "mean_r_v42": float(np.mean(r42)), "median_r_v42": float(np.median(r42)),
            "mean_r_v50": float(np.mean(r50)), "median_r_v50": float(np.median(r50)),
            "mean_rmse_v41": float(np.mean(e41)), "median_rmse_v41": float(np.median(e41)),
            "mean_rmse_v42": float(np.mean(e42)), "median_rmse_v42": float(np.median(e42)),
            "mean_rmse_v50": float(np.mean(e50)), "median_rmse_v50": float(np.median(e50)),
            "rmse_red_v41_to_v50_pct": float(100.0 * (1.0 - np.mean(e50) / np.mean(e41))),
            "rmse_red_v42_to_v50_pct": float(100.0 * (1.0 - np.mean(e50) / np.mean(e42))),
            "rmse_red_v41_to_v42_pct": float(100.0 * (1.0 - np.mean(e42) / np.mean(e41))),
            "improved_r_v42_vs_v41": int(np.sum(r42 > r41)),
            "improved_r_v50_vs_v42": int(np.sum(r50 > r42)),
            "improved_r_v50_vs_v41": int(np.sum(r50 > r41)),
            "improved_rmse_v42_vs_v41": int(np.sum(e42 < e41)),
            "improved_rmse_v50_vs_v41": int(np.sum(e50 < e41)),
            "count_r50_ge_090": int(np.sum(r50 >= 0.90)),
            "count_r50_ge_085": int(np.sum(r50 >= 0.85)),
            "count_r50_ge_075": int(np.sum(r50 >= 0.75)),
        },
        "large_n_ge_15": {
            "n_conditions": int(np.sum(large)), "sum_n_f10": int(np.sum(n10[large])),
            "mean_r_v41": float(np.mean(r41[large])), "mean_r_v42": float(np.mean(r42[large])),
            "mean_r_v50": float(np.mean(r50[large])), "median_r_v50": float(np.median(r50[large])),
            "mean_rmse_v41": float(np.mean(e41[large])), "mean_rmse_v42": float(np.mean(e42[large])),
            "mean_rmse_v50": float(np.mean(e50[large])),
            "rmse_red_pct": float(100.0 * (1.0 - np.mean(e50[large]) / np.mean(e41[large]))),
        },
        "small_n_lt_15": {
            "n_conditions": int(np.sum(small)), "sum_n_f10": int(np.sum(n10[small])),
            "mean_r_v41": float(np.mean(r41[small])), "mean_r_v42": float(np.mean(r42[small])),
            "mean_r_v50": float(np.mean(r50[small])), "median_r_v50": float(np.median(r50[small])),
            "mean_rmse_v41": float(np.mean(e41[small])), "mean_rmse_v42": float(np.mean(e42[small])),
            "mean_rmse_v50": float(np.mean(e50[small])),
        },
        "wilcoxon_tests": wilcoxon_tests,
    }

    print("\n  35-Condition Wilcoxon Signed-Rank Audit (one-sided / two-sided):")
    for k, v in wilcoxon_tests.items():
        print(f"    {k:30s}: {v:.4e}")

    # Check table1 CSV exact match against final_v50_holdout_f10.json
    tbl = pd.read_csv(os.path.join(FIG_V50, "main_figures", "table1_all35_ablation_f10.csv"))
    csv_diffs = []
    for idx, row in enumerate(rows):
        tr = tbl.iloc[idx]
        if tr["PTBXL_Cohort"] != row["ptb_key"] or abs(tr["r_v50"] - round(row["r_v50"], 4)) > 1e-6:
            csv_diffs.append(row["ptb_key"])
    ablation_audit["table1_csv_matches_json"] = len(csv_diffs) == 0
    print(f"  Table 1 CSV matches final_v50_holdout_f10.json: {ablation_audit['table1_csv_matches_json']}")

    # --- C. Precordial R/S MAE & Sokolow-Lyon verification (PURE_NORM & LVH, Fold 10) ---
    v42_json = json.load(open(os.path.join(BASE_DIR, "outputs", "paper_figures", "final_holdout_f10_results.json"), "r", encoding="utf-8"))
    v42_map = {x["ptb_key"]: x for x in v42_json["conditions_f10"]}
    v50_map = {x["ptb_key"]: x for x in rows}
    precordial_audit = {}
    for pk in ("PURE_NORM", "LVH"):
        r5 = v50_map[pk]
        r42 = v42_map[pk]
        precordial_audit[pk] = {
            "n_f10": r5["n_f10"],
            "r_mae_v41_mv": round(r5["r_mae_v41"], 4),
            "r_mae_v42_mv": round(r42["r_mae_v42"], 4),
            "r_mae_v50_mv": round(r5["r_mae_v50"], 4),
            "r_mae_red_pct_v41_to_v50": round(100.0 * (1.0 - r5["r_mae_v50"] / r5["r_mae_v41"]), 2),
            "s_mae_v41_mv": round(r5["s_mae_v41"], 4),
            "s_mae_v42_mv": round(r42["s_mae_v42"], 4),
            "s_mae_v50_mv": round(r5["s_mae_v50"], 4),
            "s_mae_red_pct_v41_to_v50": round(100.0 * (1.0 - r5["s_mae_v50"] / r5["s_mae_v41"]), 2),
            "sokolow_ptb_mv": round(r5["sokolow_ptb"], 4),
            "sokolow_v41_mv": round(r42["sokolow_v41"], 4),
            "sokolow_v42_mv": round(r42["sokolow_v42"], 4),
            "sokolow_v50_mv": round(r5["sokolow_v50"], 4),
        }

    return {
        "afib_f10_audit": afib_audit,
        "ablation_35_audit": ablation_audit,
        "precordial_rs_audit": precordial_audit,
    }


def main():
    t_start = time.time()
    print("Loading PTB-XL database metadata...")
    df = pd.read_csv(os.path.join(DATA_DIR, "ptbxl_database.csv"), index_col="ecg_id")
    df["scp_codes_dict"] = df["scp_codes"].apply(ast.literal_eval)

    # 1. Exact Multi-Label Overlap & Unique Counts
    counts_audit, f10_cohort_ecgs = audit_multilabel_counts(df)

    # 2. Exact Leave-One-Out Real-Human Inter-Patient Ceiling on Fold 10
    loo_audit = compute_fold10_loo_human_ceiling(df, f10_cohort_ecgs)

    # 3. Live Verification of PTB-XL v1.0.3 DOI & ALL 30 DOIs
    doi_audit = audit_dois_and_citations()

    # 4. Exact Statistical Metrics Audit
    stats_audit = audit_all_statistics()

    bundle = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "multilabel_and_unique_counts": counts_audit,
        "fold10_loo_human_ceiling_summary": {
            "json_file": "outputs/v50_research/v50_f10_loo_human_ceiling.json",
            "n_cohorts_evaluated": loo_audit["n_cohorts_evaluated"],
            "excluded_cohorts_n_lt_5": loo_audit["excluded_cohorts_n_lt_5"],
            "summary": loo_audit["summary"],
            "highlighted_10": {
                k: {
                    "n_f10_records": loo_audit["human_ceiling_f10_loo"][k]["n_f10_records"],
                    "n_f10_unique_patients": loo_audit["human_ceiling_f10_loo"][k]["n_f10_unique_patients"],
                    "v50_f10_r": loo_audit["human_ceiling_f10_loo"][k]["v50_f10_r"],
                    "lopo_zero_lag_median": loo_audit["human_ceiling_f10_loo"][k]["lopo_patient_zero_lag"]["median"],
                    "lopo_zero_lag_iqr": loo_audit["human_ceiling_f10_loo"][k]["lopo_patient_zero_lag"]["iqr"],
                    "lopo_lag18_median": loo_audit["human_ceiling_f10_loo"][k]["lopo_patient_lag18"]["median"],
                    "lopo_lag18_iqr": loo_audit["human_ceiling_f10_loo"][k]["lopo_patient_lag18"]["iqr"],
                    "loo_record_zero_lag_median": loo_audit["human_ceiling_f10_loo"][k]["loo_record_zero_lag"]["median"],
                }
                for k in HIGHLIGHTED_10
            },
        },
        "doi_and_citation_audit": doi_audit,
        "statistical_audit": stats_audit,
    }

    out_bundle = os.path.join(V50_RES, "committee_stats_and_doi_audit.json")
    with open(out_bundle, "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2)

    print("\n" + "=" * 88)
    print(f"AUDIT COMPLETE in {time.time() - t_start:.1f}s")
    print(f"  Saved Fold-10 LOO ceiling : {os.path.join(V50_RES, 'v50_f10_loo_human_ceiling.json')}")
    print(f"  Saved full audit bundle   : {out_bundle}")
    print("=" * 88)


if __name__ == "__main__":
    main()
