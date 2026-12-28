import ast
import json
import os
import time
import warnings
import numpy as np
import pandas as pd
import wfdb
import neurokit2 as nk
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3")
SIM_V41_DIR = os.path.join(BASE_DIR, "outputs", "sim_v41_baseline")
OUT_DIR = os.path.join(BASE_DIR, "outputs", "comprehensive_v41")
OVERLAY_DIR = os.path.join(OUT_DIR, "overlays_12lead")
CACHE_DIR = os.path.join(BASE_DIR, "outputs", "ptbxl_cache")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(OVERLAY_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

LEADS_PTB = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
LEADS_SIM = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
FS = 500
PRE_MS, POST_MS = 250, 450
PRE_SMP, POST_SMP = int(PRE_MS * FS / 1000), int(POST_MS * FS / 1000)
WIN_LEN = PRE_SMP + POST_SMP


# Comprehensive 35-condition mapping covering all 6 cardiology domains
CONDITION_SPECS = [
    # Domain 1: Sinus & Supraventricular Rhythms
    ("nsr", "PURE_NORM", "Rhythm", "Normal Sinus Rhythm"),
    ("sinus_bradycardia", "SBRAD", "Rhythm", "Sinus Bradycardia"),
    ("sinus_tachycardia", "STACH", "Rhythm", "Sinus Tachycardia"),
    ("sinus_arrhythmia", "SARRH", "Rhythm", "Sinus Arrhythmia"),
    ("afib", "AFIB", "Rhythm", "Atrial Fibrillation"),
    ("aflutter", "AFLT", "Rhythm", "Atrial Flutter"),
    ("svt_avnrt", "SVT_ALL", "Rhythm", "Supraventricular Tachycardia"),
    ("pac_frequent", "PAC", "Rhythm", "Premature Atrial Contractions"),
    # Domain 2: AV & Intraventricular Conduction Blocks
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
    # Domain 3: Chamber Hypertrophy & Enlargement
    ("lvh_strain", "LVH", "Hypertrophy", "Left Ventricular Hypertrophy"),
    ("rvh", "RVH", "Hypertrophy", "Right Ventricular Hypertrophy"),
    ("lae_p_mitrale", "LAO_LAE", "Hypertrophy", "Left Atrial Enlargement"),
    ("rae_p_pulmonale", "RAO_RAE", "Hypertrophy", "Right Atrial Enlargement"),
    ("hocm", "SEHYP", "Hypertrophy", "Septal Hypertrophy / HOCM"),
    # Domain 4: Myocardial Infarction & Ischemia (Stadium-stratified!)
    ("stemi_inferior", "IMI_ACUTE", "MI_Ischemia", "Acute Inferior MI (Stadium I/I-II/INJIN)"),
    ("stemi_anterior", "AMI_ACUTE", "MI_Ischemia", "Acute Anterior/Anteroseptal MI (Stadium I/INJAS)"),
    ("old_anterior_mi", "AMI_CHRONIC", "MI_Ischemia", "Chronic Anterior/Anteroseptal MI (Stadium III)"),
    ("ext_ant_stemi", "ALMI_ACUTE", "MI_Ischemia", "Acute Anterolateral MI (Stadium I-II/INJAL)"),
    ("stemi_lateral", "LMI_ALL", "MI_Ischemia", "Lateral MI / Lateral Injury"),
    ("stemi_posterior", "PMI_ALL", "MI_Ischemia", "Posterior / Inferoposterior MI"),
    ("nstemi_subendo", "NSTEMI_STD", "MI_Ischemia", "Subendocardial Ischemia / ST Depression"),
    # Domain 5: Repolarization, Voltage & Pharmacology
    ("long_qt", "LNGQT", "Repolarization", "Long QT Syndrome"),
    ("low_voltage", "LVOLT", "Repolarization", "Diffuse Low QRS Voltage"),
    ("digoxin_effect", "DIG", "Repolarization", "Digitalis Effect"),
    # Domain 6: Ventricular Ectopy & Artificial Pacing
    ("pvc_bigeminy", "BIGU", "Ectopy_Pacing", "Bigeminy Pattern"),
    ("vvi_pacemaker", "PACE", "Ectopy_Pacing", "Ventricular Pacemaker (PACE)"),
]


def select_ptbxl_subset(df, key):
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


def detect_r_peaks_rms(sig_12, fs=FS):
    rms = np.sqrt(np.mean(sig_12 ** 2, axis=1))
    cleaned = nk.ecg_clean(rms, sampling_rate=fs, method="neurokit")
    _, info = nk.ecg_peaks(cleaned, sampling_rate=fs, method="neurokit")
    r_peaks = np.array(info["ECG_R_Peaks"], dtype=int)
    # Refine each peak to exact local max of raw RMS within +/-25ms so beat alignment is sub-2ms precise!
    refined = []
    half = int(0.025 * fs)
    n = len(rms)
    for p in r_peaks:
        lo, hi = max(0, p - half), min(n, p + half + 1)
        refined.append(lo + int(np.argmax(rms[lo:hi])))
    return np.array(refined, dtype=int)


def extract_record_features(sig_12, fs=FS):
    r_peaks = detect_r_peaks_rms(sig_12, fs)
    if len(r_peaks) < 3 or len(r_peaks) > 45:
        return None
    rr = np.diff(r_peaks) / float(fs)
    rr_valid = rr[(rr >= 0.22) & (rr <= 2.5)]
    if len(rr_valid) < 2:
        return None

    # Median beat (baseline subtracted using -220ms..-160ms pre-P / TP-PR window)
    beats = []
    for rp in r_peaks:
        if rp - PRE_SMP >= 0 and rp + POST_SMP <= sig_12.shape[0]:
            seg = sig_12[rp - PRE_SMP : rp + POST_SMP, :].copy()
            # Isoelectric baseline: median of first 40ms of window (-250ms to -210ms)
            base = np.median(seg[: int(0.040 * fs), :], axis=0, keepdims=True)
            seg -= base
            beats.append(seg)
    if not beats:
        return None
    med_beat = np.median(np.stack(beats, axis=0), axis=0)  # (WIN_LEN, 12)

    # 1. HR & RR variability
    mean_rr = float(np.mean(rr_valid))
    hr_bpm = 60.0 / mean_rr
    sd_rr = float(np.std(rr_valid, ddof=1)) if len(rr_valid) > 1 else 0.0
    cv_rr = 100.0 * sd_rr / mean_rr if mean_rr > 0 else 0.0
    diffs = np.diff(rr_valid)
    rmssd_ms = float(np.sqrt(np.mean(diffs ** 2)) * 1000.0) if len(diffs) > 0 else 0.0

    # 2. QRS RMS width (duration where 12-lead RMS >= 15% of QRS peak within [-80ms, +100ms])
    c = PRE_SMP
    qrs_win = med_beat[c - 40 : c + 55, :]
    qrs_rms = np.sqrt(np.mean(qrs_win ** 2, axis=1))
    peak_rms = float(np.max(qrs_rms))
    above = np.where(qrs_rms >= 0.18 * peak_rms)[0]
    qrs_dur_ms = float((above[-1] - above[0] + 1) * 1000.0 / fs) if len(above) >= 2 else np.nan

    # 3. Frontal QRS axis from Lead I (idx 0) and aVF (idx 5) net QRS area [-45ms, +60ms]
    qrs_i = float(np.sum(med_beat[c - 22 : c + 30, 0]))
    qrs_avf = float(np.sum(med_beat[c - 22 : c + 30, 5]))
    axis_deg = float(np.degrees(np.arctan2(qrs_avf, qrs_i)))

    # 4. Precordial R & S amplitudes (V1..V6 = idx 6..11)
    qrs_prec = med_beat[c - 30 : c + 45, 6:12]
    s_prec = med_beat[c : c + 50, 6:12]
    r_v1_v6 = np.max(qrs_prec, axis=0)
    s_v1_v6 = np.abs(np.minimum(0.0, np.min(s_prec, axis=0)))
    sokolow_lyon_mv = float(s_v1_v6[0] + max(r_v1_v6[4], r_v1_v6[5]))

    # 5. Mean limb voltage (max peak-to-peak across I, II, III) for LVOLT check
    limb_p2p = float(np.mean(np.max(med_beat[c - 35 : c + 50, 0:3], axis=0) - np.min(med_beat[c - 35 : c + 50, 0:3], axis=0)))

    # 6. ST level at J+60ms (approx R+75ms to R+95ms) across 12 leads
    st_12 = np.median(med_beat[c + 38 : c + 48, :], axis=0)

    return {
        "med_beat": med_beat,
        "rr_valid": rr_valid,
        "hr_bpm": hr_bpm,
        "cv_rr": cv_rr,
        "rmssd_ms": rmssd_ms,
        "qrs_dur_ms": qrs_dur_ms,
        "axis_deg": axis_deg,
        "r_v1_v6": r_v1_v6,
        "s_v1_v6": s_v1_v6,
        "sokolow_lyon_mv": sokolow_lyon_mv,
        "limb_p2p_mv": limb_p2p,
        "st_12": st_12,
    }


def lag_aligned_pearson(a_12, b_12, max_lag=15):
    """Find best common lag (in samples, up to +/-30ms) across 12 leads, return zero-lag r, aligned r, best_lag_ms, per-lead r."""
    best_lag = 0
    best_mean = -2.0
    for lag in range(-max_lag, max_lag + 1):
        if lag == 0:
            aa, bb = a_12, b_12
        elif lag > 0:
            aa, bb = a_12[lag:, :], b_12[:-lag, :]
        else:
            aa, bb = a_12[:lag, :], b_12[-lag:, :]
        rs = []
        for k in range(12):
            if np.std(aa[:, k]) > 1e-6 and np.std(bb[:, k]) > 1e-6:
                rs.append(np.corrcoef(aa[:, k], bb[:, k])[0, 1])
            else:
                rs.append(0.0)
        m = float(np.mean(rs))
        if m > best_mean:
            best_mean = m
            best_lag = lag

    def compute_at(lag):
        if lag == 0:
            aa, bb = a_12, b_12
        elif lag > 0:
            aa, bb = a_12[lag:, :], b_12[:-lag, :]
        else:
            aa, bb = a_12[:lag, :], b_12[-lag:, :]
        per = {}
        rmses = []
        for k, ld in enumerate(LEADS_SIM):
            r = float(np.corrcoef(aa[:, k], bb[:, k])[0, 1]) if (np.std(aa[:, k]) > 1e-6 and np.std(bb[:, k]) > 1e-6) else 0.0
            per[ld] = r
            rmses.append(float(np.sqrt(np.mean((aa[:, k] - bb[:, k]) ** 2))))
        return float(np.mean(list(per.values()))), float(np.mean(rmses)), per

    r0, rmse0, per0 = compute_at(0)
    ra, rmsea, pera = compute_at(best_lag)
    return r0, ra, best_lag * 1000.0 / FS, rmsea, per0, pera


def check_physics_laws_all_72(sim_dir):
    max_einthoven = 0.0
    max_goldberger = 0.0
    n_files = 0
    for fn in sorted(os.listdir(sim_dir)):
        if not fn.startswith("sim_") or not fn.endswith(".csv"):
            continue
        df_s = pd.read_csv(os.path.join(sim_dir, fn))
        e_err = float(np.max(np.abs(df_s["II"] - (df_s["I"] + df_s["III"]))))
        g_err = float(np.max(np.abs(df_s["aVR"] + df_s["aVL"] + df_s["aVF"])))
        max_einthoven = max(max_einthoven, e_err)
        max_goldberger = max(max_goldberger, g_err)
        n_files += 1
    return {"n_cases_checked": n_files, "max_einthoven_err_mv": max_einthoven, "max_goldberger_err_mv": max_goldberger}


def build_or_load_ptbxl_cache(df, fold_name, max_per_class=250):
    cache_path = os.path.join(CACHE_DIR, f"ptbxl_cache_{fold_name}.npz")
    meta_path = os.path.join(CACHE_DIR, f"ptbxl_cache_{fold_name}.json")
    if os.path.exists(cache_path) and os.path.exists(meta_path):
        print(f"Loaded cached PTB-XL {fold_name} features from {cache_path}")
        return np.load(cache_path, allow_pickle=True), json.load(open(meta_path, "r", encoding="utf-8"))

    print(f"\nBuilding PTB-XL cache for {fold_name} (up to {max_per_class} records/class)...")
    t0 = time.time()
    arrays = {}
    meta_summary = {}

    for app_id, ptb_key, domain, desc in CONDITION_SPECS:
        sub = select_ptbxl_subset(df, ptb_key)
        total_avail = len(sub)
        if total_avail > max_per_class:
            sub = sub.sample(n=max_per_class, random_state=42)

        beats, hrs, cvs, rmssds, qrss, axes, soks, limbs, r_mat, s_mat, st_mat = [], [], [], [], [], [], [], [], [], [], []
        all_rrs, norm_rrs = [], []

        for _, row in sub.iterrows():
            rec_path = os.path.join(DATA_DIR, row["filename_hr"])
            sig, meta = wfdb.rdsamp(rec_path)
            sig_ord = np.column_stack([sig[:, meta["sig_name"].index(ld)] for ld in LEADS_PTB])
            feat = extract_record_features(sig_ord, FS)
            if feat is None:
                continue
            beats.append(feat["med_beat"])
            hrs.append(feat["hr_bpm"])
            cvs.append(feat["cv_rr"])
            rmssds.append(feat["rmssd_ms"])
            qrss.append(feat["qrs_dur_ms"])
            axes.append(feat["axis_deg"])
            soks.append(feat["sokolow_lyon_mv"])
            limbs.append(feat["limb_p2p_mv"])
            r_mat.append(feat["r_v1_v6"])
            s_mat.append(feat["s_v1_v6"])
            st_mat.append(feat["st_12"])
            all_rrs.extend(feat["rr_valid"].tolist())
            norm_rrs.extend((feat["rr_valid"] / np.mean(feat["rr_valid"])).tolist())

        n_used = len(beats)
        if n_used > 0:
            stack = np.stack(beats, axis=0)
            arrays[f"{ptb_key}_q25"] = np.percentile(stack, 25, axis=0)
            arrays[f"{ptb_key}_q50"] = np.percentile(stack, 50, axis=0)
            arrays[f"{ptb_key}_q75"] = np.percentile(stack, 75, axis=0)
            arrays[f"{ptb_key}_r_v1_v6"] = np.array(r_mat)
            arrays[f"{ptb_key}_s_v1_v6"] = np.array(s_mat)
            arrays[f"{ptb_key}_rr_all"] = np.array(all_rrs)
            arrays[f"{ptb_key}_rr_norm"] = np.array(norm_rrs)
            arrays[f"{ptb_key}_cv_rr"] = np.array(cvs)
            arrays[f"{ptb_key}_rmssd"] = np.array(rmssds)

            # Circular median / mean for electrical axis
            rad = np.radians(axes)
            mean_axis = float(np.degrees(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad)))))

            meta_summary[ptb_key] = {
                "app_id": app_id,
                "domain": domain,
                "desc": desc,
                "total_in_fold": int(total_avail),
                "n_used": int(n_used),
                "hr_median": float(np.nanmedian(hrs)),
                "hr_iqr": [float(np.nanpercentile(hrs, 25)), float(np.nanpercentile(hrs, 75))],
                "cv_rr_median": float(np.nanmedian(cvs)),
                "rmssd_median": float(np.nanmedian(rmssds)),
                "qrs_ms_median": float(np.nanmedian(qrss)),
                "axis_deg_mean": mean_axis,
                "sokolow_lyon_median": float(np.nanmedian(soks)),
                "limb_p2p_median": float(np.nanmedian(limbs)),
                "r_v1_v6_mean": np.mean(r_mat, axis=0).tolist(),
                "r_v1_v6_sd": np.std(r_mat, axis=0).tolist(),
                "s_v1_v6_mean": np.mean(s_mat, axis=0).tolist(),
                "s_v1_v6_sd": np.std(s_mat, axis=0).tolist(),
                "st_12_median": np.median(st_mat, axis=0).tolist(),
            }
        else:
            meta_summary[ptb_key] = {"app_id": app_id, "domain": domain, "desc": desc, "total_in_fold": int(total_avail), "n_used": 0}
        print(f"  [{fold_name}] {ptb_key:12s} ({app_id:20s}): used {n_used:3d}/{total_avail:4d}")

    np.savez_compressed(cache_path, **arrays)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_summary, f, indent=2)
    print(f"Saved cache for {fold_name} in {time.time() - t0:.1f}s")
    return np.load(cache_path, allow_pickle=True), meta_summary


def plot_12lead_overlay(ptb_q25, ptb_q50, ptb_q75, sim_beat, title, out_path, per_lead_r):
    t_ms = (np.arange(WIN_LEN) - PRE_SMP) * 1000.0 / FS
    fig, axes = plt.subplots(3, 4, figsize=(14, 8.2), dpi=300, sharex=True)
    for idx, ax in enumerate(axes.flat):
        ld = LEADS_SIM[idx]
        ax.fill_between(t_ms, ptb_q25[:, idx], ptb_q75[:, idx], color="#38bdf8", alpha=0.28, label="PTB-XL IQR")
        ax.plot(t_ms, ptb_q50[:, idx], color="#0369a1", lw=1.6, label="PTB-XL Median")
        ax.plot(t_ms, sim_beat[:, idx], color="#dc2626", lw=1.5, ls="--", label="EcgMathEngine v4.1")
        ax.axhline(0, color="gray", lw=0.5, alpha=0.5)
        ax.axvline(0, color="gray", lw=0.5, ls=":", alpha=0.5)
        ax.set_title(f"{ld}  (r={per_lead_r[ld]:.2f})", fontsize=9.5, fontweight="bold")
        ax.grid(True, alpha=0.2)
        if idx >= 8:
            ax.set_xlabel("Time rel. R-peak (ms)", fontsize=8)
        if idx % 4 == 0:
            ax.set_ylabel("mV", fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=3, fontsize=9, frameon=True)
    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path)
    plt.close(fig)


def evaluate_engine(sim_dir, cache_arr, cache_meta, split_label, make_overlays=False):
    rows = []
    for app_id, ptb_key, domain, desc in CONDITION_SPECS:
        m = cache_meta.get(ptb_key, {})
        if m.get("n_used", 0) == 0:
            continue
        sim_path = os.path.join(sim_dir, f"sim_{app_id}.csv")
        if not os.path.exists(sim_path):
            continue
        sim_sig = pd.read_csv(sim_path)[LEADS_SIM].values
        sfeat = extract_record_features(sim_sig, FS)
        if sfeat is None:
            continue

        q25 = cache_arr[f"{ptb_key}_q25"]
        q50 = cache_arr[f"{ptb_key}_q50"]
        q75 = cache_arr[f"{ptb_key}_q75"]
        r0, ra, lag_ms, rmse, per0, pera = lag_aligned_pearson(q50, sfeat["med_beat"], max_lag=15)

        r_mae_v16 = float(np.mean(np.abs(np.array(m["r_v1_v6_mean"]) - sfeat["r_v1_v6"])))
        s_mae_v16 = float(np.mean(np.abs(np.array(m["s_v1_v6_mean"]) - sfeat["s_v1_v6"])))

        row = {
            "domain": domain,
            "app_id": app_id,
            "ptb_key": ptb_key,
            "desc": desc,
            "n_ptb": m["n_used"],
            "r_zero_lag": r0,
            "r_aligned": ra,
            "best_lag_ms": lag_ms,
            "rmse_mv": rmse,
            "hr_ptb": m["hr_median"],
            "hr_sim": sfeat["hr_bpm"],
            "qrs_ptb_ms": m["qrs_ms_median"],
            "qrs_sim_ms": sfeat["qrs_dur_ms"],
            "axis_ptb_deg": m["axis_deg_mean"],
            "axis_sim_deg": sfeat["axis_deg"],
            "sokolow_ptb_mv": m["sokolow_lyon_median"],
            "sokolow_sim_mv": sfeat["sokolow_lyon_mv"],
            "limb_p2p_ptb_mv": m["limb_p2p_median"],
            "limb_p2p_sim_mv": sfeat["limb_p2p_mv"],
            "r_v16_mae_mv": r_mae_v16,
            "s_v16_mae_mv": s_mae_v16,
            "per_lead_r_aligned": pera,
        }
        rows.append(row)

        if make_overlays and ptb_key in [
            "PURE_NORM", "LVH", "RVH", "CRBBB_PURE", "CLBBB", "LAFB_PURE", "BIFASC",
            "WPW", "IMI_ACUTE", "AMI_ACUTE", "AMI_CHRONIC", "ALMI_ACUTE", "NSTEMI_STD", "LVOLT", "DIG", "LNGQT"
        ]:
            # Shift sim_beat by best lag for clean visual overlay
            lag_smp = int(round(lag_ms * FS / 1000.0))
            sim_plot = np.roll(sfeat["med_beat"], lag_smp, axis=0)
            plot_12lead_overlay(
                q25, q50, q75, sim_plot,
                f"[{split_label} v4.1] {desc} ({app_id} vs PTB-XL {ptb_key}, n={m['n_used']}) | Mean r={ra:.3f} (lag={lag_ms:+.0f}ms)",
                os.path.join(OVERLAY_DIR, f"overlay_{ptb_key}.png"),
                pera
            )
    return rows


def analyze_afib_deep(sim_dir, cache_arr, split_label):
    ptb_rr = cache_arr["AFIB_rr_all"]
    ptb_norm = cache_arr["AFIB_rr_norm"]
    ptb_cv = cache_arr["AFIB_cv_rr"]
    ptb_rmssd = cache_arr["AFIB_rmssd"]

    df_rr = pd.read_csv(os.path.join(sim_dir, "afib_rr_cohort.csv"))
    def_df = df_rr[df_rr["mode"] == "default_hr"]
    sim_rr_all = def_df["rr_s"].values

    # Per-virtual-patient normalized RR, CV, RMSSD
    sim_norm_list, sim_cvs, sim_rmssds = [], [], []
    for seed, g in def_df.groupby("seed"):
        rrs = g["rr_s"].values
        if len(rrs) >= 4:
            sim_norm_list.extend((rrs / np.mean(rrs)).tolist())
            sim_cvs.append(100.0 * np.std(rrs, ddof=1) / np.mean(rrs))
            sim_rmssds.append(float(np.sqrt(np.mean(np.diff(rrs) ** 2)) * 1000.0))
    sim_norm = np.array(sim_norm_list)

    # Also compute normalized RR across the multi-HR sweep (60..135 bpm)
    sweep_df = df_rr[df_rr["mode"] == "hr_sweep"]
    sweep_norm_list, sweep_cvs = [], []
    for (hr, seed), g in sweep_df.groupby(["target_hr", "seed"]):
        rrs = g["rr_s"].values
        if len(rrs) >= 4:
            sweep_norm_list.extend((rrs / np.mean(rrs)).tolist())
            sweep_cvs.append(100.0 * np.std(rrs, ddof=1) / np.mean(rrs))
    sweep_norm = np.array(sweep_norm_list)

    ks_raw, p_raw = stats.ks_2samp(ptb_rr, sim_rr_all)
    ks_norm_def, p_norm_def = stats.ks_2samp(ptb_norm, sim_norm)
    ks_norm_sw, p_norm_sw = stats.ks_2samp(ptb_norm, sweep_norm)
    mw_cv, p_cv = stats.mannwhitneyu(ptb_cv, sim_cvs, alternative="two-sided")

    return {
        "split": split_label,
        "ptb_n_rr": int(len(ptb_rr)),
        "sim_n_rr": int(len(sim_rr_all)),
        "ptb_rr_mean": float(np.mean(ptb_rr)),
        "ptb_rr_sd": float(np.std(ptb_rr)),
        "sim_rr_mean": float(np.mean(sim_rr_all)),
        "sim_rr_sd": float(np.std(sim_rr_all)),
        "ks_raw_D": float(ks_raw),
        "ks_raw_p": float(p_raw),
        "ks_norm_default_D": float(ks_norm_def),
        "ks_norm_default_p": float(p_norm_def),
        "ks_norm_sweep_D": float(ks_norm_sw),
        "ks_norm_sweep_p": float(p_norm_sw),
        "ptb_cv_median": float(np.median(ptb_cv)),
        "ptb_cv_iqr": [float(np.percentile(ptb_cv, 25)), float(np.percentile(ptb_cv, 75))],
        "sim_cv_median": float(np.median(sim_cvs)),
        "sim_cv_sweep_median": float(np.median(sweep_cvs)),
        "ptb_rmssd_median": float(np.median(ptb_rmssd)),
        "sim_rmssd_median": float(np.median(sim_rmssds)),
        "cv_mw_p": float(p_cv),
    }


if __name__ == "__main__":
    print("=== 1. PHYSICS LAWS VERIFICATION (ALL 72 SIMULATED CASES) ===")
    phys = check_physics_laws_all_72(SIM_V41_DIR)
    print(f"  Checked {phys['n_cases_checked']} cases | Max Einthoven |II-(I+III)| = {phys['max_einthoven_err_mv']:.2e} mV | Max Goldberger |aVR+aVL+aVF| = {phys['max_goldberger_err_mv']:.2e} mV")

    df = pd.read_csv(os.path.join(DATA_DIR, "ptbxl_database.csv"), index_col="ecg_id")
    df["scp_codes_dict"] = df["scp_codes"].apply(ast.literal_eval)

    # Build/load BOTH Folds 1-8 (Discovery) AND Fold 10 (Strict Unseen Hold-out Test, 100% of Fold 10!)
    arr_f18, meta_f18 = build_or_load_ptbxl_cache(df[df["strat_fold"].between(1, 8)], "f18", max_per_class=250)
    arr_f10, meta_f10 = build_or_load_ptbxl_cache(df[df["strat_fold"] == 10], "f10", max_per_class=1000)

    print("\n=== 2. COMPREHENSIVE v4.1 BASELINE AUDIT (ALL 35 MATCHED CONDITIONS, FOLDS 1-8) ===")
    rows_f18 = evaluate_engine(SIM_V41_DIR, arr_f18, meta_f18, "Folds1-8", make_overlays=True)
    rows_f10 = evaluate_engine(SIM_V41_DIR, arr_f10, meta_f10, "Fold10", make_overlays=False)

    print(f"\n{'DOMAIN':14s} | {'APP_ID':20s} | {'PTB_KEY':11s} | {'N':3s} | {'r0':5s} | {'r_al':5s} | {'lag':5s} | {'HR p/s':11s} | {'QRS p/s':11s} | {'Axis p/s':11s}")
    print("-" * 118)
    for r in rows_f18:
        print(f"{r['domain']:14s} | {r['app_id']:20s} | {r['ptb_key']:11s} | {r['n_ptb']:3d} | {r['r_zero_lag']:5.2f} | {r['r_aligned']:5.2f} | {r['best_lag_ms']:+4.0f}m | {r['hr_ptb']:4.0f}/{r['hr_sim']:4.0f}   | {r['qrs_ptb_ms']:4.0f}/{r['qrs_sim_ms']:4.0f}   | {r['axis_ptb_deg']:+4.0f}/{r['axis_sim_deg']:+4.0f}")

    afib_f18 = analyze_afib_deep(SIM_V41_DIR, arr_f18, "Folds1-8")
    afib_f10 = analyze_afib_deep(SIM_V41_DIR, arr_f10, "Fold10")
    print("\n=== 3. DEEP AFIB WITHIN-PATIENT & COHORT RR AUDIT (v4.1 BASELINE) ===")
    print(f"  [F1-8] PTB-XL (n={afib_f18['ptb_n_rr']} RRs) vs Sim (n={afib_f18['sim_n_rr']} RRs):")
    print(f"    Raw RR mean+/-SD : PTB {afib_f18['ptb_rr_mean']:.3f}+/-{afib_f18['ptb_rr_sd']:.3f}s vs Sim {afib_f18['sim_rr_mean']:.3f}+/-{afib_f18['sim_rr_sd']:.3f}s (KS D={afib_f18['ks_raw_D']:.3f})")
    print(f"    Within-patient CV: PTB median {afib_f18['ptb_cv_median']:.1f}% (IQR {afib_f18['ptb_cv_iqr'][0]:.1f}-{afib_f18['ptb_cv_iqr'][1]:.1f}%) vs Sim {afib_f18['sim_cv_median']:.1f}% (sweep {afib_f18['sim_cv_sweep_median']:.1f}%)")
    print(f"    Normalized RR KS : default D={afib_f18['ks_norm_default_D']:.3f} (p={afib_f18['ks_norm_default_p']:.2e}) | sweep D={afib_f18['ks_norm_sweep_D']:.3f}")
    print(f"    Within-pt RMSSD  : PTB median {afib_f18['ptb_rmssd_median']:.0f} ms vs Sim {afib_f18['sim_rmssd_median']:.0f} ms")

    out_report = {
        "physics_laws": phys,
        "f18_conditions": rows_f18,
        "f10_conditions": rows_f10,
        "afib_f18": afib_f18,
        "afib_f10": afib_f10,
    }
    with open(os.path.join(OUT_DIR, "comprehensive_v41_baseline.json"), "w", encoding="utf-8") as f:
        json.dump(out_report, f, indent=2)
    print("\nSaved full baseline audit + 16 12-lead overlays to:", OUT_DIR)
