import ast
import json
import os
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
SIM_DIR = os.path.join(BASE_DIR, "outputs", "sim_csv")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

LEADS_12 = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
SIM_LEADS_12 = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
PRECORDIAL = ["V1", "V2", "V3", "V4", "V5", "V6"]
FS = 500
N_SAMPLE_PER_CLASS = 150
RANDOM_STATE = 42


def load_ptbxl():
    df = pd.read_csv(os.path.join(DATA_DIR, "ptbxl_database.csv"), index_col="ecg_id")
    df["scp_codes_dict"] = df["scp_codes"].apply(ast.literal_eval)
    # Use Folds 1-8 for calibration/discovery; keep Fold 10 untouched for final test
    df_build = df[df["strat_fold"].between(1, 8)].copy()
    return df_build


def load_sim_csv(case_id):
    path = os.path.join(SIM_DIR, f"sim_{case_id}.csv")
    sim_df = pd.read_csv(path)
    sig = sim_df[SIM_LEADS_12].values  # shape (N, 12)
    return sig


def detect_r_peaks_12lead_rms(sig_12, fs=500):
    # Spatial 12-lead RMS avoids Lead-II axis-deviation pitfalls (e.g., LVH, LBBB, IMI)
    rms = np.sqrt(np.mean(sig_12 ** 2, axis=1))
    cleaned = nk.ecg_clean(rms, sampling_rate=fs, method="neurokit")
    _, info = nk.ecg_peaks(cleaned, sampling_rate=fs, method="neurokit")
    r_peaks = np.array(info["ECG_R_Peaks"], dtype=int)
    return cleaned, r_peaks


def extract_avg_beat_12leads(sig_12, r_peaks, fs=500, pre_ms=250, post_ms=450):
    pre = int(pre_ms * fs / 1000)
    post = int(post_ms * fs / 1000)
    win_len = pre + post
    beats = []
    for rp in r_peaks:
        if rp - pre >= 0 and rp + post <= sig_12.shape[0]:
            seg = sig_12[rp - pre : rp + post, :].copy()
            # Baseline correct using first 50ms (isoelectric PR/TP segment)
            baseline = np.median(seg[: int(0.05 * fs), :], axis=0, keepdims=True)
            seg -= baseline
            beats.append(seg)
    if not beats:
        return None
    return np.median(np.stack(beats, axis=0), axis=0)  # (win_len, 12)


def measure_precordial_rs(sig_12, r_peaks, fs=500):
    """Measure R-wave peak amplitude (+) and S-wave depth (abs(-)) in V1-V6 per record."""
    avg_beat = extract_avg_beat_12leads(sig_12, r_peaks, fs=fs, pre_ms=150, post_ms=250)
    if avg_beat is None:
        return None
    # R-peak is at index pre = int(150 * fs / 1000) = 75
    center = int(150 * fs / 1000)
    qrs_slice = avg_beat[max(0, center - 35) : min(avg_beat.shape[0], center + 45), 6:12]  # V1-V6
    # S-wave typically follows R-peak within +10ms to +80ms
    s_slice = avg_beat[center : min(avg_beat.shape[0], center + 50), 6:12]
    r_amps = np.max(qrs_slice, axis=0)
    s_depths = np.abs(np.minimum(0.0, np.min(s_slice, axis=0)))
    return r_amps, s_depths


def sample_records(df, code, min_conf=50.0, n=N_SAMPLE_PER_CLASS):
    if code == "PURE_NORM":
        mask = df["scp_codes_dict"].apply(lambda d: "NORM" in d and d["NORM"] >= 80.0 and len(d) <= 2)
    elif code == "AFIB":
        mask = df["scp_codes_dict"].apply(lambda d: "AFIB" in d)
    else:
        mask = df["scp_codes_dict"].apply(lambda d: code in d and d[code] >= min_conf)
    sub = df[mask]
    if len(sub) > n:
        sub = sub.sample(n=n, random_state=RANDOM_STATE)
    return sub


def run_experiment_1_afib(df_build):
    print("\n=== EXPERIMENT 1: AFib RR Distribution (KS-test) ===")
    afib_df = sample_records(df_build, "AFIB", min_conf=0.0, n=250)
    real_rrs = []
    used_records = 0
    for _, row in afib_df.iterrows():
        rec_path = os.path.join(DATA_DIR, row["filename_hr"])
        sig, meta = wfdb.rdsamp(rec_path)
        sig_ordered = np.column_stack([sig[:, meta["sig_name"].index(ld)] for ld in LEADS_12])
        _, r_peaks = detect_r_peaks_12lead_rms(sig_ordered, FS)
        if 4 <= len(r_peaks) <= 35:
            rr = np.diff(r_peaks) / float(FS)
            rr = rr[(rr >= 0.25) & (rr <= 2.2)]
            if len(rr) >= 3:
                real_rrs.extend(rr.tolist())
                used_records += 1

    real_rrs = np.array(real_rrs)
    sim_sig = load_sim_csv("afib")
    _, sim_r_peaks = detect_r_peaks_12lead_rms(sim_sig, FS)
    sim_rrs = np.diff(sim_r_peaks) / float(FS)

    ks_stat, ks_p = stats.ks_2samp(real_rrs, sim_rrs)
    mw_stat, mw_p = stats.mannwhitneyu(real_rrs, sim_rrs, alternative="two-sided")

    res = {
        "ptbxl_records_used": used_records,
        "ptbxl_rr_count": int(len(real_rrs)),
        "ptbxl_rr_mean_s": float(np.mean(real_rrs)),
        "ptbxl_rr_sd_s": float(np.std(real_rrs)),
        "ptbxl_rr_median_s": float(np.median(real_rrs)),
        "ptbxl_rr_min_s": float(np.min(real_rrs)),
        "ptbxl_rr_max_s": float(np.max(real_rrs)),
        "sim_rr_count": int(len(sim_rrs)),
        "sim_rr_mean_s": float(np.mean(sim_rrs)),
        "sim_rr_sd_s": float(np.std(sim_rrs)),
        "sim_rr_median_s": float(np.median(sim_rrs)),
        "sim_rr_min_s": float(np.min(sim_rrs)),
        "sim_rr_max_s": float(np.max(sim_rrs)),
        "ks_statistic": float(ks_stat),
        "ks_p_value": float(ks_p),
        "mannwhitney_p_value": float(mw_p),
    }
    print(f"  PTB-XL AFib (n={used_records} recs, {len(real_rrs)} RRs): mean={res['ptbxl_rr_mean_s']:.3f}s +/- {res['ptbxl_rr_sd_s']:.3f}s, median={res['ptbxl_rr_median_s']:.3f}s")
    print(f"  Sim AFib    (60s, {len(sim_rrs)} RRs): mean={res['sim_rr_mean_s']:.3f}s +/- {res['sim_rr_sd_s']:.3f}s, median={res['sim_rr_median_s']:.3f}s")
    print(f"  KS-test: D={ks_stat:.4f}, p={ks_p:.4e}")

    # Plot Exp 1
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=300)
    bins = np.linspace(0.25, 1.8, 35)
    ax.hist(real_rrs, bins=bins, density=True, alpha=0.55, color="#0284c7", edgecolor="white", label=f"PTB-XL AFib (n={len(real_rrs)} RRs)")
    ax.hist(sim_rrs, bins=bins, density=True, alpha=0.55, color="#f97316", edgecolor="white", label=f"EcgMathEngine AFib (n={len(sim_rrs)} RRs)")
    ax.set_title(f"Exp 1 (Baseline): AFib RR-Interval Distribution | KS D={ks_stat:.3f} (p={ks_p:.2e})")
    ax.set_xlabel("RR Interval (s)")
    ax.set_ylabel("Probability Density")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "exp1_afib_rr_baseline.png"))
    plt.close(fig)
    return res


def run_experiment_2_precordial(df_build):
    print("\n=== EXPERIMENT 2: V1-V6 R-Wave Progression (NORM & LVH) ===")
    results = {}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)

    for ax, (ptb_code, sim_id, label) in zip(axes, [("PURE_NORM", "nsr", "Normal (NORM vs NSR)"), ("LVH", "lvh_strain", "LVH (PTB-XL LVH vs lvh_strain)")]):
        sub_df = sample_records(df_build, ptb_code, min_conf=50.0, n=N_SAMPLE_PER_CLASS)
        r_mat, s_mat = [], []
        for _, row in sub_df.iterrows():
            rec_path = os.path.join(DATA_DIR, row["filename_hr"])
            sig, meta = wfdb.rdsamp(rec_path)
            # Ensure lead order matches LEADS_12
            sig_ordered = np.column_stack([sig[:, meta["sig_name"].index(ld)] for ld in LEADS_12])
            _, r_peaks = detect_r_peaks_12lead_rms(sig_ordered, FS)
            if 4 <= len(r_peaks) <= 30:
                rs = measure_precordial_rs(sig_ordered, r_peaks, FS)
                if rs is not None:
                    r_mat.append(rs[0])
                    s_mat.append(rs[1])
        r_mat = np.array(r_mat)  # (N_recs, 6)
        s_mat = np.array(s_mat)

        sim_sig = load_sim_csv(sim_id)
        _, sim_rp = detect_r_peaks_12lead_rms(sim_sig, FS)
        sim_r, sim_s = measure_precordial_rs(sim_sig, sim_rp, FS)

        lead_stats = {}
        for j, ld in enumerate(PRECORDIAL):
            # One-sample t-test / Wilcoxon comparing PTB-XL distribution vs simulator value
            _, p_t = stats.ttest_1samp(r_mat[:, j], sim_r[j])
            lead_stats[ld] = {
                "ptbxl_r_mean_mv": float(np.mean(r_mat[:, j])),
                "ptbxl_r_sd_mv": float(np.std(r_mat[:, j])),
                "sim_r_mv": float(sim_r[j]),
                "ptbxl_s_mean_mv": float(np.mean(s_mat[:, j])),
                "ptbxl_s_sd_mv": float(np.std(s_mat[:, j])),
                "sim_s_mv": float(sim_s[j]),
                "r_ttest_p": float(p_t),
            }
        results[ptb_code] = {"n_records": int(len(r_mat)), "leads": lead_stats}
        print(f"  {label} (n={len(r_mat)}):")
        for ld in PRECORDIAL:
            st = lead_stats[ld]
            print(f"    {ld}: R_ptb={st['ptbxl_r_mean_mv']:.2f}+/-{st['ptbxl_r_sd_mv']:.2f} vs R_sim={st['sim_r_mv']:.2f} mV | S_ptb={st['ptbxl_s_mean_mv']:.2f} vs S_sim={st['sim_s_mv']:.2f} mV")

        x = np.arange(6)
        ax.errorbar(x - 0.1, np.mean(r_mat, axis=0), yerr=np.std(r_mat, axis=0), fmt="-o", capsize=4, color="#0284c7", label="PTB-XL R (mean±SD)")
        ax.plot(x + 0.1, sim_r, "-s", color="#f97316", lw=2, label="EcgMathEngine R")
        ax.errorbar(x - 0.1, -np.mean(s_mat, axis=0), yerr=np.std(s_mat, axis=0), fmt="--^", capsize=4, color="#38bdf8", alpha=0.8, label="PTB-XL -S (mean±SD)")
        ax.plot(x + 0.1, -sim_s, "--d", color="#fb923c", lw=2, label="EcgMathEngine -S")
        ax.axhline(0, color="gray", lw=0.8, alpha=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(PRECORDIAL)
        ax.set_title(label)
        ax.set_ylabel("Amplitude (mV)")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)

    fig.suptitle("Exp 2 (Baseline): Precordial R-Wave & S-Wave Progression (V1-V6)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "exp2_r_progression_baseline.png"))
    plt.close(fig)
    return results


def run_experiment_3_morphology(df_build):
    print("\n=== EXPERIMENT 3: 12-Lead Morphological Similarity (Pearson r) ===")
    pairs = [
        ("PURE_NORM", "nsr", "NORM"),
        ("IMI", "stemi_inferior", "IMI"),
        ("AMI", "stemi_anterior", "AMI"),
        ("CRBBB", "rbbb", "RBBB"),
        ("CLBBB", "lbbb", "LBBB"),
    ]
    results = {}
    corr_matrix = np.zeros((len(pairs), 12))

    for idx, (ptb_code, sim_id, short_name) in enumerate(pairs):
        sub_df = sample_records(df_build, ptb_code, min_conf=50.0, n=N_SAMPLE_PER_CLASS)
        avg_beats = []
        for _, row in sub_df.iterrows():
            rec_path = os.path.join(DATA_DIR, row["filename_hr"])
            sig, meta = wfdb.rdsamp(rec_path)
            sig_ordered = np.column_stack([sig[:, meta["sig_name"].index(ld)] for ld in LEADS_12])
            _, r_peaks = detect_r_peaks_12lead_rms(sig_ordered, FS)
            if 4 <= len(r_peaks) <= 30:
                ab = extract_avg_beat_12leads(sig_ordered, r_peaks, FS)
                if ab is not None:
                    avg_beats.append(ab)
        ptb_grand_avg = np.median(np.stack(avg_beats, axis=0), axis=0)  # (win_len, 12)

        sim_sig = load_sim_csv(sim_id)
        _, sim_rp = detect_r_peaks_12lead_rms(sim_sig, FS)
        sim_avg = extract_avg_beat_12leads(sim_sig, sim_rp, FS)

        lead_corrs = {}
        for l_idx, ld in enumerate(SIM_LEADS_12):
            r_val, p_val = stats.pearsonr(ptb_grand_avg[:, l_idx], sim_avg[:, l_idx])
            lead_corrs[ld] = float(r_val)
            corr_matrix[idx, l_idx] = r_val

        mean_r = float(np.mean(list(lead_corrs.values())))
        results[short_name] = {"n_records": len(avg_beats), "mean_pearson_r": mean_r, "per_lead_r": lead_corrs}
        print(f"  {short_name:5s} (n={len(avg_beats):3d}): mean r = {mean_r:.3f} | II={lead_corrs['II']:.3f}, V1={lead_corrs['V1']:.3f}, V5={lead_corrs['V5']:.3f}")

    # Plot heatmap of Pearson r
    fig, ax = plt.subplots(figsize=(11, 4.5), dpi=300)
    im = ax.imshow(corr_matrix, cmap="RdYlGn", vmin=-0.5, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(12))
    ax.set_xticklabels(SIM_LEADS_12)
    ax.set_yticks(np.arange(len(pairs)))
    ax.set_yticklabels([p[2] for p in pairs])
    for i in range(len(pairs)):
        for j in range(12):
            val = corr_matrix[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color="black" if val > 0.2 else "white", fontsize=8.5)
    plt.colorbar(im, ax=ax, label="Pearson Correlation (r)")
    ax.set_title("Exp 3 (Baseline): 12-Lead Average-Beat Pearson Correlation vs PTB-XL")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "exp3_morphology_corr_baseline.png"))
    plt.close(fig)
    return results


if __name__ == "__main__":
    df_build = load_ptbxl()
    exp1 = run_experiment_1_afib(df_build)
    exp2 = run_experiment_2_precordial(df_build)
    exp3 = run_experiment_3_morphology(df_build)

    all_metrics = {"exp1_afib_rr": exp1, "exp2_precordial_rs": exp2, "exp3_morphology_corr": exp3}
    out_json = os.path.join(OUT_DIR, "baseline_metrics.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)
    print("\nSaved all baseline metrics to:", out_json)
