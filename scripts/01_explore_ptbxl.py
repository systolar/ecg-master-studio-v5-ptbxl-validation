import ast
import os
import json
import numpy as np
import pandas as pd
import wfdb
import neurokit2 as nk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(os.path.join(DATA_DIR, "ptbxl_database.csv"), index_col="ecg_id")
df["scp_codes_dict"] = df["scp_codes"].apply(ast.literal_eval)

scp_path = os.path.join(DATA_DIR, "scp_statements.csv")
scp = pd.read_csv(scp_path, index_col=0)
diag_scp = scp[scp["diagnostic"] == 1]

def get_superclasses(scp_dict, min_conf=0.0):
    classes = set()
    for code, conf in scp_dict.items():
        if conf >= min_conf and code in diag_scp.index:
            dc = diag_scp.loc[code, "diagnostic_class"]
            if pd.notna(dc):
                classes.add(dc)
    return sorted(classes)

df["diag_superclass"] = df["scp_codes_dict"].apply(lambda d: get_superclasses(d, 0.0))

print("=== PTB-XL DATASET SUMMARY ===")
print("Total ECG records:", len(df))
print("Unique patients  :", df["patient_id"].nunique())
print("Missing age      :", int(df["age"].isna().sum()), "| >89 capped:", int((df["age"] >= 90).sum()))
valid_age = df.loc[df["age"] < 150, "age"].dropna()
print("Age mean +/- SD  : {:.1f} +/- {:.1f} (median {:.1f}, range {:.0f}-{:.0f})".format(
    valid_age.mean(), valid_age.std(), valid_age.median(), valid_age.min(), valid_age.max()))
print("Sex counts raw   :", df["sex"].value_counts(dropna=False).to_dict())

print("\n--- Diagnostic Superclasses (any confidence > 0) ---")
for sc in ["NORM", "MI", "STTC", "CD", "HYP"]:
    n = int(df["diag_superclass"].apply(lambda xs: sc in xs).sum())
    pct = 100.0 * n / len(df)
    print(f"  {sc:5s}: {n:6d} ({pct:5.1f}%)")

print("\n--- Pure Single-Class NORM vs Specific Sub-diagnoses ---")
pure_norm = df[df["diag_superclass"].apply(lambda xs: xs == ["NORM"])]
print("  Pure NORM        :", len(pure_norm))
for code in ["CRBBB", "CLBBB", "LAFB", "IMI", "AMI", "AFIB", "PVC", "1AVB", "LVH"]:
    n = int(df["scp_codes_dict"].apply(lambda d: code in d and d[code] >= 50.0).sum())
    print(f"  {code:6s} (>=50%)   : {n:6d}")

print("\n--- Standard PTB-XL strat_fold split ---")
train_mask = df["strat_fold"].between(1, 8)
val_mask = df["strat_fold"] == 9
test_mask = df["strat_fold"] == 10
print(f"  Folds 1-8 (Build): {int(train_mask.sum())} ({100.0*train_mask.mean():.1f}%)")
print(f"  Fold  9   (Val)  : {int(val_mask.sum())} ({100.0*val_mask.mean():.1f}%)")
print(f"  Fold 10   (Test) : {int(test_mask.sum())} ({100.0*test_mask.mean():.1f}%)")

# Pick first clean Pure NORM record at 500 Hz (Lead II) and delineate with NeuroKit2
sample_row = pure_norm.iloc[0]
rec_rel = sample_row["filename_hr"]
rec_path = os.path.join(DATA_DIR, rec_rel)
sig, meta = wfdb.rdsamp(rec_path)
fs = int(meta["fs"])
lead_names = meta["sig_name"]
ii_idx = lead_names.index("II") if "II" in lead_names else 1
lead_ii = sig[:, ii_idx]

signals, info = nk.ecg_process(lead_ii, sampling_rate=fs)
r_peaks = info["ECG_R_Peaks"]
hr_mean = float(np.nanmean(signals["ECG_Rate"]))

# Compute intervals from delineation indices
def safe_diffs_ms(onsets, offsets):
    vals = []
    for a, b in zip(onsets, offsets):
        if not np.isnan(a) and not np.isnan(b) and b > a:
            vals.append((b - a) * 1000.0 / fs)
    return vals

pr_list = safe_diffs_ms(info.get("ECG_P_Onsets", []), info.get("ECG_R_Onsets", []))
qrs_list = safe_diffs_ms(info.get("ECG_R_Onsets", []), info.get("ECG_R_Offsets", []))
qt_list = safe_diffs_ms(info.get("ECG_R_Onsets", []), info.get("ECG_T_Offsets", []))

mean_rr_s = 60.0 / hr_mean if hr_mean > 0 else np.nan
qtc_bazett = (np.median(qt_list) / np.sqrt(mean_rr_s)) if (qt_list and mean_rr_s > 0) else np.nan

print("\n=== SAMPLE 500Hz NORMAL RECORD TEST (ecg_id={}) ===".format(sample_row.name))
print("Age:", sample_row["age"], "| Sex:", sample_row["sex"], "| Report:", str(sample_row.get("report", ""))[:90])
print("Leads:", lead_names, "| fs:", fs, "Hz | R-peaks detected:", len(r_peaks))
print(f"HR (mean): {hr_mean:.1f} bpm")
print(f"PR  median: {np.median(pr_list):.1f} ms (n={len(pr_list)})" if pr_list else "PR: N/A")
print(f"QRS median: {np.median(qrs_list):.1f} ms (n={len(qrs_list)})" if qrs_list else "QRS: N/A")
print(f"QT  median: {np.median(qt_list):.1f} ms | QTc (Bazett): {qtc_bazett:.1f} ms" if qt_list else "QT: N/A")

# Plot first 4 seconds of Lead II with P, R, T markers for visual verification
t = np.arange(len(lead_ii)) / float(fs)
win = t <= 4.0
fig, ax = plt.subplots(figsize=(12, 4.2), dpi=140)
ax.plot(t[win], signals["ECG_Clean"].values[win], color="#0ea5e9", lw=1.4, label="Cleaned Lead II")

def mark(key, color, label):
    pts = [int(x) for x in info.get(key, []) if not np.isnan(x) and x / fs <= 4.0]
    if pts:
        ax.scatter(np.array(pts) / float(fs), signals["ECG_Clean"].values[pts], color=color, s=36, zorder=5, label=label)

mark("ECG_P_Peaks", "#22c55e", "P peak")
mark("ECG_R_Peaks", "#f43f5e", "R peak")
mark("ECG_T_Peaks", "#f59e0b", "T peak")
ax.set_title(f"PTB-XL Sample ecg_id={sample_row.name} (NORM, Lead II, {fs}Hz) | HR={hr_mean:.1f} bpm, QRS={np.median(qrs_list):.0f} ms, QTc={qtc_bazett:.0f} ms")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Amplitude (mV)")
ax.grid(True, alpha=0.25)
ax.legend(loc="upper right", ncol=4, fontsize=9)
fig.tight_layout()
plot_path = os.path.join(OUT_DIR, "sample_record_delineation.png")
fig.savefig(plot_path)
print("Saved plot:", plot_path)
