# ECG Master Studio v5.0 — PTB-XL Validation & Reproducibility Suite

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25733177.svg)](https://doi.org/10.5281/zenodo.25733177)

Official reproducibility repository ([GitHub](https://github.com/systolar/ecg-master-studio-v5-ptbxl-validation) | Permanent Zenodo Archive: [`10.5281/zenodo.25733177`](https://doi.org/10.5281/zenodo.25733177)) for the study:

> **Physics-Constrained 3D Vectorcardiographic Synthesis of 12-Lead Electrocardiograms: Empirical Kors Thoracic Calibration, Dual-Pacemaker Arrhythmia Modeling, and Leakage-Free Validation Against PTB-XL**  
> Mostafa Ahmed (Faculty of Medicine, Beni-Suef National University, Beni Suef, Egypt) — ORCID: [`0009-0006-1278-4692`](https://orcid.org/0009-0006-1278-4692)

## Overview
This repository reproduces all experiments, stepwise ablation tables (`v4.1` -> `v4.2` -> `v5.0`), statistical tests, exact Fold-10 leave-one-patient-out (LOPO) real-human inter-patient ceilings, live 30-DOI audit, 6 main publication figures, Supplementary Figure S1, and the complete 72-case / 864-lead visual verification atlas.

### Key Verified Results (Strictly Unseen PTB-XL v1.0.3 Fold 10, Zero Patient Overlap)
- **Dataset & Leakage-Free Split (PTB-XL v1.0.3, [`10.13026/kfzx-aw45`](https://doi.org/10.13026/kfzx-aw45)):**
  - Development / Calibration (Folds 1–8): `17,418` ECGs (`15,023` unique patients); `12,319` unique matched records (`10,887` unique patients; `14,657` eligible multi-label instances).
  - Unseen Hold-Out Test (Fold 10): `2,198` total ECGs (`1,904` unique patients; zero patient overlap with Folds 1–8); **`1,500` unique matched ECG records from `1,330` unique patients**, representing **`1,780` multi-label condition-record instances** across 35 clinical pathologies (`212` records, or `14.13%`, appear in >=2 cohorts).
- **Physics Invariance (All 72 Presets):** Max Einthoven $|V_{\mathrm{II}} - (V_{\mathrm{I}} + V_{\mathrm{III}})| = 1.00 \times 10^{-6}\text{ mV}$; Max Goldberger $|V_{\mathrm{aVR}} + V_{\mathrm{aVL}} + V_{\mathrm{aVF}}| = 1.00 \times 10^{-6}\text{ mV}$.
- **35-Condition Hold-Out Ablation:** Mean 12-lead Pearson $r$ rose from `0.576` (`v4.1`) and `0.635` (`v4.2`) to **`0.879`** (`median 0.912`; 34/35 improved, Wilcoxon $p = 7.28 \times 10^{-10}$); RMSE fell **63.6%** (`0.170` -> `0.062 mV`, $p = 5.82 \times 10^{-11}$).
- **20 Well-Powered Cohorts ($n \ge 15$):** Mean $r = 0.948$ (`median 0.955`; RMSE `0.042 mV`).
- **Exact Fold-10 LOPO Real-Human Ceiling:** Evaluated strictly on unseen Fold 10 across all `32/35` cohorts with $n \ge 5$ (`1,499` unique matched ECGs across the 32 cohorts); `v5.0` exceeds the real-human LOPO inter-patient median on **`32/32`** cohorts (human LOPO range `0.383–0.810` under ±36 ms alignment; `0.311–0.787` under zero-lag).
- **AFib Irregularity (Fold 10, $n = 152$ recordings / `130` patients):** Multi-rate sweep normalized RR KS $D$ fell **61.6%** (`0.140` -> `0.054`); sweep CV `19.43%` vs. clinical `19.63%` (Mann–Whitney $p = 0.511$); default-rate normalized KS $D = 0.026$ ($p = 0.301$).

## Requirements
- Windows / .NET Framework 4.x (`csc.exe`) or .NET SDK (to compile `exporter/EcgResearchExporter.cs` with `EcgMathEngine.cs`, `EcgVcgProfiles.cs`, `EcgModels.cs`)
- Python 3.12+ with packages listed in `requirements.txt` (`wfdb`, `neurokit2`, `numpy`, `pandas`, `scipy`, `matplotlib`, `python-docx`, `pypandoc-binary`)
- **PTB-XL v1.0.3** downloaded from PhysioNet (`https://doi.org/10.13026/kfzx-aw45`) into `data/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/`

## Step-by-Step Reproduction
1. **Export 72 simulated 12-lead ECGs (500 Hz)** for `v4.1`, `v4.2`, and `v5.0` from `snapshots/` using `exporter/EcgResearchExporter.cs`.
2. **Build leakage-free PTB-XL caches (Folds 1–8 vs. Fold 10):**
   ```bash
   python scripts/04_comprehensive_mapping_and_baseline.py
   ```
3. **Fit empirical Kors precordial transfer matrix & 10-Gaussian 3D VCG profiles (strictly on Folds 1–8):**
   ```bash
   python scripts/07_diagnose_ceiling_and_bottlenecks.py
   python scripts/08b_optimize_v50_max_f18.py
   python scripts/09_generate_v50_cs.py
   ```
4. **Run blind unseen Fold 10 evaluation & exact Fold-10 LOPO human ceiling / DOI audit:**
   ```bash
   python scripts/10_final_v50_holdout_evaluation.py
   python scripts/15_audit_stats_loo_and_dois.py
   ```
5. **Generate all publication figures (Figs. 1–6, Fig. S1, 72 full plates, 864 per-lead PNGs) and submission deliverables:**
   ```bash
   python scripts/11_generate_all_paper_figures.py
   python scripts/12_generate_all72_panels_and_leads.py
   python scripts/13_build_submission_pack.py
   python scripts/14_generate_readable_and_equations_pdfs.py
   ```

## Portability & Release Assets
- **Portable Paths:** All Python scripts in `scripts/` resolve the repository root dynamically relative to `__file__` (no hardcoded local machine paths) and read preset metadata from `snapshots/v5.0_kors_vcg/cases_db.json`.
- **72-Case / 864-Lead Verification Atlas (GitHub Release `v5.0.0` & Zenodo):** To keep the git repository lightweight (~7 MB), the complete 72-case / 864-lead visual verification atlas (`ECG_Master_Studio_v5_72Cases_864Leads_Atlas.zip`, 937 files: `manifest_72_cases.csv`, 72 twelve-lead plates, and 864 per-lead comparison PNGs) is distributed via the [GitHub Release `v5.0.0`](https://github.com/systolar/ecg-master-studio-v5-ptbxl-validation/releases/tag/v5.0.0) assets and permanently archived on Zenodo ([`10.5281/zenodo.25733177`](https://doi.org/10.5281/zenodo.25733177)) rather than tracked directly in git.

## License & Citation
Released under the **MIT License** (see `LICENSE`). Please cite this archive (Zenodo DOI: [`10.5281/zenodo.25733177`](https://doi.org/10.5281/zenodo.25733177)), the associated manuscript, and PTB-XL v1.0.3 (Wagner et al., *Scientific Data*, 2020; `https://doi.org/10.13026/kfzx-aw45`) when using these validation scripts or Kors-VCG parameters. Machine-readable citation metadata is provided in `CITATION.cff` and full BibTeX references are provided in `references.bib`.
