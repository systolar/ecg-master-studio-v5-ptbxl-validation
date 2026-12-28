import json
import os
import subprocess
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(_THIS_DIR) if os.path.basename(_THIS_DIR) == "scripts" else _THIS_DIR
MAIN_FIG = os.path.join(BASE_DIR, "outputs", "paper_figures_v50", "main_figures")
ALL72_PAN = os.path.join(BASE_DIR, "outputs", "paper_figures_v50", "all_72_cases", "panels_12lead")
PACK_DIR = os.path.join(BASE_DIR, "submission_pack")
os.makedirs(PACK_DIR, exist_ok=True)

GITHUB_SHORT = "github.com/systolar/ecg-master-studio-v5-ptbxl-validation"
GITHUB_URL = f"https://{GITHUB_SHORT}"
ZENODO_DOI = "10.5281/zenodo.25733177"
ZENODO_URL = f"https://doi.org/{ZENODO_DOI}"

EDGE_EXE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"


def build_equations_pdf():
    """Generate a standalone 2-page A4 vector LaTeX Mathematical Reference Sheet using STIX mathtext."""
    plt.rcParams.update({
        "mathtext.fontset": "stix",
        "font.family": "DejaVu Sans",
    })
    out_pdf = os.path.join(PACK_DIR, "ECG_Master_Studio_v5_Equations_Sheet.pdf")

    with PdfPages(out_pdf) as pdf:
        # ---------------- PAGE 1: Core 3D Dipole Physics, Kors Matrix, 10-Gaussian VCG ----------------
        fig = plt.figure(figsize=(8.27, 11.69), dpi=300)  # A4 portrait
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

        # Header banner
        ax.add_patch(FancyBboxPatch((0.04, 0.905), 0.92, 0.068, boxstyle="round,pad=0.008,rounding_size=0.012",
                                    facecolor="#0f172a", edgecolor="none"))
        ax.text(0.065, 0.948, "ECG MASTER STUDIO v5.0 — MATHEMATICAL FORMULATION SHEET",
                color="white", fontsize=12.5, fontweight="bold", va="center")
        ax.text(0.065, 0.921, "Mostafa Ahmed  |  Faculty of Medicine, Beni-Suef National University  |  ORCID: 0009-0006-1278-4692",
                color="#94a3b8", fontsize=8.3, va="center")

        def card(y_top, h, title, eq_items):
            ax.add_patch(FancyBboxPatch((0.045, y_top - h), 0.91, h, boxstyle="round,pad=0.006,rounding_size=0.01",
                                        facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.9))
            ax.add_patch(FancyBboxPatch((0.045, y_top - 0.030), 0.91, 0.030, boxstyle="round,pad=0.004,rounding_size=0.008",
                                        facecolor="#e0f2fe", edgecolor="none"))
            ax.text(0.062, y_top - 0.015, title, color="#0369a1", fontsize=9.8, fontweight="bold", va="center")
            cy = y_top - 0.052
            for kind, txt, fs, dy in eq_items:
                if kind == "eq":
                    ax.text(0.50, cy, txt, color="#0f172a", fontsize=fs, ha="center", va="center")
                else:
                    ax.text(0.065, cy, txt, color="#334155", fontsize=fs, ha="left", va="center")
                cy -= dy

        # Block 1: 3D Dipole Forward Projection & Exact Limb Laws
        card(0.885, 0.175, "1. 3D Cardiac Dipole Forward Projection & Exact Limb Identities", [
            ("eq", r"$\mathbf{V}_{12}(t) = \mathbf{D}(t)\,\mathbf{P}_{\mathrm{Kors}}, \qquad \mathbf{D}(t) = [\,D_x(t),\; D_y(t),\; D_z(t)\,] \in \mathbb{R}^{1\times 3}, \qquad \mathbf{P}_{\mathrm{Kors}} = [\,\mathbf{P}_{\mathrm{limb}} \mid \mathbf{P}_{\mathrm{prec}}\,] \in \mathbb{R}^{3\times 12}$", 9.4, 0.034),
            ("eq", r"$\mathbf{P}_{\mathrm{limb}}:\;\; \mathbf{p}_x = [1,\;\frac{1}{2},\;-\frac{1}{2},\;-\frac{3}{4},\;+\frac{3}{4},\;0], \quad \mathbf{p}_y = [0,\;\frac{\sqrt{3}}{2},\;\frac{\sqrt{3}}{2},\;-\frac{\sqrt{3}}{4},\;-\frac{\sqrt{3}}{4},\;\frac{\sqrt{3}}{2}], \quad \mathbf{p}_z = \mathbf{0}_{1\times 6}$", 9.0, 0.044),
            ("eq", r"$V_{\mathrm{II}}(t) \equiv V_{\mathrm{I}}(t) + V_{\mathrm{III}}(t) \quad (\mathrm{Einthoven}), \qquad V_{\mathrm{aVR}}(t) + V_{\mathrm{aVL}}(t) + V_{\mathrm{aVF}}(t) \equiv 0 \quad (\mathrm{Goldberger})$", 9.6, 0.036),
            ("note", "Verified across all 72 simulated presets (395,000 time samples @ 500 Hz): max residual = 1.00e-6 mV (floating-point export precision).", 7.2, 0.020),
        ])

        # Block 2: Empirical Kors Thoracic Transfer Matrix
        card(0.692, 0.185, "2. Empirically Derived Kors-Style Precordial Transfer Matrix (PTB-XL Folds 1–8)", [
            ("eq", r"$\mathbf{D}_{xy} = \mathbf{Y}_{\mathrm{limb}}\,\mathbf{P}_{xy}^{+}, \qquad \mathbf{W}_{xy} = \arg\min_{\mathbf{W}} \|\mathbf{Y}_{\mathrm{prec}} - \mathbf{D}_{xy}\mathbf{W}\|_{F}^{2}, \qquad \mathbf{R}_{\mathrm{prec}} = \mathbf{Y}_{\mathrm{prec}} - \mathbf{D}_{xy}\mathbf{W}_{xy} = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^{\top}$", 9.0, 0.036),
            ("eq", r"$\mathbf{p}_{z} = 1.08 \cdot \frac{\mathbf{v}_{1}}{\|\mathbf{v}_{1}\|_{\infty}} \;\;(\mathrm{oriented}\;\;p_{z,\mathrm{V2}} > 0), \qquad \mathbf{P}_{\mathrm{prec}} = [\,\mathbf{W}_{xy}^{\top} \mid \mathbf{p}_{z}\,]^{\top} \in \mathbb{R}^{3\times 6}$", 9.4, 0.040),
            ("eq", r"$\mathrm{V1\mathrm{-}V6}:\;\; p_x = [-1.308,-1.086,-0.395,+0.707,+1.291,+1.147]$", 8.8, 0.024),
            ("eq", r"$p_y = [-0.226,+0.033,+0.567,+0.962,+0.862,+0.589], \qquad p_z = [+0.477,+1.045,+1.080,+0.636,+0.150,-0.071]$", 8.6, 0.028),
            ("note", "Negative X-weights in V1–V3 (right-anterior chest) & positive Y-weights in V4–V6 (5th ICS apex) lift 3D Rank-3 ceiling to r = 0.9809.", 7.7, 0.018),
        ])

        # Block 3: 10-Gaussian 3D VCG Parametric Wavefront Model
        card(0.490, 0.215, "3. 10-Gaussian Parametric 3D VCG Model with Interactive Mechanistic Controls", [
            ("eq", r"$\mathbf{D}_{\mathrm{beat}}(t) = \mathbf{D}_{P}(t) + \mathbf{R}_{z}(\Delta\theta)\left[\, s_{R}\sum_{q=1}^{5}\mathbf{A}_{q}\,\exp\left(-\frac{(\tau_Q - \mu_q)^2}{2\sigma_q^2}\right) + s_{T}\sum_{r=1}^{3}\mathbf{B}_{r}\,\exp\left(-\frac{(\tau_T - \nu_r)^2}{2\rho_r^2}\right) \,\right]$", 9.2, 0.046),
            ("eq", r"$\mathbf{D}_{P}(t) = s_{P}\sum_{p=1}^{2}\mathbf{C}_{p}\,\exp\left(-\frac{(t - t_{A} - \delta_p)^2}{2\eta_p^2}\right), \qquad \tau_Q = \frac{t - t_R}{\mathrm{QRS}/\mathrm{QRS}_{\mathrm{ref}}}, \qquad \tau_T = \frac{t - t_R}{T_{\mathrm{repol}}/T_{\mathrm{repol,ref}}}$", 9.2, 0.046),
            ("eq", r"$D_x' = D_x\cos\Delta\theta - D_y\sin\Delta\theta, \quad D_y' = D_x\sin\Delta\theta + D_y\cos\Delta\theta, \quad T_{\mathrm{repol}}(\mathrm{RR}) = \mathrm{clip}\left(0.35\,\mathrm{RR}^{0.35},\; 0.22,\; 0.48\right)\;\mathrm{s}$", 9.0, 0.042),
            ("note", "2 bi-atrial P Gaussians (RA+LA) fire on independent AtrialEvent clocks (AV blocks/CHB); 5 QRS + 3 ST–T on BeatEvent.", 7.3, 0.020),
        ])

        # Block 4: Ridge-Regularized Lead-Balanced Variable Projection
        card(0.258, 0.215, "4. Lead-Balanced Ridge-Regularized Variable Projection (Folds 1–8 Calibration)", [
            ("eq", r"$w_j = \frac{\left(\max(0.035,\,\sqrt{\mathrm{SD}(Y_j)})\right)^{-1}}{\frac{1}{12}\sum_{m=1}^{12}\left(\max(0.035,\,\sqrt{\mathrm{SD}(Y_m)})\right)^{-1}}, \qquad \mathbf{\Omega} = \mathrm{diag}(w_1,\dots,w_{12})$", 9.0, 0.045),
            ("eq", r"$\mathbf{D}_{\mathrm{ols}} = \mathbf{Y}\mathbf{\Omega}^{1/2}\left(\mathbf{P}_{\mathrm{Kors}}\mathbf{\Omega}^{1/2}\right)^{+}, \qquad \mathbf{A}^{*}(\boldsymbol{\mu},\boldsymbol{\sigma}) = \left(\mathbf{G}^{\top}\mathbf{G} + \lambda\mathbf{I}_{K}\right)^{-1}\mathbf{G}^{\top}\mathbf{D}_{\mathrm{ols}}, \quad \lambda = 1.5\times 10^{-2}$", 9.0, 0.044),
            ("eq", r"$\min_{\boldsymbol{\mu},\,\boldsymbol{\sigma}} \; \frac{1}{12N}\left\|\left(\mathbf{Y} - \mathbf{G}(\boldsymbol{\mu},\boldsymbol{\sigma})\,\mathbf{A}^{*}(\boldsymbol{\mu},\boldsymbol{\sigma})\,\mathbf{P}_{\mathrm{Kors}}\right)\mathbf{\Omega}^{1/2}\right\|_{F}^{2}, \qquad N = 350\;\;(700\;\mathrm{ms}\;\mathrm{at}\;500\;\mathrm{Hz})$", 8.8, 0.044),
            ("note", "Ridge penalty (λ = 1.5e-2) prevents Gaussian cancellation (max |A|: 8.42 → 1.66); Ω avoids collision with W_xy (Block 2).", 7.2, 0.020),
        ])

        ax.text(0.50, 0.020,
                f"Page 1 of 2  •  Code: {GITHUB_SHORT}  •  DOI: {ZENODO_DOI}  •  PTB-XL: 10.13026/kfzx-aw45",
                color="#64748b", fontsize=6.7, ha="center")
        pdf.savefig(fig)
        plt.close(fig)

        # ---------------- PAGE 2: Stochastic AFib Gamma, Conduction State Machine, & Validation Metrics ----------------
        fig = plt.figure(figsize=(8.27, 11.69), dpi=300)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

        ax.add_patch(FancyBboxPatch((0.04, 0.905), 0.92, 0.068, boxstyle="round,pad=0.008,rounding_size=0.012",
                                    facecolor="#0f172a", edgecolor="none"))
        ax.text(0.065, 0.948, "ECG MASTER STUDIO v5.0 — STOCHASTIC RHYTHM & VALIDATION EQUATIONS",
                color="white", fontsize=12.0, fontweight="bold", va="center")
        ax.text(0.065, 0.921, "Refractory-Constrained AFib Gamma Process, Lead-Reversal Algebra, & Statistical Metrics",
                color="#94a3b8", fontsize=8.3, va="center")

        # Block 5: Refractory-Constrained Shifted-Gamma AFib RR Model
        card(0.885, 0.215, "5. Refractory-Constrained Shifted-Gamma Atrial Fibrillation RR Process", [
            ("eq", r"$\mathrm{RR}_n = \mathrm{RR}_{\min} + X_n, \qquad X_n \sim \mathrm{Gamma}(\alpha,\,\beta), \qquad \beta = \frac{\max(0.06,\;\overline{\mathrm{RR}} - \mathrm{RR}_{\min})}{\alpha}$", 9.8, 0.040),
            ("eq", r"$f_{\mathrm{RR}}(r) = \frac{(r - \mathrm{RR}_{\min})^{\alpha - 1}}{\Gamma(\alpha)\,\beta^{\alpha}}\,\exp\left(-\frac{r - \mathrm{RR}_{\min}}{\beta}\right)\,\mathbf{1}_{r > \mathrm{RR}_{\min}}$", 9.8, 0.046),
            ("eq", r"$\mathbb{E}[\mathrm{RR}] = \overline{\mathrm{RR}}, \qquad \mathrm{SD}(\mathrm{RR}) = \frac{\overline{\mathrm{RR}} - \mathrm{RR}_{\min}}{\sqrt{\alpha}}, \qquad \mathrm{CV}_{\mathrm{AFib}} = \frac{\overline{\mathrm{RR}} - \mathrm{RR}_{\min}}{\overline{\mathrm{RR}}\,\sqrt{\alpha}}$", 9.8, 0.044),
            ("note", "v4.1: RR_min=0.30s, α=2.4 (CV 31.7%, D_norm 0.140) → v4.2/v5.0: RR_min=0.34s (AV ERP), α=5.0 (CV 19.4% vs 19.6%, D_norm 0.054).", 7.2, 0.022),
        ])

        # Block 6: Algebraic Limb Electrode Reversal & Coupling Rules
        card(0.652, 0.175, "6. Exact Algebraic Limb Reversal & Dual-Pacemaker Coupling", [
            ("eq", r"$\mathrm{LA/RA\;Swap:}\quad V_{\mathrm{I}}' = -V_{\mathrm{I}},\quad V_{\mathrm{II}}' = V_{\mathrm{III}},\quad V_{\mathrm{III}}' = V_{\mathrm{II}},\quad V_{\mathrm{aVR}}' = V_{\mathrm{aVL}},\quad V_{\mathrm{aVL}}' = V_{\mathrm{aVR}}$", 9.5, 0.038),
            ("eq", r"$\mathrm{PVC\;Bigeminy:}\quad t_{\mathrm{PVC}} = t_{\mathrm{sinus}} + 0.67\,\mathrm{PP}, \qquad t_{\mathrm{next}} = t_{\mathrm{sinus}} + 2\,\mathrm{PP} \;\;(\mathrm{full\;compensatory\;pause})$", 9.5, 0.038),
            ("eq", r"$\mathrm{Wenckebach\;(Mobitz\;I):}\quad \mathrm{PR}_k = \mathrm{PR}_0 + \sum_{m=1}^{k}\Delta_m, \quad \Delta_m \in \{+95,\,+60,\,+40\}\;\mathrm{ms}\;\;(\Delta_{m+1} < \Delta_m)$", 9.4, 0.038),
            ("note", "Wilson Central Terminal WCT = (RA+LA+LL)/3 is permutation-invariant under limb swaps, preserving V1–V6 and Einthoven's law exactly.", 7.2, 0.020),
        ])

        # Block 7: Signal Processing & Hold-Out Statistical Evaluation Metrics
        card(0.459, 0.255, "7. Pan-Tompkins 12-Lead Alignment & Hold-Out Validation Metrics (Fold 10)", [
            ("eq", r"$E_{\mathrm{RMS}}(t) = \sqrt{\frac{1}{12}\sum_{j=1}^{12}\left(\mathcal{B}_{5\mathrm{-}22\,\mathrm{Hz}}\{V_j(t)\}\right)^2} \quad (\mathrm{3rd\mathrm{-}order\;zero\mathrm{-}phase\;Butterworth\;bandpass})$", 9.4, 0.042),
            ("eq", r"$r_{\mathrm{12}} = \frac{1}{12}\sum_{j=1}^{12}\frac{\sum_{n}(Y_{n,j}-\bar{Y}_j)(\hat{Y}_{n,j}-\bar{\hat{Y}}_j)}{\sqrt{\sum_{n}(Y_{n,j}-\bar{Y}_j)^2\sum_{n}(\hat{Y}_{n,j}-\bar{\hat{Y}}_j)^2}}, \qquad \mathrm{RMSE}_{\mathrm{12}} = \frac{1}{12}\sum_{j=1}^{12}\sqrt{\frac{1}{N}\sum_{n=1}^{N}(Y_{n,j}-\hat{Y}_{n,j})^2}$", 9.2, 0.050),
            ("eq", r"$D_{\mathrm{KS}} = \sup_{x}\left|F_{\mathrm{PTB}}(x) - F_{\mathrm{sim}}(x)\right|, \qquad \mathrm{RMSSD} = \sqrt{\frac{1}{M-1}\sum_{i=1}^{M-1}(\mathrm{RR}_{i+1}-\mathrm{RR}_i)^2}$", 9.5, 0.044),
            ("eq", r"$\mathrm{SD1} = \frac{\mathrm{SD}(\Delta\mathrm{RR})}{\sqrt{2}}, \qquad \mathrm{SD2} = \sqrt{2\,\mathrm{Var}(\mathrm{RR}) - \frac{1}{2}\mathrm{Var}(\Delta\mathrm{RR})}, \qquad \mathrm{Sokolow\mathrm{-}Lyon} = |S_{\mathrm{V1}}| + \max(R_{\mathrm{V5}}, R_{\mathrm{V6}})$", 9.4, 0.044),
            ("note", "Unseen Fold 10 (35 conds): mean r = 0.8794 (median 0.9116), p = 7.28e-10; RMSE = 0.0618 mV (−63.6%), p = 5.82e-11.", 7.3, 0.020),
        ])

        # Block 8: Quick Results Summary Strip
        ax.add_patch(FancyBboxPatch((0.045, 0.056), 0.91, 0.130, boxstyle="round,pad=0.006,rounding_size=0.01",
                                    facecolor="#ecfdf5", edgecolor="#10b981", lw=1.1))
        ax.text(0.065, 0.170, "KEY VERIFIED BENCHMARK NUMBERS — PTB-XL v1.0.3 (DOI: 10.13026/kfzx-aw45) UNSEEN FOLD 10",
                color="#065f46", fontsize=8.4, fontweight="bold", va="center")
        ax.text(0.065, 0.142, "• Cohort Split (Zero Patient Overlap): 1,780 multi-label instances across 1,500 unique Fold-10 ECGs (1,330 unique patients)",
                color="#064e3b", fontsize=7.4, va="center")
        ax.text(0.065, 0.118, "• 35 Conditions: r = 0.576 (v4.1) → 0.635 (v4.2) → 0.879 (v5.0; med 0.912) | RMSE: 0.170 → 0.062 mV (−63.6%, p = 5.82e-11)",
                color="#064e3b", fontsize=7.4, va="center")
        ax.text(0.065, 0.094, "• 20 Major Cohorts (n ≥ 15): Mean r = 0.948 (med 0.955) | Exceeds Fold-10 LOPO Human Median on 32/32 cohorts (n ≥ 5)",
                color="#064e3b", fontsize=7.4, va="center")
        ax.text(0.065, 0.070, "• 72/72 Physics Audit: Einthoven & Goldberger max = 1.00 × 10⁻⁶ mV | AFib Sweep CV = 19.43% vs. 19.63% (MW p = 0.511)",
                color="#064e3b", fontsize=7.4, va="center")

        ax.text(0.50, 0.020,
                f"Page 2 of 2  •  Code: {GITHUB_SHORT}  •  DOI: {ZENODO_DOI}  •  PTB-XL: 10.13026/kfzx-aw45",
                color="#64748b", fontsize=6.7, ha="center")
        pdf.savefig(fig)
        plt.close(fig)

    print("Saved Equations Sheet PDF:", out_pdf)


def build_readable_report_pdf():
    """Generate a clean, illustrated, doctor- and student-friendly PDF report with embedded 300 DPI figures via Edge."""
    with open(os.path.join(BASE_DIR, "outputs", "paper_figures_v50", "final_v50_holdout_f10.json"), "r", encoding="utf-8") as f:
        holdout = json.load(f)
    rows_html = []
    for idx, c in enumerate(holdout["conditions_f10"], start=1):
        rv41 = c["r_v41"]
        rv42 = c["r_v42"]
        rv50 = c["r_v50"]
        dr = c["delta_r_50_41"]
        rmse41 = c["rmse_v41"]
        rmse50 = c["rmse_v50"]
        hl = ' style="background:#ecfdf5;font-weight:600;"' if rv50 >= 0.94 else ""
        dom_lbl = str(c["domain"]).replace("_", "/")
        rows_html.append(
            f"<tr{hl}><td>{idx}</td><td>{dom_lbl}</td><td>{c['desc']}</td>"
            f"<td>{int(c['n_f10'])}</td><td>{rv41:.3f}</td><td>{rv42:.3f}</td>"
            f"<td><b>{rv50:.3f}</b></td><td>{dr:+.3f}</td>"
            f"<td>{rmse41:.3f}</td><td><b>{rmse50:.3f}</b></td></tr>"
        )
    table_body = "\n".join(rows_html)

    def furi(p):
        return "file:///" + p.replace("\\", "/")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>ECG Master Studio v5.0 — Illustrated Research Report</title>
<style>
  @page {{ size: A4; margin: 14mm 14mm 15mm 14mm; }}
  body {{ font-family: 'Segoe UI', Arial, sans-serif; color: #1e293b; font-size: 10pt; line-height: 1.5; margin: 0; }}
  .hero {{ background: linear-gradient(135deg, #0f172a 0%, #0369a1 100%); color: white; padding: 13px 18px; border-radius: 10px; margin-bottom: 10px; }}
  .hero h1 {{ font-size: 14.8pt; margin: 0 0 5px 0; line-height: 1.22; text-align: left; }}
  .hero .meta {{ font-size: 8.1pt; color: #bae6fd; margin: 0; line-height: 1.38; text-align: left; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin: 9px 0 11px 0; }}
  .kpi {{ background: #f8fafc; border: 1px solid #cbd5e1; border-top: 3px solid #059669; border-radius: 8px; padding: 8px 8px; text-align: center; }}
  .kpi .val {{ font-size: 14.5pt; font-weight: 800; color: #065f46; }}
  .kpi .lbl {{ font-size: 7.7pt; color: #475569; margin-top: 2px; }}
  h2 {{ color: #0369a1; font-size: 13pt; border-bottom: 2px solid #e0f2fe; padding-bottom: 3px; margin: 18px 0 8px 0; page-break-after: avoid; }}
  h3 {{ color: #0f172a; font-size: 10.8pt; margin: 12px 0 5px 0; page-break-after: avoid; }}
  p {{ margin: 0 0 8px 0; text-align: justify; }}
  .callout {{ background: #f0f9ff; border-left: 4px solid #0284c7; padding: 10px 14px; border-radius: 0 6px 6px 0; margin: 10px 0; font-size: 9.5pt; }}
  .callout-green {{ background: #ecfdf5; border-left: 4px solid #059669; padding: 10px 14px; border-radius: 0 6px 6px 0; margin: 10px 0; font-size: 9.5pt; }}
  figure {{ margin: 12px 0 14px 0; text-align: center; page-break-inside: avoid; }}
  figure img {{ max-width: 100%; height: auto; border: 1px solid #e2e8f0; border-radius: 6px; }}
  figcaption {{ font-size: 8.4pt; color: #475569; margin-top: 5px; text-align: left; line-height: 1.38; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 7.9pt; margin: 10px 0; }}
  th {{ background: #0f172a; color: white; padding: 5px 4px; text-align: center; }}
  td {{ border-bottom: 1px solid #e2e8f0; padding: 3.5px 4px; text-align: center; }}
  td:nth-child(3) {{ text-align: left; }}
  .pb {{ page-break-before: always; }}
  .footer-note {{ font-size: 8pt; color: #64748b; border-top: 1px solid #e2e8f0; padding-top: 8px; margin-top: 14px; }}
</style>
</head>
<body>

<div class="hero">
  <h1>Physics-Constrained 3D Vectorcardiographic Synthesis of 12-Lead Electrocardiograms: Empirical Kors Calibration &amp; Validation Against PTB-XL</h1>
  <p class="meta"><b>Mostafa Ahmed</b> &bull; Faculty of Medicine, Beni-Suef National University, Beni Suef, Egypt &bull; ORCID: 0009-0006-1278-4692 &bull; mostafaahmedmostafa533_med26@bsunu.edu.eg</p>
  <p class="meta" style="margin-top:2px;"><b>Code &amp; 72-Case Atlas (MIT):</b> {GITHUB_SHORT} &bull; <b>Zenodo DOI:</b> {ZENODO_DOI}</p>
</div>

<div class="kpi-grid">
  <div class="kpi"><div class="val">0.948</div><div class="lbl">Mean 12-Lead r on 20 Major Cohorts (Unseen Fold 10)</div></div>
  <div class="kpi"><div class="val">−63.6%</div><div class="lbl">12-Lead RMSE Drop (0.170 → 0.062 mV, 34/35 Improved)</div></div>
  <div class="kpi"><div class="val">19.4% vs 19.6%</div><div class="lbl">AFib Within-Patient CV Match (Unseen Fold 10, n=152)</div></div>
  <div class="kpi"><div class="val">72 / 72</div><div class="lbl">Exact Einthoven &amp; Goldberger Physics (1.0e−6 mV)</div></div>
</div>

<h2>1. Executive Summary (Plain-Language Overview)</h2>
<p>Accurate 12-lead ECG interpretation is a cornerstone of clinical medicine, yet international meta-analyses report average diagnostic accuracy of only 42% among medical students and 56% among residents. Static clinical ECG databases cannot be interactively manipulated (e.g., changing heart rate, potassium levels, AV block ratios, or lead reversals in real time), while biophysical finite-element cardiac models require supercomputers and deep neural generators act as black boxes that cannot synthesize rare emergencies absent from their training data.</p>
<p><b>ECG Master Studio v5.0</b> solves this gap with a lightweight, real-time 3D cardiac dipole engine covering <b>72 clinical conditions</b>. In this study, the engine was calibrated strictly on the <b>PTB-XL v1.0.3</b> (PhysioNet DOI: <code>10.13026/kfzx-aw45</code>) development split (Folds 1&ndash;8; 17,418 ECGs from 15,023 unique patients) and evaluated blind on <b>unseen PTB-XL Fold 10 (1,780 multi-label condition-record instances spanning 1,500 unique ECG records from 1,330 unique patients; zero patient overlap with Folds 1&ndash;8)</b> through a transparent 3-stage ablation: <b>v4.1</b> (textbook heuristic baseline) &rarr; <b>v4.2</b> (scalar parameter &amp; AFib calibration) &rarr; <b>v5.0</b> (empirical Kors thoracic transfer matrix + 10-Gaussian 3D VCG wavefronts).</p>

<div class="callout-green">
  <b>Key Clinical &amp; Engineering Takeaway:</b> Replacing approximate precordial chest-lead weights with an empirically derived Kors-style thoracic matrix unlocked a massive leap in realism across 34 of 35 cardiac pathologies (Wilcoxon <i>p</i> = 7.28 &times; 10<sup>&minus;10</sup>) while preserving 100% interactive sliders, exact limb physics, and 37 life-threatening rare emergencies absent from PTB-XL.
</div>

<figure>
  <img src="{furi(os.path.join(MAIN_FIG, 'fig1_study_design_and_coverage.png'))}" style="max-height: 72mm;" alt="Fig 1"/>
  <figcaption><b>Figure 1.</b> Coverage of the 72-condition ECG Master Studio library against PTB-XL v1.0.3 (21,799 ECGs): 35 conditions (48.6%) map directly across 6 clinical domains for quantitative hold-out validation, while 37 rare/emergency conditions (51.4%) highlight the clinical education gap filled by mechanistic 3D dipole synthesis.</figcaption>
</figure>

<div class="pb"></div>
<h2>2. Atrial Fibrillation Rhythm &amp; Precordial Progression Results</h2>
<p>In real human atrial fibrillation, ventricular RR irregularity is constrained by the AV nodal effective refractory period (~300&ndash;360 ms). Calibrating the engine's shifted-Gamma model on Folds 1&ndash;8 yielded <b>RR<sub>min</sub> = 0.34 s</b> and shape <b>&alpha; = 5.0</b>. On unseen Fold 10 (152 recordings, 2,091 real RR intervals), this cut multi-rate sweep rate-normalized Kolmogorov&ndash;Smirnov discrepancy by <b>61.6%</b> (0.140 &rarr; 0.054), aligned within-patient irregularity closely with clinical AFib (<b>sweep CV = 19.43% vs. 19.63%</b>, Mann&ndash;Whitney <i>p</i> = 0.511; default-HR CV = 20.92%, <i>p</i> = 0.118), and showed no statistically significant difference on default-rate normalized KS testing (<i>D</i> = 0.026, <i>p</i> = 0.301).</p>

<figure>
  <img src="{furi(os.path.join(MAIN_FIG, 'fig2_afib_rr_and_poincare.png'))}" alt="Fig 2"/>
  <figcaption><b>Figure 2.</b> Unseen Fold 10 AFib RR validation (n = 152 recordings, 130 unique patients): (A) raw RR distribution, (B) rate-normalized within-patient RR distribution demonstrating close irregularity concordance across heart rates, and (C) Poincaré plot (RR<sub>n</sub> vs. RR<sub>n+1</sub>).</figcaption>
</figure>

<figure>
  <img src="{furi(os.path.join(MAIN_FIG, 'fig3_precordial_rs_ablation.png'))}" alt="Fig 3"/>
  <figcaption><b>Figure 3.</b> Precordial V1–V6 R-wave and S-wave progression on unseen Fold 10 Normal Sinus Rhythm (n = 655) and LV Hypertrophy (n = 175). v5.0 cuts Normal S-wave MAE by 52.8% (0.28 &rarr; 0.13 mV) and reproduces physiological mid-axillary attenuation (R<sub>V5</sub> &gt; R<sub>V6</sub>).</figcaption>
</figure>

<div class="pb"></div>
<h2>3. Why Kors Thoracic Physics Matters &amp; Representative Overlays</h2>
<p>Fitting the 3&times;6 precordial transfer matrix strictly on Folds 1–8 revealed two critical human anatomical facts missed by naive heuristics: (1) leads V1–V3 carry strong <i>negative</i> X-axis weights (&minus;1.308, &minus;1.086, &minus;0.395), naturally generating deep right-precordial S-waves from leftward LV forces; and (2) leads V4–V6 carry strong positive Y-axis weights (+0.962, +0.862, +0.589) due to their inferior 5th-intercostal-space placement. This raised the theoretical 3D Rank-3 dipole ceiling across all 35 conditions to <b>r = 0.9809</b>.</p>

<figure>
  <img src="{furi(os.path.join(MAIN_FIG, 'fig5_kors_torso_matrix_and_domains.png'))}" alt="Fig 5"/>
  <figcaption><b>Figure 4 (Paper Fig. 5).</b> (A) Legacy heuristic vs. empirically derived Kors-style precordial transfer weights (V1–V6). (B) Domain-level ablation progression across all 6 cardiology domains on unseen PTB-XL Fold 10 (v4.1 &rarr; v4.2 &rarr; v5.0).</figcaption>
</figure>

<figure>
  <img src="{furi(os.path.join(MAIN_FIG, 'fig6_multi_pathology_showcase.png'))}" alt="Fig 6"/>
  <figcaption><b>Figure 5 (Paper Fig. 6).</b> Representative unseen Fold 10 waveform overlays across II, V1, V2, and V5 for Normal Sinus Rhythm (n = 655), LVH (n = 175), Complete LBBB (n = 54), and Chronic Anterior MI (n = 45), showing v5.0 tracking the clinical median with per-lead r = 0.90–1.00.</figcaption>
</figure>

<div class="pb"></div>
<h2>4. Comprehensive 35-Condition Hold-Out Ablation (Unseen Fold 10)</h2>
<figure>
  <img src="{furi(os.path.join(MAIN_FIG, 'fig4_all35_ablation_progression.png'))}" style="max-height: 218mm;" alt="Fig 4"/>
  <figcaption><b>Figure 6 (Paper Fig. 4).</b> Complete 35-condition stepwise ablation (v4.1 &rarr; v4.2 &rarr; v5.0) on strictly unseen PTB-XL Fold 10 (1,780 multi-label instances across 1,500 unique ECGs / 1,330 patients) alongside exact Fold-10 Leave-One-Patient-Out (LOPO) real-human inter-patient median benchmarks (open diamonds; all 32 cohorts with <i>n</i> &ge; 5, range <i>r</i> = 0.383&ndash;0.810). v5.0 improved 34/35 conditions (mean <i>r</i> = 0.879; 20 major cohorts <i>n</i> &ge; 15 mean <i>r</i> = 0.948) and exceeded the real-human Fold-10 LOPO median across 32/32 benchmarked cohorts.</figcaption>
</figure>

<div class="pb"></div>
<h2>5. Complete Quantitative Benchmark Table (Unseen PTB-XL Fold 10)</h2>
<table>
  <thead>
    <tr><th>#</th><th>Domain</th><th>Condition</th><th>F10 n</th><th>v4.1 r</th><th>v4.2 r</th><th>v5.0 r</th><th>&Delta;r</th><th>v4.1 RMSE</th><th>v5.0 RMSE</th></tr>
  </thead>
  <tbody>
    {table_body}
  </tbody>
</table>
<p style="font-size:8.2pt;color:#475569;margin-top:4px;"><i>Note:</i> Across the 35 clinical cohorts, 1,780 multi-label condition-record instances represent 1,500 unique Fold-10 ECG recordings (68.2% of 2,198 total Fold-10 records) from 1,330 unique patients (zero patient overlap with Folds 1&ndash;8); 212 unique records appear in &ge;2 cohorts due to multi-label PTB-XL annotations (mean 1.187 cohorts/record). Highlighted rows indicate <i>r</i> &ge; 0.94.</p>

<div class="pb"></div>
<h2>6. Rare Emergency Coverage Example &amp; Honest Study Limitations</h2>
<p>Beyond the 35 PTB-XL-validated conditions, <b>37/72 presets (51.4%)</b> cover acute, life-threatening, or technical scenarios absent from PTB-XL SCP labels—such as Brugada Type 1, de Winter T-waves, Wellens syndrome, Torsades de Pointes, VFib, hyperkalemia, Osborn J-waves, dextrocardia, and LA/RA lead reversal—all verified to obey exact Einthoven and Goldberger laws (1.00 &times; 10<sup>&minus;6</sup> mV).</p>

<figure>
  <img src="{furi(os.path.join(ALL72_PAN, '23_brugada_12lead.png'))}" alt="Brugada"/>
  <figcaption><b>Figure 7 (Atlas Example — Case 23/72).</b> Brugada Syndrome Type 1 rendered mathematically on a standard clinical millimeter ECG grid (200 ms / 0.5 mV major, 40 ms / 0.1 mV minor), demonstrating classic &ge;2 mm coved ST-segment elevation descending into inverted T-waves in V1–V2 with exact Einthoven and Goldberger physics.</figcaption>
</figure>

<div class="callout">
  <b>Transparent Limitations &amp; Future Work:</b> (1) A single 3D cardiac dipole (Rank-3) is a real-time volume-conductor approximation (~2% near-field non-dipolar residual vs. supercomputer finite-element models); (2) v5.0 VCG profiles represent empirically fitted population templates on Folds 1&ndash;8 rather than de novo cellular ion-channel PDEs; (3) full-beat 12-lead Pearson <i>r</i> is naturally weighted toward the high-amplitude QRS complex, so subtle P-wave or ST-segment deviations can coexist with high <i>r</i> (mitigated by reporting precordial R/S MAE, AFib RR tests, and the 72-case/864-lead visual atlas); (4) very small Fold-10 subsets (e.g., 3AVB <i>n</i> = 2, 2AVB <i>n</i> = 1) exhibit high inter-patient variance; (5) Future work will add stochastic inter-patient population sampling and downstream deep-learning classifier benchmarking.
</div>

<div class="footer-note">
  <b>Data, Code &amp; Permanent Archive:</b> Reference ECG data from PTB-XL v1.0.3 (PhysioNet, <code>https://doi.org/10.13026/kfzx-aw45</code>). The open-source reproducibility suite (MIT License) and complete 72-case / 864-lead verification atlas (Release v5.0.0) are publicly available at <code>{GITHUB_URL}</code> and permanently archived on Zenodo (<b>DOI: <code>{ZENODO_DOI}</code></b>, <code>{ZENODO_URL}</code>). Full formal equations are provided in <i>ECG_Master_Studio_v5_Equations_Sheet.pdf</i>.
</div>

</body>
</html>"""

    html_path = os.path.join(PACK_DIR, "_readable_report_src.html")
    pdf_path = os.path.join(PACK_DIR, "ECG_Master_Studio_v5_Readable_Report.pdf")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)

    cmd = [
        EDGE_EXE,
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        furi(html_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if os.path.exists(pdf_path) and os.path.getsize(pdf_path) > 50000:
        os.remove(html_path)
        print("Saved Illustrated Readable Report PDF:", pdf_path, f"({os.path.getsize(pdf_path)/1024/1024:.2f} MB)")
    else:
        raise RuntimeError(f"Edge PDF generation failed: {res.stderr}")


if __name__ == "__main__":
    build_equations_pdf()
    build_readable_report_pdf()
