import json
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP_DIR = os.path.join(BASE_DIR, "snapshots", "v5.0_kors_vcg")
FITS_PATH = os.path.join(BASE_DIR, "outputs", "v50_research", "v50_vcg_fits_f18_max.json")
CASES_PATH = os.path.join(APP_DIR, "cases_db.json")
OUT_CS = os.path.join(APP_DIR, "EcgVcgProfiles.cs")

APP_TO_PTB = [
    ("nsr", "PURE_NORM"),
    ("sinus_bradycardia", "SBRAD"),
    ("sinus_tachycardia", "STACH"),
    ("sinus_arrhythmia", "SARRH"),
    ("afib", "AFIB"),
    ("aflutter", "AFLT"),
    ("svt_avnrt", "SVT_ALL"),
    ("pac_frequent", "PAC"),
    ("av_block_1", "1AVB"),
    ("mobitz_1", "2AVB"),
    ("av_block_3", "3AVB"),
    ("rbbb", "CRBBB_PURE"),
    ("lbbb", "CLBBB"),
    ("lafb", "LAFB_PURE"),
    ("lpfb", "LPFB"),
    ("bifascicular_block", "BIFASC"),
    ("trifascicular_block", "TRIFASC"),
    ("wpw", "WPW"),
    ("lvh_strain", "LVH"),
    ("rvh", "RVH"),
    ("lae_p_mitrale", "LAO_LAE"),
    ("rae_p_pulmonale", "RAO_RAE"),
    ("hocm", "SEHYP"),
    ("stemi_inferior", "IMI_ACUTE"),
    ("stemi_anterior", "AMI_ACUTE"),
    ("old_anterior_mi", "AMI_CHRONIC"),
    ("ext_ant_stemi", "ALMI_ACUTE"),
    ("stemi_lateral", "LMI_ALL"),
    ("stemi_posterior", "PMI_ALL"),
    ("nstemi_subendo", "NSTEMI_STD"),
    ("long_qt", "LNGQT"),
    ("low_voltage", "LVOLT"),
    ("digoxin_effect", "DIG"),
    ("pvc_bigeminy", "BIGU"),
    ("vvi_pacemaker", "PACE"),
]

data = json.load(open(FITS_PATH, "r", encoding="utf-8"))
cases = json.load(open(CASES_PATH, "r", encoding="utf-8"))
case_map = {c["id"]: c for c in cases}
P_prec = data["P_prec_v50"]
fits = data["fits"]


def ref_repol_sec(cfg):
    hr = max(30.0, min(240.0, float(cfg.get("heartRate", 75.0))))
    if cfg.get("drugClass") in ("II", "IV", "digoxin"):
        hr = max(38.0, hr * 0.80)
    rr = 60.0 / hr
    repol = max(0.22, min(0.48, 0.35 * (rr ** 0.35)))
    if cfg.get("isDigoxin") or cfg.get("drugClass") == "digoxin":
        repol = max(0.18, repol - 0.055)
    if cfg.get("rhythmId") == "long_qt":
        repol = max(repol, 0.48)
    return repol


lines = []
lines.append("using System;")
lines.append("using System.Collections.Generic;")
lines.append("")
lines.append("namespace EcgMasteryStudio")
lines.append("{")
lines.append("    /// <summary>")
lines.append("    /// Single physiological 3D Gaussian dipole wavefront in vectorcardiographic space (Dx, Dy, Dz).")
lines.append("    /// </summary>")
lines.append("    public struct VcgWave3D")
lines.append("    {")
lines.append("        public readonly double MuSec;")
lines.append("        public readonly double SigmaSec;")
lines.append("        public readonly double Dx;")
lines.append("        public readonly double Dy;")
lines.append("        public readonly double Dz;")
lines.append("")
lines.append("        public VcgWave3D(double muSec, double sigmaSec, double dx, double dy, double dz)")
lines.append("        {")
lines.append("            MuSec = muSec; SigmaSec = sigmaSec; Dx = dx; Dy = dy; Dz = dz;")
lines.append("        }")
lines.append("    }")
lines.append("")
lines.append("    /// <summary>")
lines.append("    /// Compact 10-Gaussian (2 Bi-Atrial P + 5 QRS + 3 ST-T) parametric 3D VCG profile calibrated on PTB-XL Folds 1-8.")
lines.append("    /// Supports dynamic interactive scaling of HR/QTc, PR, QRS duration, frontal axis, R/T/P amplitude, and ST shift.")
lines.append("    /// </summary>")
lines.append("    public sealed class VcgProfile3D")
lines.append("    {")
lines.append("        public readonly string Id;")
lines.append("        public readonly VcgWave3D[] PWaves;")
lines.append("        public readonly VcgWave3D[] QrsWaves;")
lines.append("        public readonly VcgWave3D[] SttWaves;")
lines.append("        public readonly double RefQrsSec;")
lines.append("        public readonly double RefAxisDeg;")
lines.append("        public readonly double RefRAmp;")
lines.append("        public readonly double RefTAmp;")
lines.append("        public readonly double RefPAmp;")
lines.append("        public readonly double RefPrSec;")
lines.append("        public readonly double RefRepolSec;")
lines.append("        public readonly double RefStShift;")
lines.append("")
lines.append("        public bool HasPWave { get { return PWaves != null && PWaves.Length > 0; } }")
lines.append("")
lines.append("        public VcgProfile3D(string id, VcgWave3D[] pWaves, VcgWave3D[] qrsWaves, VcgWave3D[] sttWaves,")
lines.append("            double refQrs, double refAxis, double refR, double refT, double refP, double refPr, double refRepol, double refSt)")
lines.append("        {")
lines.append("            Id = id; PWaves = pWaves; QrsWaves = qrsWaves; SttWaves = sttWaves;")
lines.append("            RefQrsSec = refQrs; RefAxisDeg = refAxis; RefRAmp = refR; RefTAmp = refT;")
lines.append("            RefPAmp = refP; RefPrSec = refPr; RefRepolSec = refRepol; RefStShift = refSt;")
lines.append("        }")
lines.append("    }")
lines.append("")
lines.append("    /// <summary>")
lines.append("    /// Kors-style empirically calibrated 3D torso volume-conductor projection matrix (exact Einthoven/Goldberger limb leads")
lines.append("    /// + PTB-XL Folds 1-8 calibrated precordial V1-V6 transfer vectors) and 35 validated 3D VCG profiles (v5.0).")
lines.append("    /// </summary>")
lines.append("    public static class EcgVcgProfiles")
lines.append("    {")
lines.append("        private static readonly double Sqrt3Half = Math.Sqrt(3.0) * 0.5;")
lines.append("")
px = ", ".join(f"{v:+.5f}" for v in P_prec[0])
py = ", ".join(f"{v:+.5f}" for v in P_prec[1])
pz = ", ".join(f"{v:+.5f}" for v in P_prec[2])
lines.append("        public static readonly double[] KorsLeadX = {")
lines.append(f"            1.0, 0.5, -0.5, -0.75, +0.75, 0.0,")
lines.append(f"            {px}")
lines.append("        };")
lines.append("        public static readonly double[] KorsLeadY = {")
lines.append(f"            0.0, Sqrt3Half, Sqrt3Half, -0.5 * Sqrt3Half, -0.5 * Sqrt3Half, Sqrt3Half,")
lines.append(f"            {py}")
lines.append("        };")
lines.append("        public static readonly double[] KorsLeadZ = {")
lines.append(f"            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,")
lines.append(f"            {pz}")
lines.append("        };")
lines.append("")
lines.append("        private static readonly Dictionary<string, VcgProfile3D> _profiles = new Dictionary<string, VcgProfile3D>(StringComparer.OrdinalIgnoreCase);")
lines.append("")
lines.append("        public static bool HasProfile(string id)")
lines.append("        {")
lines.append("            return !string.IsNullOrEmpty(id) && _profiles.ContainsKey(id);")
lines.append("        }")
lines.append("")
lines.append("        public static bool TryGet(string id, out VcgProfile3D profile)")
lines.append("        {")
lines.append("            if (string.IsNullOrEmpty(id)) { profile = null; return false; }")
lines.append("            return _profiles.TryGetValue(id, out profile);")
lines.append("        }")
lines.append("")
lines.append("        private static void Register(VcgProfile3D p) { _profiles[p.Id] = p; }")
lines.append("")
lines.append("        static EcgVcgProfiles()")
lines.append("        {")

for app_id, ptb_key in APP_TO_PTB:
    fit = fits[ptb_key]
    c = case_map[app_id]
    cfg = c.get("config", {})
    ref_qrs = float(cfg.get("qrsDuration", 0.085))
    ref_axis = float(cfg.get("axisDegrees", c.get("axisDegrees", 60.0)))
    ref_r = float(cfg.get("rAmp", 1.25))
    ref_t = float(cfg.get("tAmp", 0.35))
    ref_p = float(cfg.get("pAmp", 0.18))
    ref_pr = float(cfg.get("prInterval", 0.16))
    ref_st = float(cfg.get("stShift", 0.0))
    ref_rep = ref_repol_sec(cfg)

    pw = [w for w in fit["waves"] if w["kind"].startswith("P")]
    qw = [w for w in fit["waves"] if w["kind"].startswith("QRS")]
    tw = [w for w in fit["waves"] if w["kind"].startswith("STT")]

    p_items = ", ".join(f"new VcgWave3D({w['mu']:.5f}, {w['sig']:.5f}, {w['dx']:.5f}, {w['dy']:.5f}, {w['dz']:.5f})" for w in pw)
    q_items = ", ".join(f"new VcgWave3D({w['mu']:.5f}, {w['sig']:.5f}, {w['dx']:.5f}, {w['dy']:.5f}, {w['dz']:.5f})" for w in qw)
    t_items = ", ".join(f"new VcgWave3D({w['mu']:.5f}, {w['sig']:.5f}, {w['dx']:.5f}, {w['dy']:.5f}, {w['dz']:.5f})" for w in tw)

    lines.append(f"            // {app_id} <- PTB-XL {ptb_key} (Folds 1-8 fit r={fit['mean_r']:.4f})")
    lines.append(f"            Register(new VcgProfile3D(\"{app_id}\",")
    lines.append(f"                new VcgWave3D[] {{ {p_items} }},")
    lines.append(f"                new VcgWave3D[] {{ {q_items} }},")
    lines.append(f"                new VcgWave3D[] {{ {t_items} }},")
    lines.append(f"                {ref_qrs:.4f}, {ref_axis:.2f}, {ref_r:.4f}, {ref_t:.4f}, {ref_p:.4f}, {ref_pr:.4f}, {ref_rep:.5f}, {ref_st:.4f}));")

lines.append("        }")
lines.append("    }")
lines.append("}")

with open(OUT_CS, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("Generated upgraded 10-Gaussian EcgVcgProfiles.cs:", OUT_CS)
