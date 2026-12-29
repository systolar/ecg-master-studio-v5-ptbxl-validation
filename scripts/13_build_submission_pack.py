import copy
import glob
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import zipfile

import docx
import pypandoc
from lxml import etree
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(_THIS_DIR) if os.path.basename(_THIS_DIR) == "scripts" else _THIS_DIR
PAPER_DIR = os.path.join(BASE_DIR, "paper")
MAIN_FIG_DIR = os.path.join(BASE_DIR, "outputs", "paper_figures_v50", "main_figures")
ALL72_DIR = os.path.join(BASE_DIR, "outputs", "paper_figures_v50", "all_72_cases")
V50_RES_DIR = os.path.join(BASE_DIR, "outputs", "v50_research")
PACK_DIR = os.path.join(BASE_DIR, "submission_pack")
UPLOAD_JOURNAL_DIR = os.path.join(PACK_DIR, "01_UPLOAD_TO_JOURNAL_OF_ELECTROCARDIOLOGY")
UPLOAD_GITHUB_DIR = os.path.join(PACK_DIR, "02_UPLOAD_TO_GITHUB_REPRODUCIBILITY")
os.makedirs(PACK_DIR, exist_ok=True)

AUTHOR_NAME = "Mostafa Ahmed"
AFFILIATION = "Faculty of Medicine, Beni-Suef National University, Beni Suef, Egypt"
EMAIL = "mostafaahmedmostafa533_med26@bsunu.edu.eg"
ORCID = "0009-0006-1278-4692"
PTBXL_DOI = "10.13026/kfzx-aw45"
PTBXL_DOI_URL = f"https://doi.org/{PTBXL_DOI}"
GITHUB_REPO_URL = "https://github.com/systolar/ecg-master-studio-v5-ptbxl-validation"
ZENODO_DOI = "10.5281/zenodo.25733177"
ZENODO_DOI_URL = f"https://doi.org/{ZENODO_DOI}"
ZENODO_BADGE_MD = f"[![DOI](https://zenodo.org/badge/DOI/{ZENODO_DOI}.svg)]({ZENODO_DOI_URL})"

TITLE = (
    "Physics-Constrained 3D Vectorcardiographic Synthesis of 12-Lead Electrocardiograms: "
    "Empirical Kors Thoracic Calibration, Dual-Pacemaker Arrhythmia Modeling, and "
    "Leakage-Free Validation Against PTB-XL"
)
RUNNING_TITLE = "Physics-Constrained 3D VCG 12-Lead ECG Synthesis"

COMPETING_INTERESTS = (
    "The author is the developer of ECG Master Studio. This work received no external "
    "commercial sponsorship, and the author declares no other competing financial or "
    "non-financial interests."
)

FUNDING_STATEMENT = (
    "This research received no specific grant from any funding agency in the public, "
    "commercial, or not-for-profit sectors."
)

ETHICS_STATEMENT = (
    "This study exclusively analyzed publicly available, fully de-identified retrospective "
    "clinical ECG recordings from the PTB-XL PhysioNet repository together with "
    "mathematically generated synthetic signals. No new human subjects were recruited and "
    "no protected health information was accessed; accordingly, institutional review board "
    "(IRB) approval and informed consent were not required."
)

DATA_AVAILABILITY_STATEMENT = (
    f"All clinical validation data are publicly available through PhysioNet as the PTB-XL "
    f"Electrocardiography Dataset v1.0.3 ({PTBXL_DOI_URL}). The complete open-source "
    f"reproducibility suite (MIT License)—including the C# synthesis engine source code, "
    f"archived version snapshots (v4.1, v4.2, and v5.0), the 500 Hz batch evaluation harness, "
    f"calibration and statistical analysis scripts, numerical summary tables, and the full "
    f"72-case / 864-lead visual verification atlas (Release v5.0.0)—is publicly available on "
    f"GitHub at {GITHUB_REPO_URL} and permanently archived on Zenodo at {ZENODO_DOI_URL}."
)

AI_DISCLOSURE_HEADING = (
    "Declaration of Generative AI and AI-Assisted Technologies in the Manuscript Preparation Process"
)

AI_DISCLOSURE_STATEMENT = (
    "During the preparation of this work, the author used Google Antigravity (Gemini) "
    "to assist with software engineering, data analysis scripting, statistical verification, "
    "and manuscript language editing. After using this tool, the author reviewed and edited "
    "the content as needed and takes full responsibility for the content of the published article."
)

MIT_LICENSE = f"""MIT License

Copyright (c) 2026 {AUTHOR_NAME}

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

# Strictly <= 250 words with IOP Physiological Measurement mandatory headings
# Written cleanly in passive/single-author voice (zero "we"/"our"/"us")
ABSTRACT_IOP_SECTIONS = [
    (
        "Objective",
        "To develop and validate ECG Master Studio v5.0, a real-time, physics-constrained "
        "3D vectorcardiographic (VCG) 12-lead ECG synthesizer spanning 72 clinical conditions.",
    ),
    (
        "Approach",
        "The C# engine enforces exact Einthoven (II = I + III) and Goldberger "
        "(aVR + aVL + aVF = 0) limb physics with a dual-pacemaker conduction state machine "
        "and shifted-Gamma atrial fibrillation (AFib) RR generator (RR_min = 0.34 s, "
        "alpha = 5.0). Exclusively on PTB-XL v1.0.3 Folds 1–8 (17,418 records from 15,023 "
        "unique patients), an empirical Kors-style precordial transfer matrix and 10-Gaussian "
        "3D VCG profiles were fitted via ridge-regularized Variable Projection across 35 "
        "conditions. Stepwise ablation (v4.1, v4.2, v5.0) was evaluated blind on unseen "
        "PTB-XL Fold 10 (1,500 unique records from 1,330 patients; 1,780 multi-label "
        "instances; zero patient overlap).",
    ),
    (
        "Main results",
        "All 72 presets satisfied limb laws (max residual 1.00e-6 mV). On Fold 10 AFib "
        "(n = 152), normalized RR Kolmogorov–Smirnov D fell 61.6% (0.140 to 0.054), with "
        "sweep CV aligning with patients (19.43% vs. 19.63%, Mann–Whitney p = 0.511). Across "
        "35 unseen conditions, mean 12-lead Pearson r rose from 0.576 (v4.1) and 0.635 "
        "(v4.2) to 0.879 (median 0.912; 34/35 improved, Wilcoxon p = 7.28e-10), cutting RMSE "
        "63.6% (0.170 to 0.062 mV) and exceeding Fold-10 leave-one-patient-out human medians "
        "in 32/32 cohorts (n >= 5). On 20 major cohorts (n >= 15), v5.0 reached mean r = 0.948.",
    ),
    (
        "Significance",
        "Empirical Kors thoracic calibration with compact 10-Gaussian 3D VCG wavefronts "
        "delivers real-time, high-fidelity 12-lead synthesis under exact dipole physics "
        "while covering 37 rare emergencies absent from PTB-XL.",
    ),
]

HIGHLIGHTS = [
    "Real-time 3D cardiac dipole ECG engine spans 72 conditions with exact limb physics.",
    "Empirical Kors matrix and 10-Gaussian VCGs fitted strictly on PTB-XL Folds 1-8.",
    "Unseen Fold 10 mean r rose from 0.576 to 0.879 (0.948 across 20 major cohorts).",
    "12-lead RMSE fell 63.6% (0.170 to 0.062 mV); exceeded Fold-10 LOPO in 32/32.",
    "Shifted-Gamma AFib model aligned with clinical CV (19.43% vs 19.63%, p = 0.511).",
]

NAVY = RGBColor(0x11, 0x22, 0x44)
DARK = RGBColor(0x1A, 0x1A, 0x1A)
MUTED = RGBColor(0x55, 0x55, 0x55)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def set_run_font_tnr(run, size_pt=12, color_rgb=DARK, bold=None, italic=None):
    """Apply Times New Roman cleanly to a <w:r> without modifying text or OMML."""
    run.font.name = "Times New Roman"
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), "Times New Roman")
    rFonts.set(qn("w:hAnsi"), "Times New Roman")
    rFonts.set(qn("w:cs"), "Times New Roman")
    if size_pt is not None:
        run.font.size = Pt(size_pt)
    if color_rgb is not None:
        run.font.color.rgb = color_rgb
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def add_page_number_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    r1 = p.add_run("Page ")
    set_run_font_tnr(r1, size_pt=10, color_rgb=MUTED)

    fld1 = OxmlElement("w:fldChar")
    fld1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld2 = OxmlElement("w:fldChar")
    fld2.set(qn("w:fldCharType"), "separate")
    fld3 = OxmlElement("w:fldChar")
    fld3.set(qn("w:fldCharType"), "end")

    r_pg = p.add_run()
    set_run_font_tnr(r_pg, size_pt=10, color_rgb=MUTED)
    r_pg._r.append(fld1)
    r_pg._r.append(instr)
    r_pg._r.append(fld2)
    r_pg._r.append(fld3)


def init_doc(add_page_numbers=False):
    d = docx.Document()
    for sec in d.sections:
        sec.top_margin = Inches(1.0)
        sec.bottom_margin = Inches(1.0)
        sec.left_margin = Inches(1.0)
        sec.right_margin = Inches(1.0)
        if add_page_numbers:
            add_page_number_footer(sec)
    normal = d.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.font.color.rgb = DARK
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.space_before = Pt(0)
    return d


def add_heading_styled(d, text, level=1, align=WD_ALIGN_PARAGRAPH.LEFT):
    p = d.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_before = Pt(12 if level == 1 else 9)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    sz = 14 if level == 1 else (12.5 if level == 2 else 12)
    set_run_font_tnr(r, size_pt=sz, color_rgb=NAVY, bold=True)
    return p


def add_body_para(d, text, italic=False, bold=False, space_after=6, line_spacing=1.5, align=None):
    p = d.add_paragraph()
    if align is not None:
        p.alignment = align
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = line_spacing
    r = p.add_run(text)
    set_run_font_tnr(r, size_pt=12, color_rgb=DARK, bold=bold, italic=italic)
    return p


def add_label_value(d, label, value, space_after=5, line_spacing=1.4):
    """Add 'Label: Value' with guaranteed space after the colon and bold label."""
    p = d.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = line_spacing
    r_lbl = p.add_run(f"{label}: ")
    set_run_font_tnr(r_lbl, size_pt=12, color_rgb=DARK, bold=True)
    r_val = p.add_run(value)
    set_run_font_tnr(r_val, size_pt=12, color_rgb=DARK, bold=False)
    return p


def add_signature_block(d, lines):
    """Add a clean multi-line block where each line is its own tight paragraph (zero glued newlines)."""
    for idx, (text, is_bold) in enumerate(lines):
        p = d.add_paragraph()
        p.paragraph_format.space_before = Pt(8 if idx == 0 else 0)
        p.paragraph_format.space_after = Pt(6 if idx == len(lines) - 1 else 1)
        p.paragraph_format.line_spacing = 1.2
        r = p.add_run(text)
        set_run_font_tnr(r, size_pt=12, color_rgb=DARK, bold=is_bold)


def extract_manuscript_abstract_word_count(md_path: str) -> int:
    """Compute exact Word-rendered Abstract word count from manuscript_ecg_master_studio_v5.md (read-only)."""
    import xml.etree.ElementTree as ET

    with open(md_path, "r", encoding="utf-8") as f:
        text = f.read()
    m = re.search(r"## Abstract\s*\n(.*?)\n\*\*Keywords:\*\*", text, re.DOTALL)
    assert m, "Could not locate Abstract block in manuscript_ecg_master_studio_v5.md"
    abs_md = m.group(1).strip()
    raw_words = len(abs_md.split())
    assert raw_words <= 250, f"Raw markdown abstract exceeds 250 tokens: {raw_words}"

    tmp_docx = tempfile.mktemp(suffix=".docx")
    try:
        pypandoc.convert_text(
            abs_md,
            "docx",
            format="markdown+tex_math_dollars",
            outputfile=tmp_docx,
        )
        with zipfile.ZipFile(tmp_docx) as z:
            xml_bytes = z.read("word/document.xml")
        root = ET.fromstring(xml_bytes)
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        para_strs = ["".join(p.itertext()) for p in root.findall(".//w:p", ns)]
        docx_words = len(" ".join(para_strs).split())
    finally:
        if os.path.exists(tmp_docx):
            os.remove(tmp_docx)
    return docx_words


def build_title_page(main_abs_words: int):
    d = init_doc(add_page_numbers=False)

    p = d.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.3
    r = p.add_run(TITLE)
    set_run_font_tnr(r, size_pt=14.5, color_rgb=NAVY, bold=True)

    p2 = d.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p2.paragraph_format.space_before = Pt(0)
    p2.paragraph_format.space_after = Pt(10)
    p2.paragraph_format.line_spacing = 1.25
    r2 = p2.add_run(f"Running Title: {RUNNING_TITLE}")
    set_run_font_tnr(r2, size_pt=11, color_rgb=MUTED, italic=True)

    add_heading_styled(d, "Author Information", level=2)
    add_label_value(d, "Author", AUTHOR_NAME)
    add_label_value(d, "Affiliation", AFFILIATION)
    add_label_value(d, "ORCID iD", f"https://orcid.org/{ORCID}")
    add_label_value(
        d,
        "Corresponding Author",
        f"{AUTHOR_NAME}, {AFFILIATION}. Email: {EMAIL}",
    )

    add_heading_styled(d, "Manuscript Metadata", level=2)
    add_label_value(d, "Article Type", "Original Research Article (Technical / Methodological Validation)")
    add_label_value(d, "Target Journal", "Journal of Electrocardiology (Elsevier)")
    add_label_value(d, "Abstract Word Count", f"{main_abs_words} words (strictly <= 250 words)")
    add_label_value(
        d,
        "Validation Cohort Summary",
        "PTB-XL v1.0.3 (DOI: 10.13026/kfzx-aw45); Development Folds 1–8 (17,418 ECGs, 15,023 patients) "
        "vs. Unseen Hold-Out Fold 10 (1,500 unique matched ECGs from 1,330 unique patients; 1,780 multi-label "
        "condition-record instances across 35 pathologies; zero patient overlap)",
    )
    add_label_value(
        d,
        "Figures",
        "6 Main Figures (Figs. 1–6) + 1 Supplementary Ablation Figure (Fig. S1) + 72-Case / 864-Lead Verification Atlas",
    )
    add_label_value(d, "Tables", "3 Tables (Tables 1–3)")

    add_heading_styled(d, "CRediT Authorship Contribution Statement", level=2)
    add_label_value(
        d,
        AUTHOR_NAME,
        "Conceptualization, Methodology, Software, Validation, Formal analysis, "
        "Investigation, Data curation, Visualization, Writing – original draft, Writing – review & editing.",
    )

    add_heading_styled(d, "Declarations", level=2)
    add_label_value(d, "Funding", FUNDING_STATEMENT)
    add_label_value(d, "Declaration of Competing Interest", COMPETING_INTERESTS)
    add_label_value(d, "Ethics Approval and Consent to Participate", ETHICS_STATEMENT)
    add_label_value(d, "Data and Code Availability", DATA_AVAILABILITY_STATEMENT)
    add_label_value(
        d,
        AI_DISCLOSURE_HEADING,
        AI_DISCLOSURE_STATEMENT,
    )

    out = os.path.join(PACK_DIR, "01_Title_Page.docx")
    d.save(out)
    print("Saved:", out)


def build_highlights():
    for idx, h in enumerate(HIGHLIGHTS, 1):
        assert len(h) <= 85, f"Highlight {idx} exceeds 85 chars ({len(h)}): {h}"
    assert len(HIGHLIGHTS) == 5, f"Expected 5 highlights, got {len(HIGHLIGHTS)}"

    d = init_doc(add_page_numbers=False)
    add_heading_styled(d, "Highlights", level=1)
    for h in HIGHLIGHTS:
        p = d.add_paragraph(style="List Bullet")
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_after = Pt(4)
        r = p.add_run(h)
        set_run_font_tnr(r, size_pt=12, color_rgb=DARK)
    out = os.path.join(PACK_DIR, "03_Highlights.docx")
    d.save(out)
    print(f"Saved: {out} (5 bullets, max len = {max(len(h) for h in HIGHLIGHTS)} chars <= 85)")


def build_cover_letters():
    # Verify IOP abstract word count <= 250 words
    iop_full = " ".join(f"{hdr}: {body}" for hdr, body in ABSTRACT_IOP_SECTIONS)
    w_iop = len(iop_full.split())
    assert w_iop <= 250, f"IOP Abstract too long: {w_iop} words"
    print(f"Verified IOP Structured Abstract word count: {w_iop} words (<= 250)")

    # 1. Primary Cover Letter: Journal of Electrocardiology (strictly sole-author "I / my")
    d = init_doc(add_page_numbers=False)
    add_body_para(d, "Date: December 28, 2026", space_after=8)

    add_signature_block(
        d,
        [
            ("To the Editor-in-Chief,", False),
            ("Journal of Electrocardiology (Elsevier)", True),
        ],
    )

    add_label_value(d, "Subject", f"Submission of Original Research Manuscript — \"{TITLE}\"", space_after=10)
    add_body_para(d, "Dear Editor-in-Chief,", space_after=8)

    add_body_para(
        d,
        f"I am pleased to submit my original research manuscript titled \"{TITLE}\" for consideration "
        "for publication in the Journal of Electrocardiology.",
    )
    add_body_para(
        d,
        "While realistic 12-lead ECG synthesis is critical for medical education and automated algorithm "
        "benchmarking, existing solutions force a trade-off between computationally heavy finite-element "
        "models, black-box neural generators lacking mechanistic controls, and uncalibrated heuristic "
        "dipole simulators. In this study, I present and rigorously validate ECG Master Studio v5.0, "
        "a real-time, physics-constrained 3D vectorcardiographic (VCG) dipole engine spanning 72 clinical "
        f"conditions. Strictly using the PTB-XL v1.0.3 ({PTBXL_DOI_URL}) development split (Folds 1–8; "
        "17,418 ECGs from 15,023 unique patients), I derived an empirical Kors-style precordial torso "
        "transfer matrix (preserving exact Einthoven and Goldberger limb physics to 1.00e-6 mV), fitted "
        "compact 10-Gaussian 3D VCG wavefront profiles via ridge-regularized Variable Projection across "
        "35 clinical conditions, and calibrated a refractory-constrained shifted-Gamma atrial fibrillation "
        "(AFib) RR generator (RR_min = 0.34 s, alpha = 5.0).",
    )
    add_body_para(
        d,
        "Evaluated blind on strictly unseen PTB-XL Fold 10 (1,500 unique ECG records from 1,330 unique "
        "patients, representing 1,780 multi-label condition-record instances across 35 pathologies with "
        "zero patient overlap) through a stepwise ablation (v4.1 heuristic baseline to v4.2 scalar "
        "calibration to v5.0 Kors-VCG), the engine improved 34 of 35 conditions (Wilcoxon p = 7.28e-10), "
        "raised mean 12-lead Pearson r from 0.576 to 0.879 (median 0.912, and mean r = 0.948 across 20 "
        "well-powered cohorts with n >= 15), reduced 12-lead RMSE by 63.6% (0.170 to 0.062 mV), exceeded "
        "exact Fold-10 leave-one-patient-out real-human inter-patient medians in 32 of 32 benchmarked "
        "cohorts (n >= 5), and aligned closely with clinical AFib within-patient irregularity (multi-rate "
        "sweep CV 19.43% vs. 19.63%, Mann–Whitney p = 0.511; default-rate normalized KS D = 0.026, "
        "p = 0.301). I also quantify the 37/72 (51.4%) rare and emergency conditions absent from PTB-XL "
        "and provide a complete 72-case / 864-lead visual verification atlas.",
    )
    add_body_para(
        d,
        "Given the Journal of Electrocardiology's longstanding leadership in vectorcardiography, "
        "Kors/Dower lead transformations, and quantitative ECG modeling, I believe this study aligns "
        "closely with the journal's scope and readership. I confirm that this manuscript is original, "
        "has not been published previously, and is not under consideration elsewhere. I prefer the "
        "standard subscription publication route. As disclosed transparently on the Title Page, I am "
        "the sole author and developer of ECG Master Studio with no external commercial sponsor or "
        "other competing financial interests, and I used Google Antigravity (Gemini) for software "
        "refactoring, verification scripting, and language editing while taking full responsibility "
        "for all scientific content. The complete open-source reproducibility suite (MIT License) "
        f"and the 72-case / 864-lead verification atlas (Release v5.0.0) are publicly available "
        f"on GitHub ({GITHUB_REPO_URL}) and permanently archived on Zenodo (DOI: {ZENODO_DOI}; "
        f"{ZENODO_DOI_URL}).",
    )
    add_body_para(d, "Thank you for your time and consideration.", space_after=6)

    add_signature_block(
        d,
        [
            ("Sincerely,", False),
            (AUTHOR_NAME, True),
            (AFFILIATION, False),
            (f"ORCID: https://orcid.org/{ORCID}", False),
            (f"Email: {EMAIL}", False),
        ],
    )

    out1 = os.path.join(PACK_DIR, "04_Cover_Letter_J_Electrocardiol.docx")
    d.save(out1)
    print("Saved:", out1)

    # 2. Backup Cover Letters + IOP Structured Abstract (strictly sole-author "I / my", ZERO "we/our/us")
    db = init_doc(add_page_numbers=False)
    add_heading_styled(db, "Backup Target 1: Physiological Measurement (IOP Publishing)", level=1)
    add_heading_styled(db, f"Mandatory Structured Abstract ({w_iop} words, <= 250 words)", level=2)
    for hdr, body in ABSTRACT_IOP_SECTIONS:
        add_label_value(db, hdr, body, space_after=5, line_spacing=1.5)

    add_heading_styled(db, "Cover Letter — Physiological Measurement", level=2)
    add_body_para(db, "Dear Editor-in-Chief of Physiological Measurement,", space_after=8)
    add_body_para(
        db,
        f"I am pleased to submit my original research paper titled \"{TITLE}\" for consideration in "
        "Physiological Measurement. Building upon the physiological ECG modeling literature published in "
        "your journal (including Clifford, Nemati, and Sameni, 2010), I present a real-time 3D VCG "
        f"dipole synthesizer calibrated strictly on PTB-XL v1.0.3 ({PTBXL_DOI_URL}) Folds 1–8 via an "
        "empirical Kors-style thoracic transfer matrix and 10-Gaussian ridge-regularized Variable "
        "Projection, paired with a refractory-constrained shifted-Gamma AFib RR model. Blind hold-out "
        "ablation on unseen PTB-XL Fold 10 (1,500 unique ECG records from 1,330 unique patients; 1,780 "
        "multi-label instances across 35 conditions; zero patient overlap) demonstrates a 63.6% RMSE "
        "reduction, mean 12-lead r = 0.948 across 20 major cohorts, Fold-10 leave-one-patient-out "
        "human benchmark superiority across 32/32 cohorts (n >= 5), and close AFib CV alignment "
        "(19.43% vs. 19.63%, Mann–Whitney p = 0.511), while preserving exact Einthoven and Goldberger "
        "physics across all 72 presets.",
    )
    add_body_para(
        db,
        "This work is original, unpublished, and not under review elsewhere, and I request the standard "
        "subscription publishing route. I am the sole author and developer of ECG Master Studio with no "
        "external commercial sponsor or other competing interests; assistance from Google Antigravity "
        "(Gemini) for scripting and language editing is fully disclosed on the Title Page. The complete "
        "open-source reproducibility suite (MIT License) and 72-case / 864-lead verification atlas "
        f"(Release v5.0.0) are publicly available on GitHub ({GITHUB_REPO_URL}) and permanently "
        f"archived on Zenodo (DOI: {ZENODO_DOI}; {ZENODO_DOI_URL}). Note that the accompanying blinded "
        "manuscript omits all author-identifying details (and repository links can be masked if "
        "double-anonymous peer review is selected).",
    )
    add_signature_block(
        db,
        [
            ("Sincerely,", False),
            (AUTHOR_NAME, True),
            (AFFILIATION, False),
            (f"ORCID: https://orcid.org/{ORCID}", False),
            (f"Email: {EMAIL}", False),
        ],
    )

    add_heading_styled(db, "Backup Target 2: Medical Engineering & Physics (Elsevier)", level=1)
    add_body_para(db, "Dear Editor-in-Chief of Medical Engineering & Physics,", space_after=8)
    add_body_para(
        db,
        f"I am pleased to submit my original research manuscript titled \"{TITLE}\" for consideration in "
        "Medical Engineering & Physics. My study addresses the engineering trade-off between heavy "
        "finite-element cardiac solvers and uncalibrated real-time pedagogical ECG simulators by coupling "
        "exact Einthoven/Goldberger limb dipole physics with an empirically derived Kors thoracic transfer "
        "matrix, 10-Gaussian 3D VCG wavefronts, and a dual-pacemaker conduction state machine calibrated "
        f"exclusively on PTB-XL v1.0.3 ({PTBXL_DOI_URL}) Folds 1–8. Evaluated strictly out-of-sample on "
        "unseen PTB-XL Fold 10 (1,500 unique ECG records from 1,330 patients; 1,780 multi-label instances "
        "across 35 pathologies; zero patient overlap), the calibrated v5.0 engine improves 34/35 "
        "conditions (Wilcoxon p = 7.28e-10), reduces RMSE by 63.6% (0.170 to 0.062 mV), exceeds exact "
        "Fold-10 leave-one-patient-out human medians across 32/32 cohorts (n >= 5), and aligns closely "
        "with clinical AFib RR irregularity (sweep CV 19.43% vs. 19.63%, Mann–Whitney p = 0.511).",
    )
    add_body_para(
        db,
        "The manuscript is original, not submitted elsewhere, and I opt for the standard subscription "
        "publishing route. As detailed on the Title Page, I am the sole author and developer of ECG "
        "Master Studio with no external commercial sponsor, and assistance from Google Antigravity "
        "(Gemini) is transparently disclosed. The complete open-source reproducibility suite (MIT "
        f"License) and 72-case / 864-lead verification atlas (Release v5.0.0) are publicly available "
        f"on GitHub ({GITHUB_REPO_URL}) and permanently archived on Zenodo (DOI: {ZENODO_DOI}; "
        f"{ZENODO_DOI_URL}).",
    )
    add_signature_block(
        db,
        [
            ("Sincerely,", False),
            (AUTHOR_NAME, True),
            (AFFILIATION, False),
            (f"ORCID: https://orcid.org/{ORCID}", False),
            (f"Email: {EMAIL}", False),
        ],
    )

    out2 = os.path.join(PACK_DIR, "05_Backup_Cover_Letters_and_IOP_Abstract.docx")
    db.save(out2)
    print("Saved:", out2)


# ---------------------------------------------------------------------------
# Pandoc + python-docx Blinded Manuscript Pipeline (Native Word OMML)
# ---------------------------------------------------------------------------

def prepare_blinded_markdown(md_path: str) -> str:
    """Create a strictly blinded, Pandoc-clean markdown string from manuscript_ecg_master_studio_v5.md (READ-ONLY)."""
    with open(md_path, "r", encoding="utf-8") as f:
        raw = f.read()

    # 1. Strip author / affiliation / ORCID / email block between title line and '## Abstract'
    m_abs = re.search(r"(?m)^## Abstract\s*$", raw)
    assert m_abs, "Could not locate '## Abstract' in manuscript markdown"
    title_line = f"# {TITLE}\n\n"
    body = raw[m_abs.start():]

    # 2. Bold the 4 structured abstract headings cleanly (with guaranteed trailing space)
    for lbl in ["Background and Objective:", "Methods:", "Results:", "Conclusion:"]:
        body = re.sub(
            rf"(?m)^{re.escape(lbl)}\s+",
            f"**{lbl}** ",
            body,
            count=1,
        )

    # 3. Replace personal '## Declarations' block with a concise, anonymized Data Availability & Ethics note
    #    followed directly by Elsevier's required anonymized Generative AI disclosure before '## References'
    #    (Personal declarations — Funding, Competing Interests, CRediT — live exclusively on 01_Title_Page.docx)
    decl_pat = re.compile(r"(?m)^## Declarations\s*\n.*?(?=^## References\s*$)", re.DOTALL)
    assert decl_pat.search(body), "Could not locate '## Declarations' .. '## References' block"
    anonymized_note = (
        "## Data Availability and Ethics Statement\n\n"
        f"**Data and Code Availability:** {DATA_AVAILABILITY_STATEMENT}\n\n"
        f"**Ethics Approval and Consent to Participate:** {ETHICS_STATEMENT}\n\n"
        f"## {AI_DISCLOSURE_HEADING}\n\n"
        f"{AI_DISCLOSURE_STATEMENT}\n\n"
    )
    body = decl_pat.sub(anonymized_note, body, count=1)

    # 4. Remove standalone horizontal rules '---' so Word doesn't insert stray divider borders
    body = re.sub(r"(?m)^---\s*$", "", body)

    # 5. Guard against Pandoc tex_math_dollars closing-$ before digit edge cases
    body = re.sub(r"(\d+(?:\.\d+)?)\$-\$(?=\d)", r"\1−", body)
    body = re.sub(r"(\d+)\$\\times\$(\d+)", r"$\1 \\times \2$", body)

    blinded_md = title_line + body

    # Safety check: ensure ZERO author-identifying strings survived into blinded markdown
    for forbidden in ["Mostafa", "Beni-Suef", "bsunu.edu.eg", "@bsnu", "edu.eg", ORCID]:
        assert forbidden.lower() not in blinded_md.lower(), f"Blinding leak detected in markdown: {forbidden}"

    return blinded_md


def set_cell_shading(cell, fill_hex: str):
    tcPr = cell._tc.get_or_add_tcPr()
    for old in tcPr.findall(qn("w:shd")):
        tcPr.remove(old)
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top=42, bottom=42, left=50, right=50):
    tcPr = cell._tc.get_or_add_tcPr()
    for old in tcPr.findall(qn("w:tcMar")):
        tcPr.remove(old)
    tcMar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'<w:top w:w="{top}" w:type="dxa"/>'
        f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'<w:left w:w="{left}" w:type="dxa"/>'
        f'<w:right w:w="{right}" w:type="dxa"/>'
        f'</w:tcMar>'
    )
    tcPr.append(tcMar)


def set_table_borders(table, border_color="CBD5E1", outer_color="112244"):
    tblPr = table._tbl.tblPr
    for old in tblPr.findall(qn("w:tblBorders")):
        tblPr.remove(old)
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="10" w:space="0" w:color="{outer_color}"/>'
        f'<w:bottom w:val="single" w:sz="10" w:space="0" w:color="{outer_color}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'<w:left w:val="none"/>'
        f'<w:right w:val="none"/>'
        f'<w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def set_row_repeat_header(row):
    trPr = row._tr.get_or_add_trPr()
    if trPr.find(qn("w:tblHeader")) is None:
        trPr.append(OxmlElement("w:tblHeader"))


def set_row_cant_split(row):
    trPr = row._tr.get_or_add_trPr()
    if trPr.find(qn("w:cantSplit")) is None:
        trPr.append(OxmlElement("w:cantSplit"))


def set_table_width(table, total_width_inches: float):
    tblPr = table._tbl.tblPr
    for old in tblPr.findall(qn("w:tblW")):
        tblPr.remove(old)
    w_dxa = int(total_width_inches * 1440)
    tblPr.append(parse_xml(f'<w:tblW {nsdecls("w")} w:w="{w_dxa}" w:type="dxa"/>'))
    for old in tblPr.findall(qn("w:tblLayout")):
        tblPr.remove(old)
    tblPr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="autofit"/>'))


def scale_table_cell_omml_font(cell, size_pt: float):
    """Set font size on <m:r> runs ONLY inside table cells so table OMML matches cell typography cleanly."""
    half_pts = str(int(round(size_pt * 2)))
    for mr in cell._tc.findall(".//" + qn("m:r")):
        rPr = mr.find(qn("w:rPr"))
        if rPr is None:
            rPr = OxmlElement("w:rPr")
            mr.insert(0, rPr)
        for tag in ("w:sz", "w:szCs"):
            el = rPr.find(qn(tag))
            if el is None:
                el = OxmlElement(tag)
                rPr.append(el)
            el.set(qn("w:val"), half_pts)


def style_pandoc_manuscript_docx(docx_path: str):
    """Post-process Pandoc-generated docx ONLY for academic typography, NEVER touching OMML text or spaces."""
    d = docx.Document(docx_path)

    for sec in d.sections:
        sec.top_margin = Inches(1.0)
        sec.bottom_margin = Inches(1.0)
        sec.left_margin = Inches(1.0)
        sec.right_margin = Inches(1.0)
        add_page_number_footer(sec)

    for st_name in ["Normal", "Body Text", "First Paragraph", "Compact", "List Paragraph"]:
        if st_name in d.styles:
            st = d.styles[st_name]
            if hasattr(st, "font") and st.font is not None:
                st.font.name = "Times New Roman"
                st.font.size = Pt(12)
                st.font.color.rgb = DARK
            if hasattr(st, "paragraph_format") and st.paragraph_format is not None:
                st.paragraph_format.line_spacing = 1.5
                st.paragraph_format.space_after = Pt(6)
                st.paragraph_format.space_before = Pt(0)

    heading_specs = {
        "Heading 1": (14.5, True, False, 0, 12, WD_ALIGN_PARAGRAPH.CENTER),
        "Heading 2": (13.5, True, False, 14, 5, WD_ALIGN_PARAGRAPH.LEFT),
        "Heading 3": (12.5, True, False, 10, 4, WD_ALIGN_PARAGRAPH.LEFT),
        "Heading 4": (11.5, True, False, 10, 4, WD_ALIGN_PARAGRAPH.LEFT),
    }
    for hname, (sz, bld, itl, sb, sa, _align) in heading_specs.items():
        if hname in d.styles:
            st = d.styles[hname]
            st.font.name = "Times New Roman"
            st.font.size = Pt(sz)
            st.font.bold = bld
            st.font.italic = itl
            st.font.color.rgb = NAVY
            st.paragraph_format.space_before = Pt(sb)
            st.paragraph_format.space_after = Pt(sa)
            st.paragraph_format.line_spacing = 1.25
            st.paragraph_format.keep_with_next = True

    for p in d.paragraphs:
        st_name = p.style.name if p.style else "Normal"
        has_display_math = p._p.find(qn("m:oMathPara")) is not None
        if st_name in heading_specs:
            sz, bld, itl, sb, sa, align = heading_specs[st_name]
            p.alignment = align
            p.paragraph_format.space_before = Pt(sb)
            p.paragraph_format.space_after = Pt(sa)
            p.paragraph_format.line_spacing = 1.25
            p.paragraph_format.keep_with_next = True
            if st_name == "Heading 4" and p.text.strip().startswith("Table 1."):
                p.paragraph_format.page_break_before = True
            for r in p.runs:
                set_run_font_tnr(r, size_pt=sz, color_rgb=NAVY, bold=bld, italic=itl)
        elif has_display_math:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.line_spacing = 1.15
            for r in p.runs:
                set_run_font_tnr(r, size_pt=12, color_rgb=DARK)
        else:
            p.paragraph_format.line_spacing = 1.5
            p.paragraph_format.space_after = Pt(6 if st_name != "Compact" else 3.5)
            for r in p.runs:
                set_run_font_tnr(r, size_pt=12, color_rgb=DARK)

    # Academic styling for all tables (Table 1, Table 2, Table 3)
    for tbl in d.tables:
        nrows = len(tbl.rows)
        ncols = len(tbl.columns)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        set_table_borders(tbl)
        set_table_width(tbl, 6.5)

        if ncols >= 11:
            hdr_sz, body_sz, pad_lr = 7.6, 7.3, 32
        elif ncols >= 8:
            hdr_sz, body_sz, pad_lr = 8.4, 8.1, 45
        else:
            hdr_sz, body_sz, pad_lr = 9.5, 9.2, 65

        keep_whole_table = nrows <= 10

        for ri, row in enumerate(tbl.rows):
            set_row_cant_split(row)
            if ri == 0 and not keep_whole_table:
                set_row_repeat_header(row)
            for cell in row.cells:
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                set_cell_margins(cell, top=38, bottom=38, left=pad_lr, right=pad_lr)
                if ri == 0:
                    set_cell_shading(cell, "E8EEF5")
                elif ri % 2 == 0:
                    set_cell_shading(cell, "F8FAFC")
                scale_table_cell_omml_font(cell, hdr_sz if ri == 0 else body_sz)
                for p in cell.paragraphs:
                    p.paragraph_format.line_spacing = 1.1
                    p.paragraph_format.space_before = Pt(0)
                    p.paragraph_format.space_after = Pt(0)
                    if keep_whole_table and ri < nrows - 1:
                        p.paragraph_format.keep_with_next = True
                    for r in p.runs:
                        if ri == 0:
                            set_run_font_tnr(r, size_pt=hdr_sz, color_rgb=NAVY, bold=True)
                        else:
                            set_run_font_tnr(r, size_pt=body_sz, color_rgb=DARK)

    d.save(docx_path)


def fix_pandoc_ordered_list_numbering(docx_path: str):
    """Give each ordered <w:num> its own dedicated cloned <w:abstractNum> and strip <w:lvlOverride>.

    Pandoc 3.9 shares a single <w:abstractNum> (e.g. abstractNumId='99411') across all ordered lists
    with <w:lvlOverride><w:startOverride w:val='1'/></w:lvlOverride>, which triggers a Word 16.0
    numbering reset bug (e.g. '1., 2., 1.' instead of '1., 2., 3.'). Cloning a dedicated abstractNum
    per ordered <w:num> with small unique IDs (10, 11, ...) and unique <w:nsid> fixes this cleanly.
    """
    W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    W = f"{{{W_NS}}}"

    with zipfile.ZipFile(docx_path, "r") as zin:
        if "word/numbering.xml" not in zin.namelist():
            return
        num_xml_bytes = zin.read("word/numbering.xml")
        all_items = [(info, zin.read(info.filename)) for info in zin.infolist()]

    root = etree.fromstring(num_xml_bytes)
    abstract_map = {
        el.get(W + "abstractNumId"): el for el in root.findall(W + "abstractNum")
    }

    # Identify all <w:num> referencing a shared ordered abstractNum (or carrying lvlOverride)
    nums = root.findall(W + "num")
    next_id = 10
    used_ids = set(abstract_map.keys())
    cloned_sources = set()

    first_num_idx = root.index(nums[0]) if nums else len(root)
    inserted_count = 0

    for num_el in nums:
        aid_el = num_el.find(W + "abstractNumId")
        if aid_el is None:
            continue
        src_aid = aid_el.get(W + "val")
        overrides = num_el.findall(W + "lvlOverride")
        if not overrides and src_aid != "99411":
            continue
        src_abs = abstract_map.get(src_aid)
        if src_abs is None:
            continue

        while str(next_id) in used_ids:
            next_id += 1
        new_aid = str(next_id)
        used_ids.add(new_aid)

        clone = copy.deepcopy(src_abs)
        clone.set(W + "abstractNumId", new_aid)
        nsid_el = clone.find(W + "nsid")
        if nsid_el is None:
            nsid_el = etree.Element(W + "nsid")
            clone.insert(0, nsid_el)
        nsid_el.set(W + "val", f"1A2B{next_id:04X}")

        # Ensure every level starts at 1
        for lvl in clone.findall(W + "lvl"):
            start_el = lvl.find(W + "start")
            if start_el is not None:
                start_el.set(W + "val", "1")

        # Insert all abstractNum elements strictly BEFORE the first <w:num>
        root.insert(first_num_idx + inserted_count, clone)
        inserted_count += 1

        aid_el.set(W + "val", new_aid)
        for ov in overrides:
            num_el.remove(ov)
        cloned_sources.add(src_aid)

    # Remove orphaned shared abstractNum(s) no longer referenced by any <w:num>
    still_used = {
        n.find(W + "abstractNumId").get(W + "val")
        for n in root.findall(W + "num")
        if n.find(W + "abstractNumId") is not None
    }
    for src_aid in cloned_sources:
        if src_aid not in still_used and src_aid in abstract_map:
            root.remove(abstract_map[src_aid])

    patched_xml = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)

    tmp_zip = docx_path + ".tmp"
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for info, data in all_items:
            if info.filename == "word/numbering.xml":
                zout.writestr(info, patched_xml)
            else:
                zout.writestr(info, data)
    os.replace(tmp_zip, docx_path)


def build_blinded_manuscript():
    md_path = os.path.join(PAPER_DIR, "manuscript_ecg_master_studio_v5.md")
    blinded_md = prepare_blinded_markdown(md_path)
    out_docx = os.path.join(PACK_DIR, "02_Manuscript_Blinded.docx")

    with tempfile.NamedTemporaryFile("w", suffix=".md", encoding="utf-8", delete=False) as tf:
        tf.write(blinded_md)
        tmp_md_path = tf.name

    try:
        res = subprocess.run(
            [
                pypandoc.get_pandoc_path(),
                tmp_md_path,
                "-f",
                "markdown+tex_math_dollars+pipe_tables",
                "-t",
                "docx",
                "-o",
                out_docx,
                "--standalone",
                "--verbose",
            ],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"Pandoc conversion failed ({res.returncode}): {res.stderr}")
        bad_msgs = [
            ln
            for ln in res.stderr.splitlines()
            if any(k in ln.upper() for k in ["WARN", "ERROR", "NOT RENDERING", "COULD NOT"])
        ]
        if bad_msgs:
            raise RuntimeError("Pandoc emitted conversion warnings/errors:\n" + "\n".join(bad_msgs))
    finally:
        if os.path.exists(tmp_md_path):
            os.remove(tmp_md_path)

    style_pandoc_manuscript_docx(out_docx)
    fix_pandoc_ordered_list_numbering(out_docx)

    with zipfile.ZipFile(out_docx) as z:
        xml_text = z.read("word/document.xml").decode("utf-8")
        num_text = z.read("word/numbering.xml").decode("utf-8")
    omath = len(re.findall(r"<m:oMath\b", xml_text))
    omathpara = len(re.findall(r"<m:oMathPara\b", xml_text))
    assert omath >= 300 and omathpara >= 10, f"Unexpected OMML counts: oMath={omath}, oMathPara={omathpara}"
    assert "lvlOverride" not in num_text and 'abstractNumId="99411"' not in num_text, "Ordered list numbering patch failed!"
    print(f"Saved: {out_docx} (Native Word OMML: {omath} <m:oMath>, {omathpara} <m:oMathPara>; dedicated ordered abstractNums; 0 Pandoc warnings)")


def build_github_readme():
    readme = f"""# ECG Master Studio v5.0 — PTB-XL Validation & Reproducibility Suite

{ZENODO_BADGE_MD}

Official reproducibility repository ([GitHub]({GITHUB_REPO_URL}) | Permanent Zenodo Archive: [`{ZENODO_DOI}`]({ZENODO_DOI_URL})) for the study:

> **{TITLE}**  
> {AUTHOR_NAME} ({AFFILIATION}) — ORCID: [`{ORCID}`](https://orcid.org/{ORCID})

## Overview
This repository reproduces all experiments, stepwise ablation tables (`v4.1` -> `v4.2` -> `v5.0`), statistical tests, exact Fold-10 leave-one-patient-out (LOPO) real-human inter-patient ceilings, live 30-DOI audit, 6 main publication figures, Supplementary Figure S1, and the complete 72-case / 864-lead visual verification atlas.

### Key Verified Results (Strictly Unseen PTB-XL v1.0.3 Fold 10, Zero Patient Overlap)
- **Dataset & Leakage-Free Split (PTB-XL v1.0.3, [`{PTBXL_DOI}`]({PTBXL_DOI_URL})):**
  - Development / Calibration (Folds 1–8): `17,418` ECGs (`15,023` unique patients); `12,319` unique matched records (`10,887` unique patients; `14,657` eligible multi-label instances).
  - Unseen Hold-Out Test (Fold 10): `2,198` total ECGs (`1,904` unique patients; zero patient overlap with Folds 1–8); **`1,500` unique matched ECG records from `1,330` unique patients**, representing **`1,780` multi-label condition-record instances** across 35 clinical pathologies (`212` records, or `14.13%`, appear in >=2 cohorts).
- **Physics Invariance (All 72 Presets):** Max Einthoven $|V_{{\\mathrm{{II}}}} - (V_{{\\mathrm{{I}}}} + V_{{\\mathrm{{III}}}})| = 1.00 \\times 10^{{-6}}\\text{{ mV}}$; Max Goldberger $|V_{{\\mathrm{{aVR}}}} + V_{{\\mathrm{{aVL}}}} + V_{{\\mathrm{{aVF}}}}| = 1.00 \\times 10^{{-6}}\\text{{ mV}}$.
- **35-Condition Hold-Out Ablation:** Mean 12-lead Pearson $r$ rose from `0.576` (`v4.1`) and `0.635` (`v4.2`) to **`0.879`** (`median 0.912`; 34/35 improved, Wilcoxon $p = 7.28 \\times 10^{{-10}}$); RMSE fell **63.6%** (`0.170` -> `0.062 mV`, $p = 5.82 \\times 10^{{-11}}$).
- **20 Well-Powered Cohorts ($n \\ge 15$):** Mean $r = 0.948$ (`median 0.955`; RMSE `0.042 mV`).
- **Exact Fold-10 LOPO Real-Human Ceiling:** Evaluated strictly on unseen Fold 10 across all `32/35` cohorts with $n \\ge 5$ (`1,499` unique matched ECGs across the 32 cohorts); `v5.0` exceeds the real-human LOPO inter-patient median on **`32/32`** cohorts (human LOPO range `0.383–0.810` under ±36 ms alignment; `0.311–0.787` under zero-lag).
- **AFib Irregularity (Fold 10, $n = 152$ recordings / `130` patients):** Multi-rate sweep normalized RR KS $D$ fell **61.6%** (`0.140` -> `0.054`); sweep CV `19.43%` vs. clinical `19.63%` (Mann–Whitney $p = 0.511$); default-rate normalized KS $D = 0.026$ ($p = 0.301$).

## Requirements
- Windows / .NET Framework 4.x (`csc.exe`) or .NET SDK (to compile `exporter/EcgResearchExporter.cs` with `EcgMathEngine.cs`, `EcgVcgProfiles.cs`, `EcgModels.cs`)
- Python 3.12+ with packages listed in `requirements.txt` (`wfdb`, `neurokit2`, `numpy`, `pandas`, `scipy`, `matplotlib`, `python-docx`, `pypandoc-binary`)
- **PTB-XL v1.0.3** downloaded from PhysioNet (`{PTBXL_DOI_URL}`) into `data/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/`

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
- **72-Case / 864-Lead Verification Atlas (GitHub Release `v5.0.0` & Zenodo):** To keep the git repository lightweight (~7 MB), the complete 72-case / 864-lead visual verification atlas (`ECG_Master_Studio_v5_72Cases_864Leads_Atlas.zip`, 937 files: `manifest_72_cases.csv`, 72 twelve-lead plates, and 864 per-lead comparison PNGs) is distributed via the [GitHub Release `v5.0.0`]({GITHUB_REPO_URL}/releases/tag/v5.0.0) assets and permanently archived on Zenodo ([`{ZENODO_DOI}`]({ZENODO_DOI_URL})) rather than tracked directly in git.

## License & Citation
Released under the **MIT License** (see `LICENSE`). Please cite this archive (Zenodo DOI: [`{ZENODO_DOI}`]({ZENODO_DOI_URL})), the associated manuscript, and PTB-XL v1.0.3 (Wagner et al., *Scientific Data*, 2020; `{PTBXL_DOI_URL}`) when using these validation scripts or Kors-VCG parameters. Machine-readable citation metadata is provided in `CITATION.cff` and full BibTeX references are provided in `references.bib`.
"""
    out = os.path.join(PACK_DIR, "README_GitHub_Reproducibility.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write(readme)
    print("Saved:", out)


def sync_file(src: str, dst: str):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
    assert sha256_file(src) == sha256_file(dst), f"SHA-256 mismatch after copy: {src} -> {dst}"


def refresh_upload_folders():
    # 1. Journal of Electrocardiology Upload Folder
    os.makedirs(os.path.join(UPLOAD_JOURNAL_DIR, "figures_png"), exist_ok=True)
    journal_map = [
        (os.path.join(PACK_DIR, "04_Cover_Letter_J_Electrocardiol.docx"),
         os.path.join(UPLOAD_JOURNAL_DIR, "01_Cover_Letter_J_Electrocardiol.docx")),
        (os.path.join(PACK_DIR, "01_Title_Page.docx"),
         os.path.join(UPLOAD_JOURNAL_DIR, "02_Title_Page.docx")),
        (os.path.join(PACK_DIR, "03_Highlights.docx"),
         os.path.join(UPLOAD_JOURNAL_DIR, "03_Highlights.docx")),
        (os.path.join(PACK_DIR, "02_Manuscript_Blinded.docx"),
         os.path.join(UPLOAD_JOURNAL_DIR, "04_Manuscript_Blinded.docx")),
        (os.path.join(MAIN_FIG_DIR, "fig1_study_design_and_coverage.pdf"),
         os.path.join(UPLOAD_JOURNAL_DIR, "Figure_1.pdf")),
        (os.path.join(MAIN_FIG_DIR, "fig2_afib_rr_and_poincare.pdf"),
         os.path.join(UPLOAD_JOURNAL_DIR, "Figure_2.pdf")),
        (os.path.join(MAIN_FIG_DIR, "fig3_precordial_rs_ablation.pdf"),
         os.path.join(UPLOAD_JOURNAL_DIR, "Figure_3.pdf")),
        (os.path.join(MAIN_FIG_DIR, "fig4_all35_ablation_progression.pdf"),
         os.path.join(UPLOAD_JOURNAL_DIR, "Figure_4.pdf")),
        (os.path.join(MAIN_FIG_DIR, "fig5_kors_torso_matrix_and_domains.pdf"),
         os.path.join(UPLOAD_JOURNAL_DIR, "Figure_5.pdf")),
        (os.path.join(MAIN_FIG_DIR, "fig6_multi_pathology_showcase.pdf"),
         os.path.join(UPLOAD_JOURNAL_DIR, "Figure_6.pdf")),
        (os.path.join(MAIN_FIG_DIR, "figS1_v41_vs_v42_ablation_curves.pdf"),
         os.path.join(UPLOAD_JOURNAL_DIR, "Supplementary_Fig_S1_v41_vs_v42.pdf")),
        (os.path.join(ALL72_DIR, "manifest_72_cases.csv"),
         os.path.join(UPLOAD_JOURNAL_DIR, "Supplementary_Table_S1_72_Cases_Manifest.csv")),
        (os.path.join(MAIN_FIG_DIR, "fig1_study_design_and_coverage.png"),
         os.path.join(UPLOAD_JOURNAL_DIR, "figures_png", "Figure_1.png")),
        (os.path.join(MAIN_FIG_DIR, "fig2_afib_rr_and_poincare.png"),
         os.path.join(UPLOAD_JOURNAL_DIR, "figures_png", "Figure_2.png")),
        (os.path.join(MAIN_FIG_DIR, "fig3_precordial_rs_ablation.png"),
         os.path.join(UPLOAD_JOURNAL_DIR, "figures_png", "Figure_3.png")),
        (os.path.join(MAIN_FIG_DIR, "fig4_all35_ablation_progression.png"),
         os.path.join(UPLOAD_JOURNAL_DIR, "figures_png", "Figure_4.png")),
        (os.path.join(MAIN_FIG_DIR, "fig5_kors_torso_matrix_and_domains.png"),
         os.path.join(UPLOAD_JOURNAL_DIR, "figures_png", "Figure_5.png")),
        (os.path.join(MAIN_FIG_DIR, "fig6_multi_pathology_showcase.png"),
         os.path.join(UPLOAD_JOURNAL_DIR, "figures_png", "Figure_6.png")),
        (os.path.join(MAIN_FIG_DIR, "figS1_v41_vs_v42_ablation_curves.png"),
         os.path.join(UPLOAD_JOURNAL_DIR, "figures_png", "Supplementary_Fig_S1_v41_vs_v42.png")),
    ]
    for src, dst in journal_map:
        sync_file(src, dst)
    print(f"Refreshed Journal Upload Folder ({len(journal_map)} files SHA-256 verified): {UPLOAD_JOURNAL_DIR}")

    # 2. GitHub Reproducibility Upload Folder
    os.makedirs(os.path.join(UPLOAD_GITHUB_DIR, "scripts"), exist_ok=True)
    os.makedirs(os.path.join(UPLOAD_GITHUB_DIR, "results", "main_figures"), exist_ok=True)

    sync_file(
        os.path.join(PACK_DIR, "README_GitHub_Reproducibility.md"),
        os.path.join(UPLOAD_GITHUB_DIR, "README.md"),
    )
    sync_file(
        os.path.join(PAPER_DIR, "references.bib"),
        os.path.join(UPLOAD_GITHUB_DIR, "references.bib"),
    )

    req_path = os.path.join(UPLOAD_GITHUB_DIR, "requirements.txt")
    with open(req_path, "w", encoding="utf-8") as f:
        f.write(
            "wfdb>=4.1.0\n"
            "neurokit2>=0.2.7\n"
            "numpy>=1.26.0\n"
            "pandas>=2.1.0\n"
            "scipy>=1.11.0\n"
            "matplotlib>=3.8.0\n"
            "python-docx>=1.1.0\n"
            "pypandoc-binary>=1.13.0\n"
        )

    lic_path = os.path.join(UPLOAD_GITHUB_DIR, "LICENSE")
    with open(lic_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(MIT_LICENSE)

    # Sync numbered Python scripts (01..15) WITHOUT clobbering already-sanitized portable scripts.
    # Never touch .git/, .gitignore, or CITATION.cff in UPLOAD_GITHUB_DIR.
    home_user = os.path.basename(os.path.expanduser("~"))
    _private_re = re.compile(
        r"(?:[A-Za-z]:[\\/]" + "Us" + "ers[\\/]" + r"|\." + "gem" + "ini"
        + (r"|" + re.escape(home_user) if home_user and len(home_user) >= 4 else "")
        + r")",
        re.IGNORECASE,
    )

    def _has_private_paths(path: str) -> bool:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return bool(_private_re.search(fh.read()))

    py_scripts = sorted(glob.glob(os.path.join(BASE_DIR, "[0-9][0-9]*.py")))
    synced_scripts = 0
    preserved_scripts = 0
    for sc in py_scripts:
        dst_sc = os.path.join(UPLOAD_GITHUB_DIR, "scripts", os.path.basename(sc))
        if not _has_private_paths(sc):
            sync_file(sc, dst_sc)
            synced_scripts += 1
        elif os.path.isfile(dst_sc) and not _has_private_paths(dst_sc):
            preserved_scripts += 1
        else:
            raise RuntimeError(
                f"Refusing to copy unsanitized script with local machine paths into GitHub folder: {sc}"
            )

    # Sync results & audit JSONs/CSVs
    github_results = [
        (os.path.join(BASE_DIR, "outputs", "paper_figures_v50", "final_v50_holdout_f10.json"),
         os.path.join(UPLOAD_GITHUB_DIR, "results", "final_v50_holdout_f10.json")),
        (os.path.join(MAIN_FIG_DIR, "table1_all35_ablation_f10.csv"),
         os.path.join(UPLOAD_GITHUB_DIR, "results", "table1_all35_ablation_f10.csv")),
        (os.path.join(ALL72_DIR, "manifest_72_cases.csv"),
         os.path.join(UPLOAD_GITHUB_DIR, "results", "manifest_72_cases.csv")),
        (os.path.join(V50_RES_DIR, "v50_f10_loo_human_ceiling.json"),
         os.path.join(UPLOAD_GITHUB_DIR, "results", "v50_f10_loo_human_ceiling.json")),
        (os.path.join(V50_RES_DIR, "committee_stats_and_doi_audit.json"),
         os.path.join(UPLOAD_GITHUB_DIR, "results", "committee_stats_and_doi_audit.json")),
    ]
    for src, dst in github_results:
        sync_file(src, dst)

    # Sync all 7 main figures PNGs
    for png in sorted(glob.glob(os.path.join(MAIN_FIG_DIR, "fig*.png"))):
        sync_file(png, os.path.join(UPLOAD_GITHUB_DIR, "results", "main_figures", os.path.basename(png)))

    # Sync exporter & snapshots
    exp_src = os.path.join(BASE_DIR, "exporter", "EcgResearchExporter.cs")
    if os.path.exists(exp_src):
        sync_file(exp_src, os.path.join(UPLOAD_GITHUB_DIR, "exporter", "EcgResearchExporter.cs"))
    for snap_ver in ["v4.1_original", "v4.2_calibrated", "v5.0_kors_vcg"]:
        src_dir = os.path.join(BASE_DIR, "snapshots", snap_ver)
        dst_dir = os.path.join(UPLOAD_GITHUB_DIR, "snapshots", snap_ver)
        if os.path.isdir(src_dir):
            for fn in os.listdir(src_dir):
                s_f = os.path.join(src_dir, fn)
                if os.path.isfile(s_f):
                    sync_file(s_f, os.path.join(dst_dir, fn))

    # Privacy guard: guarantee 0 local-machine path leaks across the entire GitHub folder (excluding .git)
    leaks = []
    for root_dir, dir_names, file_names in os.walk(UPLOAD_GITHUB_DIR):
        dir_names[:] = [dn for dn in dir_names if dn != ".git"]
        for fn in file_names:
            fp = os.path.join(root_dir, fn)
            with open(fp, "rb") as fh:
                raw_bytes = fh.read()
            if b"\x00" in raw_bytes[:1024]:
                continue
            txt = raw_bytes.decode("utf-8", errors="replace")
            m = _private_re.search(txt)
            if m:
                leaks.append((os.path.relpath(fp, UPLOAD_GITHUB_DIR), m.group(0)))
    assert not leaks, f"Local path privacy leak in GitHub upload folder: {leaks}"

    print(
        f"Refreshed GitHub Reproducibility Folder ({synced_scripts} synced + {preserved_scripts} preserved sanitized scripts, "
        f"0 privacy leaks): {UPLOAD_GITHUB_DIR}"
    )


def run_self_audit():
    """Programmatic deep XML and text audit matching every adversarial peer-review check."""
    print("\n=== RUNNING DEEP PROGRAMMATIC SELF-AUDIT ===")
    docx_files = [
        "01_Title_Page.docx",
        "02_Manuscript_Blinded.docx",
        "03_Highlights.docx",
        "04_Cover_Letter_J_Electrocardiol.docx",
        "05_Backup_Cover_Letters_and_IOP_Abstract.docx",
    ]
    bad_latex = [
        r"\top", r"\left", r"\right", r"\infty", r"\begin", r"\mathbb",
        r"\tfrac", r"\boldsymbol", r"\mathcal", r"\%", r"\mathrm", "$$",
        "^->p", "^→p", "<=ft", "≤ft", "∈fty",
    ]
    bad_placeholders = ["[GitHub", "[Author", "[Affiliation", "[Email", "[TBD", "[TODO"]
    bad_glued = ["ofECG", "spans72", "theDual", "Sincerely,Mostafa", "Author:Mostafa", "10.13026/6sec-a640"]

    for fn in docx_files:
        path = os.path.join(PACK_DIR, fn)
        with zipfile.ZipFile(path) as z:
            xml_text = z.read("word/document.xml").decode("utf-8")

        # Strip OMML blocks before checking raw LaTeX in normal Word text <w:t>
        xml_no_omml = re.sub(r"<m:oMathPara>.*?</m:oMathPara>", " ", xml_text, flags=re.DOTALL)
        xml_no_omml = re.sub(r"<m:oMath>.*?</m:oMath>", " ", xml_no_omml, flags=re.DOTALL)
        d = docx.Document(path)
        all_paras = [p.text for p in d.paragraphs]
        all_cells = [c.text for t in d.tables for row in t.rows for c in row.cells]
        full_text = "\n".join(all_paras + all_cells)

        for tok in bad_latex:
            assert tok not in full_text, f"[{fn}] Raw/corrupted LaTeX token found: {tok!r}"
        for ph in bad_placeholders:
            assert ph.lower() not in full_text.lower(), f"[{fn}] Unfilled placeholder found: {ph!r}"
        for gl in bad_glued:
            assert gl not in full_text, f"[{fn}] Glued/deprecated string found: {gl!r}"

        # Check colon immediately followed by letter outside URLs/DOIs/ratios/times
        # Exclude https:, http:, doi:, orcid:, etc.
        colon_hits = re.findall(r"(?<![A-Za-z0-9])([A-Za-z]+):([A-Za-z]+)", full_text)
        colon_bad = [
            f"{a}:{b}"
            for a, b in colon_hits
            if a.lower() not in ("http", "https", "doi", "mailto")
        ]
        assert not colon_bad, f"[{fn}] Missing space after colon: {colon_bad[:10]}"

        if fn == "02_Manuscript_Blinded.docx":
            omath = len(re.findall(r"<m:oMath\b", xml_text))
            omathpara = len(re.findall(r"<m:oMathPara\b", xml_text))
            assert omath >= 300 and omathpara >= 10, f"OMML missing: {omath}, {omathpara}"
            assert ZENODO_DOI in full_text and GITHUB_REPO_URL in full_text, f"[{fn}] Missing Zenodo DOI or GitHub URL"
            assert PTBXL_DOI in full_text, f"[{fn}] Missing PTB-XL DOI"
            assert AI_DISCLOSURE_HEADING in full_text and AI_DISCLOSURE_STATEMENT in full_text, (
                f"[{fn}] Missing Elsevier Generative AI disclosure section"
            )
            non_empty_paras = [p.strip() for p in all_paras if p.strip()]
            ai_idx = non_empty_paras.index(AI_DISCLOSURE_HEADING)
            ref_idx = non_empty_paras.index("References")
            assert ref_idx == ai_idx + 2 and non_empty_paras[ai_idx + 1] == AI_DISCLOSURE_STATEMENT, (
                f"[{fn}] AI disclosure is not directly before References: ai_idx={ai_idx}, ref_idx={ref_idx}"
            )
            for ident in ["Mostafa", "Beni-Suef", "bsunu.edu.eg", "@bsnu", "edu.eg", ORCID]:
                assert ident.lower() not in full_text.lower(), f"[{fn}] Blinding violation: {ident}"
            for local_fn in [".py", ".csv", ".json", "outputs/", "fig1_study_design", "EcgMathEngine", "EcgVcgProfiles", "cases_db"]:
                assert local_fn not in full_text, f"[{fn}] Local filename/path leaked: {local_fn}"
            assert "$" not in full_text, f"[{fn}] Stray '$' found in Word text!"
            print(f"  [PASS] {fn}: {omath} <m:oMath>, {omathpara} <m:oMathPara>, AI disclosure directly before References, Zenodo+GitHub cited, blinded=100%, 0 LaTeX/filename/placeholder leaks")

        elif fn in ("04_Cover_Letter_J_Electrocardiol.docx", "05_Backup_Cover_Letters_and_IOP_Abstract.docx"):
            we_hits = re.findall(r"\b(we|our|ours|us)\b", full_text, flags=re.IGNORECASE)
            assert not we_hits, f"[{fn}] Non-sole-author pronouns found: {we_hits}"
            assert PTBXL_DOI in full_text, f"[{fn}] Missing verified PTB-XL DOI {PTBXL_DOI}"
            assert ZENODO_DOI in full_text and GITHUB_REPO_URL in full_text, f"[{fn}] Missing Zenodo DOI or GitHub URL"
            assert "1,500 unique" in full_text and "1,780 multi-label" in full_text, f"[{fn}] Missing unified Fold-10 counts"
            print(f"  [PASS] {fn}: 0 we/our/us pronouns, PTB-XL+Zenodo+GitHub verified, clean paragraphs & spacing")

        elif fn == "01_Title_Page.docx":
            assert PTBXL_DOI in full_text
            assert ZENODO_DOI in full_text and GITHUB_REPO_URL in full_text
            assert "developer of ECG Master Studio" in full_text
            assert "Google Antigravity (Gemini)" in full_text
            assert AI_DISCLOSURE_HEADING in full_text and AI_DISCLOSURE_STATEMENT in full_text
            print(f"  [PASS] {fn}: PTB-XL+Zenodo+GitHub, Competing Interests & matched Elsevier AI disclosure verified")

        elif fn == "03_Highlights.docx":
            bullets = [p.text for p in d.paragraphs if p.style.name == "List Bullet"]
            assert len(bullets) == 5 and all(len(b) <= 85 for b in bullets)
            print(f"  [PASS] {fn}: {len(bullets)} bullets, max={max(len(b) for b in bullets)} chars (<= 85)")

    print("=== ALL SELF-AUDIT CHECKS PASSED 100% ===\n")


if __name__ == "__main__":
    md_src = os.path.join(PAPER_DIR, "manuscript_ecg_master_studio_v5.md")
    w_main = extract_manuscript_abstract_word_count(md_src)
    assert w_main <= 250, f"Main abstract exceeds 250 words: {w_main}"
    print(f"Verified Manuscript Abstract word count (Pandoc plain): {w_main} words (<= 250)")

    build_title_page(w_main)
    build_highlights()
    build_cover_letters()
    build_blinded_manuscript()
    build_github_readme()
    refresh_upload_folders()
    run_self_audit()
    print("ALL SUBMISSION PACK DELIVERABLES BUILT & VERIFIED IN:", PACK_DIR)
