"""Build all 4 Reviewer Response & Plan-vs-Done .docx files using genuine python-docx."""
import os
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


def set_cell_shading(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill_hex)
    tcPr.append(shd)


def set_cell_margins(cell, top=80, bottom=80, left=110, right=110):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in [("top", top), ("left", left), ("bottom", bottom), ("right", right)]:
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_para_shading_and_border(para, fill_hex=None, left_border_hex=None):
    pPr = para._p.get_or_add_pPr()
    if left_border_hex:
        pBdr = OxmlElement("w:pBdr")
        left = OxmlElement("w:left")
        left.set(qn("w:val"), "single")
        left.set(qn("w:sz"), "18")
        left.set(qn("w:space"), "8")
        left.set(qn("w:color"), left_border_hex)
        pBdr.append(left)
        pPr.append(pBdr)
    if fill_hex:
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"), fill_hex)
        pPr.append(shd)


def set_heading_bottom_border(para, color_hex="1F3864"):
    pPr = para._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bot = OxmlElement("w:bottom")
    bot.set(qn("w:val"), "single")
    bot.set(qn("w:sz"), "8")
    bot.set(qn("w:space"), "4")
    bot.set(qn("w:color"), color_hex)
    pBdr.append(bot)
    pPr.append(pBdr)


def set_table_borders(table):
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    # Strict OOXML CT_TblBorders order: top, left, bottom, right, insideH, insideV
    spec = [
        ("top", "single", "6", "BFBFBF"),
        ("left", "none", "0", "auto"),
        ("bottom", "single", "10", "1F3864"),
        ("right", "none", "0", "auto"),
        ("insideH", "single", "4", "D9D9D9"),
        ("insideV", "single", "4", "E6E6E6"),
    ]
    for name, val, sz, col in spec:
        el = OxmlElement(f"w:{name}")
        el.set(qn("w:val"), val)
        if val != "none":
            el.set(qn("w:sz"), sz)
            el.set(qn("w:space"), "0")
        el.set(qn("w:color"), col)
        borders.append(el)
    tblPr.append(borders)


def new_doc():
    doc = docx.Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.75)
        sec.bottom_margin = Inches(0.75)
        sec.left_margin = Inches(0.75)
        sec.right_margin = Inches(0.75)
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = RGBColor(0x1A, 0x1A, 0x1A)
    return doc


def add_title(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(text)
    r.bold = True
    r.font.name = "Calibri"
    r.font.size = Pt(16)
    r.font.color.rgb = RGBColor(0x1F, 0x38, 0x64)
    return p


def add_sec_heading(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(5)
    r = p.add_run(text)
    r.bold = True
    r.font.name = "Calibri"
    r.font.size = Pt(12.5)
    r.font.color.rgb = RGBColor(0x1F, 0x38, 0x64)
    set_heading_bottom_border(p, "1F3864")
    return p


def add_sub_heading(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(9)
    p.paragraph_format.space_after = Pt(3)
    r = p.add_run(text)
    r.bold = True
    r.font.name = "Calibri"
    r.font.size = Pt(11)
    r.font.color.rgb = RGBColor(0x2E, 0x5B, 0x88)
    return p


def add_meta(doc, label, value):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2)
    r1 = p.add_run(label)
    r1.bold = True
    r2 = p.add_run(value)
    return p


def add_styled_table(doc, headers, rows, col_widths_in, status_color_col=None):
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(tbl)

    # Repeat header row on new page
    trPr = tbl.rows[0]._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))

    for c_i, h in enumerate(headers):
        cell = tbl.rows[0].cells[c_i]
        cell.width = Inches(col_widths_in[c_i])
        set_cell_shading(cell, "1F3864")
        set_cell_margins(cell)
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(1)
        r = p.add_run(h)
        r.bold = True
        r.font.size = Pt(9.5)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for r_i, row_vals in enumerate(rows):
        shade = "F4F7FA" if r_i % 2 == 1 else "FFFFFF"
        for c_i, val in enumerate(row_vals):
            cell = tbl.rows[r_i + 1].cells[c_i]
            cell.width = Inches(col_widths_in[c_i])
            set_cell_shading(cell, shade)
            set_cell_margins(cell)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            r = p.add_run(val)
            r.font.size = Pt(9.0)
            if c_i == 0:
                r.bold = True
            if status_color_col is not None and c_i == status_color_col:
                r.bold = True
                if val.startswith("DONE"):
                    r.font.color.rgb = RGBColor(0x1B, 0x5E, 0x20)
                elif val.startswith("FUTURE"):
                    r.font.color.rgb = RGBColor(0x8A, 0x53, 0x00)
    return tbl


def add_qa_block(doc, title, q_label, q_text, a_label, a_text, loc_label, loc_text):
    add_sub_heading(doc, title)

    pq = doc.add_paragraph()
    pq.paragraph_format.left_indent = Inches(0.12)
    pq.paragraph_format.space_before = Pt(2)
    pq.paragraph_format.space_after = Pt(4)
    set_para_shading_and_border(pq, fill_hex="FDF4F4", left_border_hex="B84A4A")
    rq1 = pq.add_run(q_label)
    rq1.bold = True
    rq1.font.color.rgb = RGBColor(0x8B, 0x1E, 0x1E)
    pq.add_run(q_text)

    pa = doc.add_paragraph()
    pa.paragraph_format.left_indent = Inches(0.12)
    pa.paragraph_format.space_before = Pt(2)
    pa.paragraph_format.space_after = Pt(3)
    ra1 = pa.add_run(a_label)
    ra1.bold = True
    ra1.font.color.rgb = RGBColor(0x1F, 0x38, 0x64)
    pa.add_run(a_text)

    pl = doc.add_paragraph()
    pl.paragraph_format.left_indent = Inches(0.12)
    pl.paragraph_format.space_before = Pt(0)
    pl.paragraph_format.space_after = Pt(7)
    rl1 = pl.add_run(loc_label)
    rl1.bold = True
    rl1.font.color.rgb = RGBColor(0x24, 0x5E, 0x3B)
    rl2 = pl.add_run(loc_text)
    rl2.italic = True
    rl2.font.color.rgb = RGBColor(0x24, 0x5E, 0x3B)


def build_rebuttal_docx(out_path, include_celeba):
    doc = new_doc()
    add_title(doc, "Point-by-Point Response to Reviewers")
    if include_celeba:
        paper_title = "Controlled Cross-Domain Evaluation of GAN Loss Functions and a Hybrid Hinge-Wasserstein Objective"
        domains_label = "four domains (CIFAR-10, EuroSAT RGB, CheXpert, and CelebA)"
        signif_tbl, alpha_tbl, cost_tbl = "Table VI", "Table VII", "Table VIII"
        r1_scope = (
            "We ran 3 independent random seeds (0, 1, 2) on CIFAR-10 and EuroSAT RGB (and 1-2 seeds on CelebA; 1 seed on CheXpert) "
            "using a single unified script (train.py) and automated aggregation (aggregate.py). "
            "In Table VI, Welch's t-tests with Holm correction and Cohen's d compare HWGP-GAN (alpha=0.5) against every baseline: "
            "HWGP-GAN significantly outperforms Standard GAN, LSGAN, WGAN, and Hinge on both multi-seed datasets (p_Holm <= 0.042 on CIFAR-10; p_Holm <= 0.007 on EuroSAT), "
            "while its margin over WGAN-GP (-4.11 and -1.70 FID) is candidly reported as non-significant at n=3 (p_Holm = 0.121 and 0.376). "
            "Measured median per-epoch wall-clock runtime (s/epoch) and total minutes on an NVIDIA H100 GPU are reported in Tables II, III, VIII and Fig. 6. "
            "All scripts are publicly released in the companion GitHub repository."
        )
        r1_consol = (
            "Redundant single-run tables and overlapping plots were consolidated into 8 compact tables (Tables I-VIII) and 6 multi-domain figures (Figs. 1-6). "
            "We added Precision (fidelity), Recall (diversity), pixel-space Mode Variance, and numerical Training Stability (TS). "
            "We also evaluated a 5-point mixing ablation over alpha in {0.0 (Hinge), 0.3, 0.5, 0.9, 1.0 (WGAN-GP)} in Table VII and Fig. 5: "
            "alpha=0.5 yields the best mean FID on CIFAR-10 (28.22 +- 2.12) and EuroSAT (26.23 +- 2.42) and highest Recall (0.381 and 0.426), "
            "while alpha=0.3 achieves the lowest FID on CheXpert (6.38) and CelebA (10.21 +- 0.73 across 2 seeds)."
        )
        r2_5_seeds = (
            "FID is now computed from 10,000 generated vs. 10,000 real samples strictly at the final training epoch (no best-checkpoint selection). "
            "Three seeds (mean +- s.d.) are reported on CIFAR-10 and EuroSAT; CheXpert (60 epochs, batch size 32) reports 1 seed and CelebA (40-100 epochs) reports 1-2 completed seeds, "
            "which is candidly noted in Section V (Limitations). We added Precision/Recall, numerical TS, clarified Mode Variance as intra-batch pixel-space variance "
            "Var(G(z)) over normalized [-1, 1] images (explaining the 0.02-0.44 scale), and noted the limitation of ImageNet-pretrained Inception-v3 features for radiographs."
        )
        r2_7_novelty = (
            "We reframed the main contribution candidly as a strictly controlled cross-domain benchmark across four distinct modalities (adding CelebA) "
            "paired with a 5-point alpha ablation (alpha in {0.0, 0.3, 0.5, 0.9, 1.0}). Because alpha=0 removes both the Wasserstein term and the gradient penalty, "
            "we explicitly state in Section V that separating the hinge margin from Lipschitz regularization requires a standalone Hinge+GP control (listed under Future Work)."
        )
        r2_8_cost = (
            "We withdrew the unsupported '1/5 cost' claim and reported measured NVIDIA H100 epoch times under n_critic=1 (Table VIII, Fig. 6): "
            "on CIFAR-10, Hinge takes 9.2 s/epoch (15.3 min total) vs. 13.9 s/epoch (23.2 min) for WGAN-GP (~1.5x faster, not 5x). "
            "We committed strictly to Adam (lr=2e-4, beta=(0.5,0.999)), fixed the Wasserstein-1 equation (Eq. 3) and Eq. (6) formatting, "
            "corrected the Pareto scatter caption ('top-left' is ideal: low FID, high Recall), removed unverified citations (Bendale 2020, Wang 2019, Zhang 2020), "
            "and added citations for CelebA (Liu et al., 2015), Inception-v3 (Szegedy et al., 2016), and Precision/Recall (Kynkaanniemi et al., 2019)."
        )
        r3_alpha = (
            "Conducted a 5-point ablation across alpha in {0.0, 0.3, 0.5, 0.9, 1.0} across all four datasets (Table VII, Fig. 5; missing CheXpert alpha=0.9 '--' cell due to single-GPU wall-time limit is footnoted). "
            "On both multi-seed datasets, alpha=0.5 attains the lowest mean FID and highest Recall without dataset-specific tuning; CheXpert and CelebA peak at alpha=0.3 (6.38 and 10.21 +- 0.73). "
            "Finer interior grid points (0.1, 0.7) and dynamic annealing schedules alpha(t) are noted in Future Work."
        )
    else:
        paper_title = "A Novel Hybrid GAN Loss Function, Cross-Domain Evaluation & Thereof"
        domains_label = "three domains (CIFAR-10, EuroSAT RGB, and CheXpert)"
        signif_tbl, alpha_tbl, cost_tbl = "Table V", "Table VI", "Table VII"
        r1_scope = (
            "We ran 3 independent random seeds (0, 1, 2) on CIFAR-10 and EuroSAT RGB (and single-seed baselines on CheXpert) "
            "using a single unified script (train.py) and automated aggregation (aggregate.py). "
            "In Table V, Welch's t-tests with Holm correction and Cohen's d compare HWGP-GAN (alpha=0.5) against every baseline: "
            "HWGP-GAN significantly outperforms Standard GAN, LSGAN, WGAN, and Hinge on both multi-seed datasets (p_Holm <= 0.042 on CIFAR-10; p_Holm <= 0.007 on EuroSAT), "
            "while its margin over WGAN-GP (-4.11 and -1.70 FID) is candidly reported as non-significant at n=3 (p_Holm = 0.121 and 0.376). "
            "Measured median per-epoch wall-clock runtime (s/epoch) and total minutes on an NVIDIA H100 GPU are reported in Tables II, III, VII and Fig. 6. "
            "All scripts are publicly released in the companion GitHub repository."
        )
        r1_consol = (
            "Redundant single-run tables and overlapping plots were consolidated into 7 compact tables (Tables I-VII) and 6 multi-domain figures (Figs. 1-6). "
            "We added Precision (fidelity), Recall (diversity), pixel-space Mode Variance, and numerical Training Stability (TS). "
            "We also evaluated a 5-point mixing ablation over alpha in {0.0 (Hinge), 0.3, 0.5, 0.9, 1.0 (WGAN-GP)} in Table VI and Fig. 5: "
            "alpha=0.5 yields the best mean FID on CIFAR-10 (28.22 +- 2.12) and EuroSAT (26.23 +- 2.42) and highest Recall (0.381 and 0.426), "
            "while alpha=0.3 achieves the lowest single-seed FID on CheXpert (6.38 vs. 7.03 at alpha=0.5)."
        )
        r2_5_seeds = (
            "FID is now computed from 10,000 generated vs. 10,000 real samples strictly at the final training epoch (no best-checkpoint selection). "
            "Three seeds (mean +- s.d.) are reported on CIFAR-10 and EuroSAT; CheXpert (60 epochs, batch size 32) reports a single-seed run, "
            "which is candidly noted in Section V (Limitations). We added Precision/Recall, numerical TS, clarified Mode Variance as intra-batch pixel-space variance "
            "Var(G(z)) over normalized [-1, 1] images (explaining the 0.02-0.40 scale), and noted the limitation of ImageNet-pretrained Inception-v3 features for radiographs."
        )
        r2_7_novelty = (
            "We reframed the main contribution candidly as a strictly controlled cross-domain benchmark across CIFAR-10, EuroSAT RGB, and CheXpert "
            "paired with a 5-point alpha ablation (alpha in {0.0, 0.3, 0.5, 0.9, 1.0}). Because alpha=0 removes both the Wasserstein term and the gradient penalty, "
            "we explicitly state in Section V that separating the hinge margin from Lipschitz regularization requires a standalone Hinge+GP control (listed under Future Work)."
        )
        r2_8_cost = (
            "We withdrew the unsupported '1/5 cost' claim and reported measured NVIDIA H100 epoch times under n_critic=1 (Table VII, Fig. 6): "
            "on CIFAR-10, Hinge takes 9.2 s/epoch (15.3 min total) vs. 13.9 s/epoch (23.2 min) for WGAN-GP (~1.5x faster, not 5x). "
            "We committed strictly to Adam (lr=2e-4, beta=(0.5,0.999)), fixed the Wasserstein-1 equation (Eq. 3) and Eq. (6) formatting, "
            "corrected the Pareto scatter caption ('top-left' is ideal: low FID, high Recall), removed unverified citations (Bendale 2020, Wang 2019, Zhang 2020), "
            "and added citations for Inception-v3 (Szegedy et al., 2016) and Precision/Recall (Kynkaanniemi et al., 2019)."
        )
        r3_alpha = (
            "Conducted a 5-point ablation across alpha in {0.0, 0.3, 0.5, 0.9, 1.0} across CIFAR-10, EuroSAT RGB, and CheXpert (Table VI, Fig. 5; the CheXpert alpha=0.9 dash '--' is footnoted as incomplete within single-GPU wall-time). "
            "On both multi-seed datasets, alpha=0.5 attains the lowest mean FID and highest Recall without dataset-specific tuning; CheXpert peaks at alpha=0.3 (6.38). "
            "Finer interior grid points (0.1, 0.7) and dynamic annealing schedules alpha(t) are noted in Future Work."
        )

    add_meta(doc, "Manuscript ID: ", "113   |   Authors: Sanskar Kushwah, Tawseef Ayoub Shaikh, Mohammad Yaseen Mir (Dept. of CSE, NIT Srinagar)")
    add_meta(doc, "Title: ", paper_title)
    add_meta(doc, "Code Repository: ", "https://github.com/sanskarkushwah13/Comparative-Analysis-of-GAN-Loss-Functions")

    intro = doc.add_paragraph()
    intro.paragraph_format.left_indent = Inches(0.1)
    intro.paragraph_format.space_before = Pt(6)
    intro.paragraph_format.space_after = Pt(8)
    set_para_shading_and_border(intro, fill_hex="F2F5FA")
    intro.add_run(
        f"We sincerely thank all three reviewers for their detailed, constructive feedback. "
        f"To resolve every inconsistency and experimental confound raised in the review, we discarded all legacy single-dataset scripts, "
        f"re-engineered the benchmark into one unified deterministic pipeline (train.py and aggregate.py), and re-ran all six losses under identical controls across "
        f"{domains_label}, using three independent random seeds (0, 1, 2) on CIFAR-10 and EuroSAT RGB, 10,000-sample final-checkpoint FID, "
        f"Precision and Recall, pixel-space Mode Variance, numerical Training Stability (TS), measured NVIDIA H100 wall-clock timings, "
        f"Welch's t-tests with Holm correction and Cohen's d, and a 5-point alpha ablation (alpha in {{0.0, 0.3, 0.5, 0.9, 1.0}})."
    )

    add_sec_heading(doc, "Summary Matrix of Reviewer Issues and Resolutions")
    summary_rows = [
        ["R1.1", "Statistical significance tests, runtime costs, and reproducibility", "Added 3-seed Welch t-tests + Holm + Cohen's d; H100 s/epoch timings; open-source scripts", f"Section III-E, {signif_tbl}, {cost_tbl}"],
        ["R1.2", "Too many redundant figures/tables; add metrics and alpha study", "Consolidated plots/tables; added Precision, Recall, TS, and 5-point alpha ablation", f"Figs. 1-6, {alpha_tbl}"],
        ["R2.1", "Contradictory results across tables and figures (legacy scripts)", "Discarded legacy runs; re-ran unified train.py & automated aggregate.py", "Sections III-E, IV-A, Tables II-IV"],
        ["R2.2", "Incorrect EuroSAT ranking & blanket Standard GAN claim", "Audited rankings from CSV logs; HWGP-GAN (0.5) 1st (26.23), Hinge/StdGAN collapse", "Section IV-A, Section V, Table III"],
        ["R2.3", "Asymmetric confounds (SN, n_critic, TTUR, BatchNorm+GP)", "Unified InstanceNorm2d in critic, Adam (lr=2e-4), n_critic=1, no spectral norm", "Sections I, III-B, III-E"],
        ["R2.4", "Overstated theoretical proof (non-vanishing G grad / 1-Lipschitz)", "Scoped Prop. 1 to fixed D; GP acts as soft regularizer (weight alpha*lambda)", "Section III-D (Prop. 1)"],
        ["R2.5", "2k FID, best-ckpt cherry-picking, missing TS, ModeVar confusion", "10k-sample final-epoch FID; 3 seeds on C10/ES; numeric TS; pixel-space ModeVar", "Sections III-F, IV-A, V"],
        ["R2.6", "Medical validation, CheXpert labels/uncertainty, EuroSAT bands", "Clarified unconditional CheXpert & 3-band RGB EuroSAT; clinical AUC in Future Work", "Sections III-A, V"],
        ["R2.7", "Limited novelty of convex sum & missing decoupled baseline", "Reframed as confound-free cross-domain study + alpha ablation; Hinge+GP in Future Work", "Sections I, IV-B, V"],
        ["R2.8", "Unsupported 1/5 cost claim, typos, caption & reference errors", "Measured H100 cost (~1.5x); fixed Eq. (3)/(6), Pareto caption, citations", f"Eq. (3)/(6), Fig. 4, {cost_tbl}, Refs"],
        ["R3.1", "Missing systematic ablation over mixing parameter alpha", "Evaluated alpha in {0.0, 0.3, 0.5, 0.9, 1.0}; best at 0.5 (C10/ES) & 0.3 (CX)", f"Section IV-B, {alpha_tbl}, Fig. 5"],
        ["R3.2", "Downstream task performance / diversity evaluation", "Added Precision/Recall & ModeVar; downstream AUC classification noted as Future Work", "Section IV-A, Section V"],
    ]
    add_styled_table(doc, ["ID", "Reviewer Issue / Question", "Resolution Implemented", "Location"], summary_rows, [0.6, 2.2, 2.75, 1.45])

    add_sec_heading(doc, "Detailed Responses to Reviewer #1")
    add_qa_block(doc, "R1.1 - Statistical Significance Tests, Computational Costs, and Reproducibility",
                 "Reviewer Issue / Question: ",
                 "Provide statistical significance testing across repeated runs, report measured computational costs, and clarify hyperparameter/reproducibility controls.",
                 "Author Response: ", r1_scope,
                 "Manuscript Update / Location: ", f"Section III-E, Section IV-B, {signif_tbl}, and {cost_tbl}.")
    add_qa_block(doc, "R1.2 - Reduce Figures/Tables, Add Complementary Metrics, and Add Alpha Ablation",
                 "Reviewer Issue / Question: ",
                 "Reduce the excessive number of redundant figures and tables, include complementary evaluation metrics beyond FID, and analyze the mixing hyperparameter alpha.",
                 "Author Response: ", r1_consol,
                 "Manuscript Update / Location: ", f"Sections III-F & IV-B, {alpha_tbl}, Figs. 1-6.")

    add_sec_heading(doc, "Detailed Responses to Reviewer #2")
    add_qa_block(doc, "R2.1 (Major Comment 1) - Inconsistent Experimental Results Across Tables and Figures",
                 "Reviewer Issue / Question: ",
                 "FID and Mode Variance values conflict across tables and plots (e.g., CIFAR-10 HWGP-GAN listed at 61.34 vs. 17.38 +- 0.17 vs. ~110; Standard GAN 57 vs. 363.74).",
                 "Author Response: ",
                 "Root-cause audit of our earlier codebase revealed that separate per-dataset scripts used mismatched hybrid formulas (L1+VGG feature matching in early CIFAR-10 code vs. convex WGAN-GP/Hinge elsewhere), mixed best-checkpoint vs. final-epoch reporting, and a sigmoid/logit mismatch in Standard GAN. We discarded all legacy outputs and re-ran every baseline and HWGP-GAN variant from scratch in a single unified script (train.py), with all tables and figures generated deterministically from saved CSV logs via aggregate.py.",
                 "Manuscript Update / Location: ", "Sections III-E, IV-A; Tables II-IV.")
    add_qa_block(doc, "R2.2 (Major Comment 2) - Incorrect EuroSAT Ranking and Unsupported Standard GAN Claim",
                 "Reviewer Issue / Question: ",
                 "Section text claims HWGP-GAN is second-best on EuroSAT even though the table places it third, and claims Standard GAN fails across all domains despite low EuroSAT FID in the earlier draft.",
                 "Author Response: ",
                 "Under the unified, confound-free benchmark, all rankings are sorted directly from aggregate.py: HWGP-GAN (alpha=0.5) ranks 1st on EuroSAT RGB (26.23 +- 2.42 FID, Recall 0.426), followed by WGAN-GP (27.93 +- 1.58), HWGP-GAN (alpha=0.9: 28.05 +- 4.50; alpha=0.3: 28.69 +- 1.45), WGAN (71.72 +- 1.60), LSGAN (90.25 +- 8.52), Standard GAN (218.21 +- 12.55), and Hinge (233.20 +- 3.83). We removed blanket failure claims and explained the domain-specific collapse of unpenalized Hinge and Standard GAN on structured satellite imagery (Recall < 0.01) versus their competitive CIFAR-10 baseline performance.",
                 "Manuscript Update / Location: ", "Section IV-A, Section V, Table III.")
    add_qa_block(doc, "R2.3 (Major Comment 3) - Insufficient Experimental Control (Asymmetric Confounds)",
                 "Reviewer Issue / Question: ",
                 "Spectral normalization is applied only to WGAN/WGAN-GP/Hinge, WGAN-family methods use n_critic=5 vs. 1 for others, learning rates/TTUR vary, the critic retains BatchNorm alongside GP, and Lucic et al. / Kurach et al. are mischaracterized.",
                 "Author Response: ",
                 "We eliminated all asymmetric confounds: (1) replaced BatchNorm in the discriminator with InstanceNorm2d(affine=True) uniformly across all six losses (preventing BatchNorm-GP batch-coupling); (2) removed spectral normalization from every loss; (3) standardized all methods to Adam (lr=2e-4, beta1=0.5, beta2=0.999) and n_critic=1 (no TTUR asymmetry); and (4) corrected Section I to accurately acknowledge that Lucic et al. and Kurach et al. fixed backbone architectures while framing our distinct contribution as controlled cross-domain evaluation under matched normalization and optimization schedules.",
                 "Manuscript Update / Location: ", "Section I, Section III-B, Section III-E.")
    add_qa_block(doc, "R2.4 (Major Comment 4) - Overstated Theoretical Justification",
                 "Reviewer Issue / Question: ",
                 "Eqs. (11a)-(11b) only show that G has the same functional objective, not non-vanishing gradients or stability; GP does not enforce an exact 1-Lipschitz bound; at alpha=0.5 the GP weight is halved; and alpha sensitivity is untested.",
                 "Author Response: ",
                 "We rewrote Section III-D (Proposition 1) candidly: we removed any claim that the shared generator objective proves non-vanishing gradients or exact 1-Lipschitz enforcement. We state explicitly that alpha still influences generator updates indirectly through D, that GP acts as a soft regularizer with effective weight alpha*lambda (0.5*lambda = 5 at alpha = 0.5, vanishing at alpha = 0), and that because WGAN-GP and hinge differ in scale and curvature, optimal alpha is evaluated empirically via our 5-point ablation.",
                 "Manuscript Update / Location: ", f"Section III-D (Proposition 1), Section IV-B, {alpha_tbl}.")
    add_qa_block(doc, "R2.5 (Major Comment 5) - Limited Statistical Validation and Evaluation Methodology",
                 "Reviewer Issue / Question: ",
                 "FID uses only 2,000 samples and best-checkpoint selection; EuroSAT/CheXpert lack multi-seed runs; Inception-v3 is suboptimal for radiographs; TS (Eq. 14) is undefined in tables; Mode Variance (0.04-0.34) is implausible for 2048-d features.",
                 "Author Response: ", r2_5_seeds,
                 "Manuscript Update / Location: ", "Sections III-F, IV-A, and V (Limitations).")
    add_qa_block(doc, "R2.6 (Major Comment 6) - Medical Validation and Dataset Clarifications",
                 "Reviewer Issue / Question: ",
                 "FID alone cannot verify clinical plausibility on CheXpert without downstream AUC or radiologist evaluation; clarify the role of CheXpert labels/uncertain-label policy in unconditional synthesis; clarify EuroSAT RGB vs. 13-band multispectral usage.",
                 "Author Response: ",
                 "We clarified in Section III-A that CheXpert synthesis is strictly unconditional (G receives only z ~ N(0, I); pathology labels and uncertain-label policies play no role in generator or critic training) and corrected EuroSAT to explicitly specify that only the 3 visible RGB bands (27,000 images, 64x64) are used rather than 13 multispectral bands. We candidly list downstream diagnostic AUC evaluation, radiograph-specific DenseNet-121 metrics, and radiologist inspection in Limitations and Future Work (Section V).",
                 "Manuscript Update / Location: ", "Section III-A, Section V (Limitations & Future Work).")
    add_qa_block(doc, "R2.7 (Major Comment 7) - Limited Novelty and Ablation",
                 "Reviewer Issue / Question: ",
                 "The proposed hybrid is a simple convex combination of two existing critic losses with no ablation or comparison isolating individual components.",
                 "Author Response: ", r2_7_novelty,
                 "Manuscript Update / Location: ", f"Section I, Section IV-B ({alpha_tbl}), Section V.")
    add_qa_block(doc, "R2.8 (Major Comment 8) - Presentation, Efficiency Claim, and Reproducibility",
                 "Reviewer Issue / Question: ",
                 "Withdraw or substantiate the '1/5 cost' claim for Hinge vs. WGAN-GP; resolve 'Adam / RMSprop' ambiguity in Table III; fix typos in Eq. (4) and Eq. (9); fix Pareto ideal-point caption ('bottom-right' vs 'top-left'); add missing references or remove uncited entries.",
                 "Author Response: ", r2_8_cost,
                 "Manuscript Update / Location: ", f"Section III-E, Eq. (3)/(6), Fig. 4, {cost_tbl}, References.")

    add_sec_heading(doc, "Detailed Responses to Reviewer #3")
    add_qa_block(doc, "R3.1 - Mixing Parameter (alpha) Ablation Study",
                 "Reviewer Issue / Question: ",
                 "Include a systematic sensitivity study varying the mixing weight alpha to justify the choice of alpha = 0.5.",
                 "Author Response: ", r3_alpha,
                 "Manuscript Update / Location: ", f"Section IV-B, {alpha_tbl}, Fig. 5, Section V.")
    add_qa_block(doc, "R3.2 - Downstream Task Performance",
                 "Reviewer Issue / Question: ",
                 "Evaluate generated samples on downstream tasks or complementary diversity metrics rather than relying solely on FID.",
                 "Author Response: ",
                 "To complement FID, we added Precision (fidelity), Recall (manifold coverage/diversity), and intra-batch pixel-space Mode Variance across all methods and domains, verifying that HWGP-GAN (alpha=0.5) achieves the highest Recall on CIFAR-10 (0.381) and EuroSAT (0.426) without mode collapse. Direct downstream classifier augmentation (e.g., CheXpert pathology AUC and EuroSAT land-cover classification accuracy) was not run in this controlled revision and is explicitly listed in Limitations and Future Work.",
                 "Manuscript Update / Location: ", "Section IV-A, Section V (Limitations & Future Work).")

    doc.save(out_path)
    print(f"Saved {out_path} ({os.path.getsize(out_path)} bytes)")


def build_plan_docx(out_path, include_celeba):
    doc = new_doc()
    add_title(doc, "Revision Implementation Report: Reviewer Plan vs. Completed Work")
    if include_celeba:
        variant_note = "4-Dataset Manuscript (CIFAR-10, EuroSAT RGB, CheXpert, and CelebA)"
        tables_note = "8 compact tables (Tables I-VIII) and 6 multi-domain figures (Figs. 1-6)"
        signif_ref, alpha_ref, cost_ref = "Table VI", "Table VII", "Table VIII"
        single_seed_note = "CheXpert (60 epochs, batch size 32) is single-seed and CelebA (40-100 epochs) reports 1-2 completed seeds; both are explicitly disclosed in Section V (Limitations)."
        alpha_summary = "HWGP-GAN (alpha=0.5) achieves lowest mean FID on CIFAR-10 (28.22 +- 2.12) and EuroSAT (26.23 +- 2.42); alpha=0.3 achieves lowest FID on CheXpert (6.38) and CelebA (10.21 +- 0.73 across 2 seeds)."
    else:
        variant_note = "3-Dataset No-CelebA Manuscript (CIFAR-10, EuroSAT RGB, and CheXpert)"
        tables_note = "7 compact tables (Tables I-VII) and 6 multi-domain figures (Figs. 1-6)"
        signif_ref, alpha_ref, cost_ref = "Table V", "Table VI", "Table VII"
        single_seed_note = "CheXpert (60 epochs, batch size 32) is a single-seed baseline and is explicitly disclosed in Section V (Limitations)."
        alpha_summary = "HWGP-GAN (alpha=0.5) achieves lowest mean FID on CIFAR-10 (28.22 +- 2.12) and EuroSAT (26.23 +- 2.42); alpha=0.3 achieves lowest single-seed FID on CheXpert (6.38 vs. 7.03 at alpha=0.5)."

    add_meta(doc, "Manuscript ID: ", f"113   |   Configuration: {variant_note}")
    add_meta(doc, "Authors: ", "Sanskar Kushwah, Tawseef Ayoub Shaikh, Mohammad Yaseen Mir (Dept. of CSE, NIT Srinagar)")
    add_meta(doc, "Unified Codebase (GitHub): ", "https://github.com/sanskarkushwah13/Comparative-Analysis-of-GAN-Loss-Functions")

    intro = doc.add_paragraph()
    intro.paragraph_format.left_indent = Inches(0.1)
    intro.paragraph_format.space_before = Pt(6)
    intro.paragraph_format.space_after = Pt(8)
    set_para_shading_and_border(intro, fill_hex="F2F5FA")
    intro.add_run(
        "Executive Summary: Following the Reviewer Response Plan (Major Comments 1-8 and P0-P3 engineering checklist), "
        "we retired all legacy per-dataset scripts (cifer.py, euro.py, cxpert.py, celeba.py), built one unified deterministic pipeline "
        "(train.py, make_jobs.py, missing_jobs.py, slurm_array.sh, aggregate.py, make_paper_figs.py), and re-ran experiments on an NVIDIA H100 GPU. "
        f"All tables and plots in the revised manuscript ({tables_note}) are generated directly from raw CSV logs with zero manual edits. "
        "Items requiring additional clinical models or extra ablations (CheXpert DenseNet-121/AUC, standalone Hinge+GP control) are explicitly documented in Limitations & Future Work."
    )

    add_sec_heading(doc, "1. Engineering & Code Fix Checklist (Plan P0-P3 Status)")
    code_rows = [
        ["P0-1", "Unify hybrid loss across all datasets (remove L1+VGG from CIFAR-10/EuroSAT)", "Merged all datasets into single train.py using L_D(alpha) = alpha*L_GP + (1-alpha)*L_hinge", "DONE"],
        ["P0-2", "Standardize hyperparameters (lr=2e-4, beta=(0.5,0.999), n_critic=1, InstanceNorm2d)", "Locked identical Adam, n_critic=1, InstanceNorm2d(affine=True), no spectral norm for all 6 losses", "DONE"],
        ["P0-3", "Increase FID pool to 10,000 and report final-epoch FID (no best-ckpt picking)", "train.py computes 10,000-sample FID at final epoch against fixed 10,000 real images", "DONE"],
        ["P0-4", "Run 3 seeds and report mean +- s.d. + significance tests", "3 seeds (0,1,2) + Welch t-test + Holm + Cohen's d on CIFAR-10 & EuroSAT; 1 seed on CheXpert" + (" & 1-2 seeds on CelebA" if include_celeba else ""), "DONE (C10/ES)"],
        ["P1-1", "Add Precision & Recall + numeric Training Stability (TS)", "Precision, Recall (k=3), pixel-space ModeVar, and TS (sigma_FID/mu_FID over last 5 ckpts) added in aggregate.py", "DONE"],
        ["P1-2", "CheXpert DenseNet-121 / SSIM / downstream AUC classification", "Not executed in current revision; ImageNet Inception-v3 caveat & DenseNet-121/AUC listed in Limitations & Future Work", "FUTURE WORK"],
        ["P2-1", "Run alpha ablation sweep", "Completed 5-point ablation alpha in {0.0, 0.3, 0.5, 0.9, 1.0} across datasets (alpha.tex & fig_alpha.pdf)", "DONE"],
        ["P2-2", "Decoupled Hinge+GP, lambda_GP sweep, and SN-GAN / R1 comparisons", "Not run in current revision; candidly documented in Section V (Limitations & Future Work)", "FUTURE WORK"],
        ["P3-1", "Global --seed, per-epoch runtime logging, and GitHub release", "train.py logs s/ep & total_min; make_jobs.py, slurm_array.sh, aggregate.py, make_paper_figs.py uploaded to GitHub", "DONE"],
    ]
    add_styled_table(doc, ["Item", "Original Plan Requirement", "Actual Work Completed", "Status"], code_rows, [0.65, 2.2, 3.1, 1.05], status_color_col=3)

    add_sec_heading(doc, "2. Major Comments 1-8 & Reviewers #1/#3: Point-by-Point Status")
    add_qa_block(doc, "Major Comment 1 - Inconsistent Experimental Results",
                 "Reviewer / Plan Requirement: ",
                 "Contradictions across tables/figures caused by separate dataset scripts using L1+VGG instead of convex HWGP-GAN, TTUR vs. non-TTUR, mixed FID pools (1,000/2,000), and best-checkpoint cherry-picking.",
                 "What We Actually Implemented: ",
                 "Discarded 100% of legacy outputs. Consolidated everything into train.py using L_D(alpha) = alpha*L_GP + (1-alpha)*L_hinge consistently across all datasets, 10,000-sample final-epoch FID, and automated CSV->LaTeX aggregation (aggregate.py) + plotting (make_paper_figs.py).",
                 "Scope / Future Work Note: ", "Completely resolved across Sections III-E, IV-A, Tables II-IV, and Figs. 1-4.")
    add_qa_block(doc, "Major Comment 2 - Incorrect EuroSAT Ranking & Standard GAN Claim",
                 "Reviewer / Plan Requirement: ",
                 "Fix reversed rankings on EuroSAT and remove the unsupported claim that Standard GAN fails on every domain.",
                 "What We Actually Implemented: ",
                 "Audited rankings directly from aggregate.py: HWGP-GAN (alpha=0.5) ranks 1st on EuroSAT RGB (26.23 +- 2.42 FID, Recall 0.426), followed by WGAN-GP (27.93 +- 1.58), HWGP-GAN (alpha=0.9: 28.05 +- 4.50; alpha=0.3: 28.69 +- 1.45), WGAN (71.72), LSGAN (90.25), Standard GAN (218.21 +- 12.55), and Hinge (233.20 +- 3.83). Rewrote prose to highlight domain-specific collapse (Standard GAN/Hinge collapse on EuroSAT with Recall < 0.01 yet remain competitive on CIFAR-10).",
                 "Scope / Future Work Note: ", "Completely resolved in Section IV-A, Section V, and Table III.")
    add_qa_block(doc, "Major Comment 3 - Insufficient Experimental Control (Confounds)",
                 "Reviewer / Plan Requirement: ",
                 "Eliminate asymmetric Spectral Normalization, n_critic=5 vs. 1, TTUR vs. standard Adam, BatchNorm+GP interference in critic, and 'Adam / RMSprop' ambiguity.",
                 "What We Actually Implemented: ",
                 "Locked identical controls across all 6 loss functions: InstanceNorm2d(affine=True) in the discriminator (no BatchNorm, no spectral normalization anywhere), Adam (lr=2e-4, beta1=0.5, beta2=0.999), and n_critic=1 (no TTUR). Corrected Section I literature discussion of Lucic et al. and Kurach et al.",
                 "Scope / Future Work Note: ", "Completely resolved in Sections I, III-B, III-E, and Table I.")
    add_qa_block(doc, "Major Comment 4 - Theoretical Justification",
                 "Reviewer / Plan Requirement: ",
                 "Eqs. (11a)-(11b) do not prove non-vanishing gradients or exact 1-Lipschitz continuity; effective GP weight scales as alpha*lambda; missing alpha sensitivity.",
                 "What We Actually Implemented: ",
                 "Rewrote Section III-D (Proposition 1) honestly: removed overstated claims of unconditional non-vanishing gradients or exact 1-Lipschitz enforcement; clarified that alpha shapes G indirectly via D, GP acts as a soft regularizer of strength alpha*lambda (5 at alpha=0.5), and tested alpha sensitivity empirically via 5-point ablation.",
                 "Scope / Future Work Note: ", f"Completely resolved in Section III-D (Prop. 1), Section IV-B, and {alpha_ref}.")
    add_qa_block(doc, "Major Comment 5 - Statistical Validation & Evaluation Metrics",
                 "Reviewer / Plan Requirement: ",
                 "Increase FID pool (10k/50k), report final-epoch FID, run 3 seeds across datasets, add Precision/Recall, report TS numerically, clarify Mode Variance scale, and address Inception-v3 for radiographs.",
                 "What We Actually Implemented: ",
                 f"Increased FID pool to 10,000 samples evaluated strictly at the final epoch. Executed 3 seeds (0, 1, 2) on CIFAR-10 and EuroSAT with Welch's t-tests, Holm-adjusted p-values, and Cohen's d ({signif_ref}). Added Precision, Recall, numeric TS, and clarified Mode Variance as intra-batch pixel-space variance over [-1, 1] outputs.",
                 "Scope / Future Work Note: ", single_seed_note + " CheXpert-pretrained DenseNet-121 / SSIM metrics are transparently deferred to Future Work (Section V).")
    add_qa_block(doc, "Major Comment 6 - Medical Validation & Dataset Clarifications",
                 "Reviewer / Plan Requirement: ",
                 "Add downstream AUC/radiologist check on CheXpert, clarify CheXpert label/uncertainty policy in unconditional synthesis, and fix EuroSAT 'multispectral' vs. RGB description.",
                 "What We Actually Implemented: ",
                 "Explicitly clarified in Section III-A that CheXpert synthesis is strictly unconditional (pathology labels and uncertain-label policies are unused in G and D training) and corrected EuroSAT to state that only the 3 visible RGB bands (27,000 images, 64x64) are used rather than 13 multispectral bands.",
                 "Scope / Future Work Note: ", "Downstream pathology AUC classification and radiologist clinical assessment were not run in this revision and are candidly noted in Section V (Limitations & Future Work).")
    add_qa_block(doc, "Major Comment 7 - Novelty & Ablation",
                 "Reviewer / Plan Requirement: ",
                 "Simple convex sum needs systematic alpha ablation and comparison decoupling hinge margin from GP (Hinge+GP, R1, SN-GAN).",
                 "What We Actually Implemented: ",
                 f"Reframed paper contribution around confound-free cross-domain benchmarking plus a 5-point alpha ablation (alpha in {{0.0, 0.3, 0.5, 0.9, 1.0}}). {alpha_summary}",
                 "Scope / Future Work Note: ", "Because alpha=0 removes both Wasserstein and GP terms, isolating hinge margin via standalone Hinge+GP, lambda_GP sweeps, and StyleGAN R1/SN-GAN is explicitly acknowledged in Limitations & Future Work (Section V).")
    add_qa_block(doc, "Major Comment 8 & Reviewers #1/#3 - Presentation, Cost & Reproducibility",
                 "Reviewer / Plan Requirement: ",
                 "Replace '1/5 cost' claim with measured GPU runtime, fix equations/captions/citations, reduce figure/table clutter, and release code on GitHub.",
                 "What We Actually Implemented: ",
                 f"Withdrew the unsupported '1/5 cost' claim and reported measured H100 wall-clock timings ({cost_ref}, Fig. 6: ~1.5x faster for Hinge at 9.2 s/ep vs. 13.9 s/ep for WGAN-GP on CIFAR-10). Consolidated plots/tables into {tables_note}, fixed Eq. (3), Eq. (6) column wrapping, Fig. 4 Pareto ideal-point caption ('top-left'), removed uncited references (Bendale 2020, Wang 2019, Zhang 2020), and published all scripts on GitHub.",
                 "Scope / Future Work Note: ", f"{alpha_ref} '--' dash for incomplete CheXpert alpha=0.9 single-GPU wall-time run is explicitly footnoted.")

    doc.save(out_path)
    print(f"Saved {out_path} ({os.path.getsize(out_path)} bytes)")


if __name__ == "__main__":
    base = r"C:\Users\sans\.gemini\antigravity\scratch\gan_bench_hpc"
    targets = [
        (build_rebuttal_docx, "Reviewer_Response_No_CelebA.docx", False),
        (build_rebuttal_docx, "Reviewer_Response_4Datasets.docx", True),
        (build_plan_docx, "Plan_vs_Done_Report_No_CelebA.docx", False),
        (build_plan_docx, "Plan_vs_Done_Report_4Datasets.docx", True),
        (build_plan_docx, "Plan_vs_Done_Report_No_CelebA_fixed.docx", False),
        (build_plan_docx, "Plan_vs_Done_Report_4Datasets_fixed.docx", True),
    ]
    for fn, name, flag in targets:
        p = os.path.join(base, name)
        try:
            fn(p, include_celeba=flag)
        except PermissionError:
            print(f"LOCKED (close Word to update): {p}")
