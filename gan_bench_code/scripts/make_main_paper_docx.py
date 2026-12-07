"""Generate exact IEEE 2-column Word (.docx) using the user's original IEEE template.

Produces pure black-and-white 2-column IEEE papers with subtle, sparing RoyalBlue
highlights (~12-15%) exclusively on reviewer-requested fixes and new CelebA additions,
for both the 4-dataset (with CelebA) and 3-dataset (no CelebA) versions.
"""
import os
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

TEMPLATE = r"C:\Users\sans\.gemini\antigravity\brain\ac5d33ee-66bb-44c1-83e2-2c05de9514fb\.user_uploaded\media_1796398554139_cdbcdd8c.docx"
FIGS_4DS = r"C:\Users\sans\.gemini\antigravity\scratch\gan_bench_hpc\paper_hpc\figs"
FIGS_3DS = r"C:\Users\sans\.gemini\antigravity\scratch\gan_bench_hpc\paper_hpc_no_celeba\figs"

# True RoyalBlue (subtle & academic, zero colored background shading)
ROYAL_BLUE = RGBColor(0x41, 0x69, 0xE1)
DARK = RGBColor(0x00, 0x00, 0x00)


def set_cell_shading(cell, fill_hex="FFFFFF"):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill_hex)
    tcPr.append(shd)


def set_cell_margins(cell, top=20, bottom=20, left=24, right=24):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in [("top", top), ("left", left), ("bottom", bottom), ("right", right)]:
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_cell_bottom_rule(cell, sz="6"):
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = OxmlElement("w:tcBorders")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), sz)
    bottom.set(qn("w:space"), "0")
    bottom.set(qn("w:color"), "000000")
    tcBorders.append(bottom)
    tcPr.append(tcBorders)


def set_table_borders(table):
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for name, val, sz, col in [
        ("top", "single", "8", "000000"),
        ("left", "none", "0", "auto"),
        ("bottom", "single", "8", "000000"),
        ("right", "none", "0", "auto"),
        ("insideH", "none", "0", "auto"),
        ("insideV", "none", "0", "auto"),
    ]:
        el = OxmlElement(f"w:{name}")
        el.set(qn("w:val"), val)
        if val != "none":
            el.set(qn("w:sz"), sz)
            el.set(qn("w:space"), "0")
        el.set(qn("w:color"), col)
        borders.append(el)
    tblPr.append(borders)
    tblLayout = OxmlElement("w:tblLayout")
    tblLayout.set(qn("w:type"), "fixed")
    tblPr.append(tblLayout)


def add_run(p, text, bold=False, italic=False, rev=False, size=9.5, highlighted=True):
    r = p.add_run(text)
    r.bold = bold
    r.italic = italic
    r.font.name = "Times New Roman"
    r.font.size = Pt(size)
    r.font.color.rgb = ROYAL_BLUE if (highlighted and rev) else DARK
    return r


def add_para(doc, segments, space_before=1, space_after=4, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=9.5, highlighted=True):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.05
    for seg in segments:
        txt = seg[0]
        bold = seg[1] if len(seg) > 1 else False
        italic = seg[2] if len(seg) > 2 else False
        rev = seg[3] if len(seg) > 3 else False
        add_run(p, txt, bold=bold, italic=italic, rev=rev, size=size, highlighted=highlighted)
    return p


def add_sec(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    add_run(p, text, bold=False, rev=False, size=10)
    return p


def add_subsec(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    add_run(p, text, italic=True, rev=False, size=9.5)
    return p


def add_eq(doc, eq_text, rev=False, highlighted=True):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(3)
    add_run(p, eq_text, rev=rev, size=8.5, highlighted=highlighted)
    return p


def add_fig(doc, figs_dir, img_name, caption_segs, width_in=3.32, highlighted=True):
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(4)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(os.path.join(figs_dir, img_name), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(5)
    for seg in caption_segs:
        txt = seg[0]
        bold = seg[1] if len(seg) > 1 else False
        italic = seg[2] if len(seg) > 2 else False
        rev = seg[3] if len(seg) > 3 else False
        add_run(p_cap, txt, bold=bold, italic=italic, rev=rev, size=8.0, highlighted=highlighted)


def add_ieee_table(doc, caption_text, headers, rows, col_widths_in, font_pt=6.8, rev_caption=False, footnote=None, highlighted=True):
    """Pure black-and-white IEEE booktabs-style table (zero colored cell shading)."""
    pc = doc.add_paragraph()
    pc.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pc.paragraph_format.space_before = Pt(5)
    pc.paragraph_format.space_after = Pt(2)
    pc.paragraph_format.keep_with_next = True
    add_run(pc, caption_text, bold=False, rev=rev_caption, size=8.0, highlighted=highlighted)

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    set_table_borders(tbl)
    trPr = tbl.rows[0]._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))

    for c_i, h in enumerate(headers):
        cell = tbl.rows[0].cells[c_i]
        cell.width = Inches(col_widths_in[c_i])
        set_cell_shading(cell, "FFFFFF")
        set_cell_bottom_rule(cell, sz="4")
        set_cell_margins(cell, top=22, bottom=22, left=20, right=20)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_i == 0 else WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        add_run(p, h, bold=True, rev=False, size=font_pt, highlighted=highlighted)

    for r_i, rvals in enumerate(rows):
        for c_i, val in enumerate(rvals):
            cell = tbl.rows[r_i + 1].cells[c_i]
            cell.width = Inches(col_widths_in[c_i])
            set_cell_shading(cell, "FFFFFF")
            set_cell_margins(cell, top=16, bottom=16, left=20, right=20)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_i == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            is_bold = val.startswith("**") and val.endswith("**")
            clean = val[2:-2] if is_bold else val
            add_run(p, clean, bold=is_bold, rev=False, size=font_pt, highlighted=highlighted)

    if footnote:
        pf = doc.add_paragraph()
        pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pf.paragraph_format.space_before = Pt(1)
        pf.paragraph_format.space_after = Pt(4)
        add_run(pf, footnote, italic=True, rev=False, size=7.0, highlighted=highlighted)
    else:
        sp = doc.add_paragraph()
        sp.paragraph_format.space_before = Pt(0)
        sp.paragraph_format.space_after = Pt(3)


def build_two_col_paper(out_path, include_celeba=True, highlighted=True):
    figs_dir = FIGS_4DS if include_celeba else FIGS_3DS
    doc = docx.Document(TEMPLATE)
    body = doc.element.body
    # Preserve body[0..3] (Title, 3-col author table, blank, Section 0 -> 2-col break)
    # and final sectPr (last child of body). Delete body[4:-1].
    for child in list(body)[4:-1]:
        body.remove(child)

    # Abstract
    if include_celeba:
        add_para(doc, [
            ("Abstract—", True, True, False),
            ("The adversarial objective strongly influences the stability, fidelity, and diversity of generative adversarial networks (GANs), yet guidance on which loss suits which image domain under identical optimisation controls remains limited. We compare five established objectives—standard GAN (binary cross-entropy), least-squares GAN (LSGAN), Wasserstein GAN (WGAN), WGAN with gradient penalty (WGAN-GP), and hinge loss—against HWGP-GAN, a convex combination of the WGAN-GP and hinge critic losses with a shared generator objective. Every model uses a unified DCGAN backbone with identical ", True, False, False),
            ("InstanceNorm2d", True, False, True),
            (" critic normalisation, identical Adam optimisation (lr = 2×10⁻⁴, ", True, False, False),
            ("n_critic = 1", True, False, True),
            ("), and ", True, False, False),
            ("no spectral normalisation", True, False, True),
            (", evaluated across four structurally distinct domains: natural objects (CIFAR-10), ", True, False, False),
            ("RGB", True, False, True),
            (" satellite tiles (EuroSAT), diagnostic chest radiographs (CheXpert), ", True, False, False),
            ("and human faces (CelebA)", True, False, True),
            (". Evaluation uses ", True, False, False),
            ("final-checkpoint", True, False, True),
            (" FID from 10,000 samples, ", True, False, False),
            ("precision and recall, pixel-space mode variance, numerical training stability (TS), measured wall-clock cost, Welch's t-tests with Holm correction", True, False, True),
            (", and an α-mixing ablation (α ∈ {0.0, 0.3, 0.5, 0.9, 1.0}). ", True, False, False),
            ("Across three random seeds on CIFAR-10 and EuroSAT, HWGP-GAN (α=0.5) obtains the lowest mean FID (28.22 ± 2.12 and 26.23 ± 2.42) and highest recall (0.381 and 0.426, p_Holm ≤ 0.042 vs. non-GP baselines; non-significant vs. WGAN-GP at n = 3). On CheXpert (1 seed, 60 epochs) and CelebA (1–2 seeds), α ∈ {0.3, 0.5} reaches FID 6.38–7.03 and 10.21–10.65.", True, False, True),
        ], size=8.8, highlighted=highlighted)
    else:
        add_para(doc, [
            ("Abstract—", True, True, False),
            ("The adversarial objective strongly influences the stability, fidelity, and diversity of generative adversarial networks (GANs), yet guidance on which loss suits which image domain under identical optimisation controls remains limited. We compare five established objectives—standard GAN (binary cross-entropy), least-squares GAN (LSGAN), Wasserstein GAN (WGAN), WGAN with gradient penalty (WGAN-GP), and hinge loss—against HWGP-GAN, a convex combination of the WGAN-GP and hinge critic losses with a shared generator objective. Every model uses a unified DCGAN backbone with identical ", True, False, False),
            ("InstanceNorm2d", True, False, True),
            (" critic normalisation, identical Adam optimisation (lr = 2×10⁻⁴, ", True, False, False),
            ("n_critic = 1", True, False, True),
            ("), and ", True, False, False),
            ("no spectral normalisation", True, False, True),
            (", evaluated across three structurally distinct domains: natural objects (CIFAR-10), ", True, False, False),
            ("RGB", True, False, True),
            (" satellite tiles (EuroSAT), and diagnostic chest radiographs (CheXpert). Evaluation uses ", True, False, False),
            ("final-checkpoint", True, False, True),
            (" FID from 10,000 samples, ", True, False, False),
            ("precision and recall, pixel-space mode variance, numerical training stability (TS), measured wall-clock cost, Welch's t-tests with Holm correction", True, False, True),
            (", and an α-mixing ablation (α ∈ {0.0, 0.3, 0.5, 0.9, 1.0}). ", True, False, False),
            ("Across three random seeds on CIFAR-10 and EuroSAT, HWGP-GAN (α=0.5) obtains the lowest mean FID (28.22 ± 2.12 and 26.23 ± 2.42) and highest recall (0.381 and 0.426, p_Holm ≤ 0.042 vs. non-GP baselines; non-significant vs. WGAN-GP at n = 3). On CheXpert (1 seed, 60 epochs), α ∈ {0.3, 0.5} reaches FID 6.38–7.03.", True, False, True),
        ], size=8.8, highlighted=highlighted)

    add_para(doc, [
        ("Index Terms—", True, True, False),
        ("generative adversarial networks, GAN loss functions, hybrid loss, Frechet Inception Distance, ", True, False, False),
        ("precision and recall", True, False, True),
        (", medical imaging, remote sensing.", True, False, False),
    ], size=8.8, highlighted=highlighted)

    # I. INTRODUCTION
    add_sec(doc, "I. INTRODUCTION")
    add_para(doc, [
        ("Generative adversarial networks (GANs) [1] are widely used for visual synthesis [2]–[4], and for augmenting scarce data in medical imaging [5], [6] and remote sensing [7], [8]. Their training remains delicate because the adversarial loss determines both the statistical divergence minimised between real (p_r) and generated (p_g) distributions and the gradient signal propagated back to the generator. The original cross-entropy objective minimises the Jensen–Shannon divergence and can suffer from vanishing gradients [9]; alternatives include LSGAN [10], WGAN [11], WGAN-GP [12], and the hinge loss [13], [14].", False, False, False),
    ], highlighted=highlighted)
    add_para(doc, [
        ("Large-scale studies [15], [16] fixed the backbone architecture while varying losses, normalisation, and regularisation, concluding that hyperparameter settings and normalisation often dominate objective choice on natural-image benchmarks. In practical comparisons, however, losses are frequently confounded with asymmetric critic normalisation (e.g., applying spectral normalisation or TTUR ", False, False, False),
        ("[24]" if include_celeba else "[23]", False, False, False),
        (" only to Wasserstein-family losses, or retaining BatchNorm alongside gradient penalties). It therefore remains unclear how loss rankings behave across structurally distinct modalities when these confounds are strictly matched.", False, False, False),
    ], highlighted=highlighted)
    add_para(doc, [("Contributions.", True, False, False)], space_after=2, highlighted=highlighted)
    if include_celeba:
        add_para(doc, [
            ("1) A confound-free cross-loss benchmark on a unified DCGAN backbone (", False, False, False),
            ("InstanceNorm2d, Adam lr=2×10⁻⁴, n_critic=1", False, False, True),
            (") across four domains: natural scenes (CIFAR-10), RGB satellite patches (EuroSAT), chest radiographs (CheXpert), ", False, False, False),
            ("and faces (CelebA)", False, False, True),
            (".", False, False, False),
        ], space_after=2, highlighted=highlighted)
        add_para(doc, [
            ("2) Multi-seed statistical validation (three seeds on CIFAR-10 and EuroSAT; ", False, False, False),
            ("1–2 completed seeds on CelebA", False, False, True),
            (" and 1 seed on CheXpert) using 10,000-sample final-checkpoint FID, precision/recall, pixel-space mode variance, ", False, False, False),
            ("numerical stability (TS), wall-clock training cost, and Holm-adjusted Welch t-tests", False, False, True),
            (".", False, False, False),
        ], space_after=2, highlighted=highlighted)
    else:
        add_para(doc, [
            ("1) A confound-free cross-loss benchmark on a unified DCGAN backbone (", False, False, False),
            ("InstanceNorm2d, Adam lr=2×10⁻⁴, n_critic=1", False, False, True),
            (") across three domains: natural scenes (CIFAR-10), RGB satellite patches (EuroSAT), and chest radiographs (CheXpert).", False, False, False),
        ], space_after=2, highlighted=highlighted)
        add_para(doc, [
            ("2) Multi-seed statistical validation (three seeds on CIFAR-10 and EuroSAT; single-seed evaluation on CheXpert) using 10,000-sample final-checkpoint FID, precision/recall, pixel-space mode variance, ", False, False, False),
            ("numerical stability (TS), wall-clock training cost, and Holm-adjusted Welch t-tests", False, False, True),
            (".", False, False, False),
        ], space_after=2, highlighted=highlighted)
    add_para(doc, [
        ("3) Evaluation of HWGP-GAN, a convex interpolation of WGAN-GP and hinge critic losses (Eq. (6)), accompanied by a ", False, False, False),
        ("candid gradient analysis", False, False, True),
        (", a five-point α ablation, ", False, False, False),
        ("and an explicit account of limitations", False, False, True),
        (".", False, False, False),
    ], highlighted=highlighted)

    # II. BACKGROUND
    add_sec(doc, "II. BACKGROUND AND RELATED WORK")
    add_para(doc, [("A generator G maps latent noise z ~ N(0, I) to images and a critic D scores them. The original minimax game [1] is", False, False, False)], space_after=2, highlighted=highlighted)
    add_eq(doc, "min_G max_D  E_{x~p_r}[log D(x)] + E_z[log(1 − D(G(z)))]   (1)", rev=False, highlighted=highlighted)
    add_para(doc, [("DCGAN [17] stabilised convolutional synthesis using strided convolutions and normalisation. Table I summarises the compared critic and generator objectives.", False, False, False)], highlighted=highlighted)
    add_para(doc, [("LSGAN [10] ", True, False, False), ("replaces log-loss with squared error (minimising Pearson χ² divergence):", False, False, False)], space_after=2, highlighted=highlighted)
    add_eq(doc, "L_D = (1/2)E_x[(D(x)−1)²] + (1/2)E_z[D(G(z))²]   (2)", rev=False, highlighted=highlighted)
    add_para(doc, [("WGAN [11] ", True, False, False), ("approximates the Wasserstein-1 distance", False, False, False)], space_after=2, highlighted=highlighted)
    add_eq(doc, "W(p_r, p_g) = inf_{γ ∈ Π(p_r, p_g)} E_{(x,y)~γ}[||x − y||]   (3)", rev=False, highlighted=highlighted)
    add_para(doc, [("using weight clipping (c = 0.01) with L_D = E_z[D(G(z))] − E_x[D(x)]. ", False, False, False), ("WGAN-GP [12] ", True, False, False), ("replaces clipping with a gradient penalty on interpolates x_hat = εx + (1−ε)G(z), ε ~ U[0,1]:", False, False, False)], space_after=2, highlighted=highlighted)
    add_eq(doc, "L_D^GP = E_z[D(G(z))] − E_x[D(x)] + λE_{x_hat}[(||∇D(x_hat)||_2 − 1)²]   (4)", rev=False, highlighted=highlighted)
    add_para(doc, [("Hinge loss [13], [14] ", True, False, False), ("enforces an SVM-style margin:", False, False, False)], space_after=2, highlighted=highlighted)
    add_eq(doc, "L_D^hinge = E_x[max(0, 1 − D(x))] + E_z[max(0, 1 + D(G(z)))]   (5)", rev=False, highlighted=highlighted)
    add_para(doc, [("Gradient penalties on alternative adversarial objectives have also been investigated [18]. In medical imaging, GANs support data augmentation [6], cross-modality translation [19], and denoising [20]; in remote sensing, they augment land-cover classifiers [7], [8].", False, False, False)], highlighted=highlighted)

    # III. METHODOLOGY
    add_sec(doc, "III. METHODOLOGY")
    add_subsec(doc, "A. Datasets and Pre-processing")
    ds_segs = [
        ("CIFAR-10 [21]: ", True, False, False),
        ("50,000 training RGB images at native 32×32 resolution across 10 object classes. ", False, False, False),
        ("EuroSAT (RGB) [7]: ", True, False, False),
        ("27,000 Sentinel-2 patches (64×64, 10 classes) ", False, False, False),
        ("using only the three visible RGB bands (the 13-band multispectral tensor is not used)", False, False, True),
        (", augmented with random horizontal and vertical flips. ", False, False, False),
        ("CheXpert [22]: ", True, False, False),
        ("191,027 frontal-view chest radiographs resized to 64×64 RGB. ", False, False, False),
        ("Generation is strictly unconditional: pathology labels and uncertain-label policies play no role in generator or critic training. ", False, False, True),
    ]
    if include_celeba:
        ds_segs.append(("CelebA [23]: 162,770 official training facial images (img_align_celeba), centre-cropped (178×178) and resized to 64×64. ", False, False, True))
    ds_segs.append(("All images are normalised to [−1, 1].", False, False, False))
    add_para(doc, ds_segs, highlighted=highlighted)

    add_subsec(doc, "B. Unified DCGAN Architecture")
    add_para(doc, [
        ("All experiments share the DCGAN topology of Fig. 1. The generator maps z ∈ R¹⁰⁰ via transposed convolutions (4×4 kernels, BatchNorm2d, ReLU, final Tanh) to 3×32×32 (CIFAR-10) or 3×64×64 (EuroSAT, CheXpert", False, False, False),
        (", CelebA" if include_celeba else "", False, False, True),
        ("). To eliminate BatchNorm–gradient-penalty interference while keeping the architecture identical across all six losses, the critic uses strided convolutions with LeakyReLU (0.2) and ", False, False, False),
        ("InstanceNorm2d(affine=True)", False, False, True),
        (" uniformly for every loss, producing a raw scalar logit without a built-in sigmoid and without spectral normalisation.", False, False, False),
    ], highlighted=highlighted)
    add_fig(doc, figs_dir, "arch.jpg", [
        ("Fig. 1. Unified DCGAN backbone (64×64 RGB configuration; 32×32 for CIFAR-10 omits the last upsampling/downsampling stage). ", False, False, False),
        ("In all runs, the critic outputs a raw logit and uses InstanceNorm2d without spectral normalisation.", False, False, True),
    ], width_in=3.32, highlighted=highlighted)

    add_subsec(doc, "C. Objectives and Hybrid Formulation")
    add_para(doc, [("Table I summarises all compared objectives. HWGP-GAN interpolates the WGAN-GP and hinge critic losses via α ∈ [0, 1]:", False, False, False)], space_after=2, highlighted=highlighted)
    # Equation (6) formatted across clean wrapped lines with subtle RoyalBlue on corrected (1-alpha)
    p_eq6 = doc.add_paragraph()
    p_eq6.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_eq6.paragraph_format.space_before = Pt(3)
    p_eq6.paragraph_format.space_after = Pt(3)
    add_run(p_eq6, "L_D(α) = α·L_D^GP + (1−α)·L_D^hinge\n", rev=False, size=8.5, highlighted=highlighted)
    add_run(p_eq6, "= α(E_z[D(G(z))] − E_x[D(x)] + λE[(||∇D(x_hat)||_2−1)²])\n", rev=False, size=8.5, highlighted=highlighted)
    add_run(p_eq6, "+ ", rev=False, size=8.5, highlighted=highlighted)
    add_run(p_eq6, "(1 − α)", rev=True, size=8.5, highlighted=highlighted)
    add_run(p_eq6, "(E_x[max(0, 1−D(x))] + E_z[max(0, 1+D(G(z)))])   (6)", rev=False, size=8.5, highlighted=highlighted)

    add_para(doc, [("while keeping the shared generator objective", False, False, False)], space_after=1, highlighted=highlighted)
    add_eq(doc, "L_G(α) = −E_z[D(G(z))]   (7)", rev=False, highlighted=highlighted)
    add_para(doc, [("Setting α = 1 recovers WGAN-GP and α = 0 recovers the unpenalised hinge loss.", False, False, False)], highlighted=highlighted)

    add_ieee_table(
        doc,
        "TABLE I. OBJECTIVES OF THE COMPARED LOSSES",
        ["Loss", "Critic objective L_D", "Generator L_G"],
        [
            ["Standard GAN", "−E[log D(x)] − E[log(1−D(G(z)))]", "−E[log D(G(z))]"],
            ["LSGAN", "0.5E[(D(x)−1)²] + 0.5E[D(G(z))²]", "0.5E[(D(G(z))−1)²]"],
            ["WGAN", "−E[D(x)] + E[D(G(z))] (clip)", "−E[D(G(z))]"],
            ["WGAN-GP", "L_D^GP", "−E[D(G(z))]"],
            ["Hinge", "L_D^hinge", "−E[D(G(z))]"],
            ["HWGP-GAN", "α·L_D^GP + (1−α)·L_D^hinge", "−E[D(G(z))]"],
        ],
        [0.82, 1.55, 0.98], font_pt=6.8, rev_caption=False, highlighted=highlighted,
    )

    add_subsec(doc, "D. What the Shared Generator Objective Implies")
    add_para(doc, [
        ("Proposition 1. ", True, False, False),
        ("For any fixed critic D, the generator gradient under L_G = −E_z[D(G_θ(z))] is ∇_θ L_G = −E_z[J_θ G_θ(z)^T ∇_x D(G_θ(z))] and does not contain α explicitly.", False, True, False),
    ], space_after=2, highlighted=highlighted)
    add_para(doc, [
        ("Proof. ", True, True, False),
        ("L_G in Eq. (7) does not depend on α; the result follows directly by the chain rule.", False, False, False),
    ], space_after=2, highlighted=highlighted)
    add_para(doc, [
        ("This proposition is deliberately modest: (i) α still shapes generator updates indirectly through the critic that minimises L_D(α), ", False, False, False),
        ("so Eq. (7) does not prove that generator gradients are non-vanishing or that training is unconditionally stable", False, False, True),
        ("; (ii) the gradient penalty is a soft regulariser rather than an exact 1-Lipschitz constraint, with effective weight αλ (0.5λ = 5 at α = 0.5, vanishing at α = 0); and (iii) the two critic terms differ in scale and curvature. We therefore treat α sensitivity as an empirical question (Section IV-B).", False, False, False),
    ], highlighted=highlighted)

    add_subsec(doc, "E. Matched Training Protocol")
    add_para(doc, [
        ("Every loss shares identical optimisation: ", False, False, False),
        ("Adam with β = (0.5, 0.999), learning rate 2×10⁻⁴ for both G and D, n_critic = 1 critic update per generator update, InstanceNorm2d in D, and no spectral normalisation", False, False, True),
        (". WGAN clips discriminator backbone weights to [−0.01, 0.01]; WGAN-GP and HWGP-GAN use λ = 10. Batch sizes are 128 (CIFAR-10", False, False, False),
        (", CelebA" if include_celeba else "", False, False, True),
        ("), 64 (EuroSAT), and 32 (CheXpert). Training runs for 100 epochs on CIFAR-10 (3 seeds), 150 epochs on EuroSAT (3 seeds), 60 epochs on CheXpert (1 seed)", False, False, False),
        (", and 40–100 epochs on CelebA (1–2 completed seeds)" if include_celeba else "", False, False, True),
        (" on a single NVIDIA H100 GPU.", False, False, False),
    ], highlighted=highlighted)

    add_subsec(doc, "F. Evaluation and Statistics")
    ref_incep = "[24]" if include_celeba else "[23]"
    ref_pool = "[25]" if include_celeba else "[24]"
    ref_pr = "[26]" if include_celeba else "[25]"
    add_para(doc, [
        (f"FID {ref_incep} is computed from Inception-v3 pool-3 features {ref_pool} using ", False, False, False),
        ("10,000 generated images against 10,000 real training images at the final checkpoint", False, False, True),
        (" (no best-checkpoint cherry-picking). Because of 32×32/64×64 resolution and 10,000-sample size, FID values are not directly comparable with 50,000-sample published numbers. ", False, False, False),
        (f"Precision and recall {ref_pr} use k = 3 nearest neighbours over 2,048 feature vectors. Mode variance reports intra-batch pixel-space variance Var(G(z)) over normalised outputs G(z) ∈ [−1, 1]. Training stability is measured numerically as TS = σ_FID / μ_FID over the last five evaluation checkpoints. On multi-seed datasets, we report mean ± sample s.d. and compare HWGP-GAN (α = 0.5) via Welch's t-test with Holm correction and Cohen's d.", False, False, False),
    ], highlighted=highlighted)

    # IV. RESULTS
    add_sec(doc, "IV. RESULTS")
    add_subsec(doc, "A. Cross-Domain Quantitative Comparison")
    add_para(doc, [
        ("CIFAR-10 (3 seeds). ", True, False, False),
        ("HWGP-GAN (α=0.5) achieves the lowest mean FID (28.22 ± 2.12) and highest recall (0.381 ± 0.016), ahead of WGAN-GP (32.33 ± 2.84), Hinge (35.20 ± 2.04), Standard GAN (36.95 ± 0.58), LSGAN (38.81 ± 2.84), and WGAN (69.01 ± 4.82) (Table II). Hinge, Standard GAN, and LSGAN achieve higher precision (0.785–0.796) at lower recall (0.272–0.312), whereas WGAN has the highest pixel variance (0.327) alongside the worst FID (69.01) and recall (0.130).", False, False, False),
    ], highlighted=highlighted)
    add_para(doc, [
        ("EuroSAT RGB (3 seeds). ", True, False, False),
        ("HWGP-GAN (α=0.5) again achieves the lowest mean FID (26.23 ± 2.42) and highest recall (0.426 ± 0.020), whereas Standard GAN (218.21 ± 12.55) and Hinge (233.20 ± 3.83) collapse with recall below 0.01 (Table III). Baseline rankings reverse sharply relative to CIFAR-10: Hinge and Standard GAN collapse (recall < 0.01; mode variance 0.023–0.025), whereas gradient-penalised critics prevent collapse and achieve recall 0.372–0.426.", False, False, False),
    ], highlighted=highlighted)
    add_para(doc, [
        ("CheXpert (1 seed, 60 epochs). ", True, False, False),
        ("In a single-seed evaluation (60 epochs, batch size 32), HWGP-GAN (α=0.3 and 0.5) reaches FID 6.38 and 7.03, outperforming LSGAN (9.18), WGAN-GP (12.55), Standard GAN (16.51), Hinge (16.71), and WGAN (66.23) (Table IV). ", False, False, False),
        ("Because ImageNet Inception-v3 features are imperfectly aligned with grayscale radiographs, CheXpert FID magnitudes are lower overall and should not be compared across domains.", False, False, True),
        ("" if include_celeba else " Figs. 2–4 visualise final samples, FID trajectories, and quality–diversity trade-offs across all three domains.", False, False, False),
    ], highlighted=highlighted)

    if include_celeba:
        add_para(doc, [
            ("CelebA (1–2 seeds, 64×64). ", True, False, True),
            ("Across 40-epoch runs (2 seeds for Hinge and HWGP-GAN α ∈ {0.3, 0.5}; single seed for WGAN-GP and α=0.9) plus 100-epoch single-seed baselines, HWGP-GAN (α=0.3 and 0.5) reaches FID 10.21 ± 0.73 and 10.65 ± 0.59 with recall 0.471 and 0.483, outperforming LSGAN (18.92), Hinge (23.52 ± 0.70), Standard GAN (31.60), WGAN (37.03), and WGAN-GP (54.02) (Table V). Figs. 2–4 visualise final samples, FID trajectories, and quality–diversity trade-offs across domains.", False, False, True),
        ], highlighted=highlighted)

    add_ieee_table(
        doc,
        "TABLE II. CIFAR-10 RESULTS (3 SEEDS, MEAN±S.D., 10K FINAL FID)",
        ["Loss", "FID↓", "Prec.↑", "Rec.↑", "ModeVar", "TS↓", "Time (m)"],
        [
            ["Std GAN", "36.95±0.58", ".790±.012", ".310±.015", ".212±.019", "**.034**", "14.1"],
            ["LSGAN", "38.81±2.84", ".785±.028", ".272±.019", ".226±.015", ".043", "**9.8**"],
            ["WGAN", "69.01±4.82", ".676±.022", ".130±.001", "**.327±.039**", ".072", "15.3"],
            ["WGAN-GP", "32.33±2.84", ".719±.045", ".331±.034", ".299±.023", ".106", "23.2"],
            ["Hinge", "35.20±2.04", "**.796±.028**", ".312±.015", ".203±.006", ".036", "15.3"],
            ["HWGP (α=0.3)", "31.08±0.41", ".718±.006", ".351±.019", ".269±.014", ".095", "23.2"],
            ["HWGP (α=0.5)", "**28.22±2.12**", ".716±.002", "**.381±.016**", ".278±.010", ".090", "22.7"],
            ["HWGP (α=0.9)", "30.87±2.54", ".723±.022", ".345±.022", ".262±.021", ".121", "21.2"],
        ],
        [0.68, 0.54, 0.46, 0.46, 0.49, 0.34, 0.38], font_pt=6.2, rev_caption=False, highlighted=highlighted,
    )

    add_ieee_table(
        doc,
        "TABLE III. EUROSAT RGB RESULTS (3 SEEDS, MEAN±S.D., 10K FINAL FID)",
        ["Loss", "FID↓", "Prec.↑", "Rec.↑", "ModeVar", "TS↓", "Time (m)"],
        [
            ["Std GAN", "218.21±12.55", ".613±.101", ".003±.005", ".025±.003", ".060", "40.1"],
            ["LSGAN", "90.25±8.52", "**.804±.046**", ".134±.025", ".055±.005", "**.049**", "38.7"],
            ["WGAN", "71.72±1.60", ".434±.092", ".089±.024", "**.140±.035**", ".050", "37.0"],
            ["WGAN-GP", "27.93±1.58", ".627±.037", ".372±.003", ".119±.018", ".078", "53.5"],
            ["Hinge", "233.20±3.83", ".392±.393", ".007±.010", ".023±.003", ".081", "**26.1**"],
            ["HWGP (α=0.3)", "28.69±1.45", ".660±.025", ".389±.042", ".097±.014", ".050", "31.2"],
            ["HWGP (α=0.5)", "**26.23±2.42**", ".660±.009", "**.426±.020**", ".084±.018", ".071", "31.2"],
            ["HWGP (α=0.9)", "28.05±4.50", ".627±.007", ".390±.047", ".103±.019", ".079", "31.3"],
        ],
        [0.68, 0.56, 0.46, 0.46, 0.48, 0.34, 0.37], font_pt=6.2, rev_caption=False, highlighted=highlighted,
    )

    add_ieee_table(
        doc,
        "TABLE IV. CHEXPERT RESULTS (1 SEED, 60 EPOCHS, BATCH SIZE 32)",
        ["Loss", "FID↓", "Prec.↑", "Rec.↑", "ModeVar"],
        [
            ["Standard GAN", "16.51", "**0.834**", "0.350", "0.288"],
            ["LSGAN", "9.18", "0.795", "0.500", "0.288"],
            ["WGAN", "66.23", "0.197", "0.067", "**0.396**"],
            ["WGAN-GP", "12.55", "0.716", "0.467", "0.320"],
            ["Hinge", "16.71", "0.763", "0.412", "0.292"],
            ["HWGP-GAN (α=0.3)", "**6.38**", "0.757", "**0.547**", "0.312"],
            ["HWGP-GAN (α=0.5)", "7.03", "0.761", "0.538", "0.314"],
        ],
        [1.15, 0.55, 0.55, 0.55, 0.55], font_pt=7.0, rev_caption=False, highlighted=highlighted,
    )

    if include_celeba:
        add_ieee_table(
            doc,
            "TABLE V. CELEBA RESULTS (64×64; 1–2 COMPLETED SEEDS)",
            ["Loss", "Ep. (Seeds)", "FID↓", "Prec.↑", "Rec.↑", "ModeVar", "TS↓"],
            [
                ["Std GAN", "100", "31.60", "**0.805**", "0.260", "0.254", "0.083"],
                ["LSGAN", "100", "18.92", "0.648", "0.391", "0.279", "**0.027**"],
                ["WGAN", "100", "37.03", "0.497", "0.245", "0.374", "0.096"],
                ["WGAN-GP", "40", "54.02", "0.389", "0.093", "**0.435**", "0.391"],
                ["Hinge", "40 (2s)", "23.52±0.70", "0.744±0.023", "0.299±0.041", "0.265", "0.060"],
                ["HWGP (α=0.3)", "40 (2s)", "**10.21±0.73**", "0.721±0.052", "0.471±0.044", "0.347", "0.338"],
                ["HWGP (α=0.5)", "40 (2s)", "10.65±0.59", "0.700±0.001", "**0.483±0.011**", "0.358", "0.337"],
                ["HWGP (α=0.9)", "40", "13.47", "0.744", "0.424", "0.319", "0.421"],
            ],
            [0.68, 0.45, 0.52, 0.46, 0.46, 0.40, 0.38], font_pt=6.2, rev_caption=True, highlighted=highlighted,
        )

    add_fig(doc, figs_dir, "fig_samples_comparison.png", [(
        f"Fig. 2. Qualitative comparison of generated samples (4×4 grids) across all six adversarial objectives and {'four' if include_celeba else 'three'} domains. On EuroSAT, Standard GAN and Hinge collapse to uniform textures, whereas WGAN-GP and HWGP-GAN preserve diverse land-cover structures.",
        False, False, False
    )], width_in=3.32, highlighted=highlighted)
    add_fig(doc, figs_dir, "fig_fid_curves.png", [(
        f"Fig. 3. FID evolution versus epoch (mean ± s.d. over 3 seeds on CIFAR-10 and EuroSAT; single seed on CheXpert{' and CelebA' if include_celeba else ''}; logarithmic vertical scale).",
        False, False, False
    )], width_in=3.32, highlighted=highlighted)
    add_fig(doc, figs_dir, "fig_quality_diversity.png", [
        ("Fig. 4. Final FID versus recall across ", False, False, False),
        (f"{'all four domains' if include_celeba else 'CIFAR-10, EuroSAT RGB, and CheXpert'} (mean ± s.d. where multi-seed; ", False, False, False),
        ("ideal point is the top-left corner: low FID, high recall", False, False, True),
        (").", False, False, False),
    ], width_in=3.32, highlighted=highlighted)

    t_sig = "TABLE VI" if include_celeba else "TABLE V"
    t_alp = "TABLE VII" if include_celeba else "TABLE VI"
    t_cost = "TABLE VIII" if include_celeba else "TABLE VII"
    sig_ref = "Table VI" if include_celeba else "Table V"
    alp_ref = "Table VII" if include_celeba else "Table VI"
    cost_ref = "Table VIII" if include_celeba else "Table VII"

    add_subsec(doc, "B. Significance Tests and Mixing-Weight (α) Ablation")
    add_para(doc, [
        (f"{sig_ref} reports Welch's ", False, False, False),
        ("t", False, True, False),
        ("-tests comparing HWGP-GAN (α = 0.5) with each baseline. On both CIFAR-10 and EuroSAT, HWGP-GAN (α = 0.5) significantly outperforms Standard GAN, LSGAN, WGAN, and Hinge (", False, False, False),
        ("p_Holm ≤ 0.042", False, False, True),
        (" on CIFAR-10; p_Holm ≤ 0.007 on EuroSAT), while its advantage over WGAN-GP (−4.11 and −1.70 FID) ", False, False, False),
        ("is not statistically significant at n = 3 (p_Holm = 0.121 and 0.376)", False, False, True),
        (".", False, False, False),
    ], highlighted=highlighted)
    if include_celeba:
        add_para(doc, [
            (f"{alp_ref} and Fig. 5 vary α ∈ {{0.0, 0.3, 0.5, 0.9, 1.0}}. On CIFAR-10 and EuroSAT, α = 0.5 achieves the lowest mean FID (28.22 and 26.23), while all penalised variants (α ∈ [0.3, 1.0]) remain within ~3 FID of each other; on CheXpert and CelebA, α = 0.3 slightly edges out α = 0.5. Removing the penalty (α = 0.0, pure hinge) causes severe EuroSAT collapse (233.20 FID), indicating that the gradient-penalty component drives stability on structured imagery.", False, False, False),
        ], highlighted=highlighted)
    else:
        add_para(doc, [
            (f"{alp_ref} and Fig. 5 vary α ∈ {{0.0, 0.3, 0.5, 0.9, 1.0}}. On CIFAR-10 and EuroSAT, α = 0.5 achieves the lowest mean FID (28.22 and 26.23), while all penalised variants (α ∈ [0.3, 1.0]) remain within ~3 FID of each other; on CheXpert, α = 0.3 reaches 6.38 vs. 7.03 at α = 0.5. Removing the penalty (α = 0.0, pure hinge) causes severe EuroSAT collapse (233.20 FID), indicating that the gradient-penalty component drives stability on structured imagery.", False, False, False),
        ], highlighted=highlighted)

    add_ieee_table(
        doc,
        f"{t_sig}. HWGP-GAN (α=0.5) VS. BASELINES (ΔFID < 0 FAVOURS HWGP-GAN; WELCH t-TEST, HOLM-ADJUSTED)",
        ["Dataset", "Comparison", "ΔFID", "Cohen's d", "p_Holm"],
        [
            ["CIFAR-10", "vs. WGAN-GP", "−4.11", "−1.64", "0.121"],
            ["CIFAR-10", "vs. Hinge", "−6.98", "−3.36", "0.042"],
            ["CIFAR-10", "vs. Standard GAN", "−8.73", "−5.61", "0.042"],
            ["CIFAR-10", "vs. LSGAN", "−10.59", "−4.22", "0.033"],
            ["CIFAR-10", "vs. WGAN", "−40.79", "−10.96", "0.007"],
            ["EuroSAT", "vs. WGAN-GP", "−1.70", "−0.83", "0.376"],
            ["EuroSAT", "vs. Hinge", "−206.97", "−64.63", "< 0.001"],
            ["EuroSAT", "vs. Standard GAN", "−191.98", "−21.24", "0.003"],
            ["EuroSAT", "vs. LSGAN", "−64.02", "−10.23", "0.007"],
            ["EuroSAT", "vs. WGAN", "−45.49", "−22.15", "< 0.001"],
        ],
        [0.65, 1.00, 0.56, 0.56, 0.58], font_pt=6.8, rev_caption=False, highlighted=highlighted,
    )

    if include_celeba:
        add_ieee_table(
            doc,
            f"{t_alp}. FINAL FID ACROSS MIXING WEIGHT α (0=HINGE, 1=WGAN-GP)",
            ["α", "CIFAR-10 (3s)", "EuroSAT (3s)", "CheXpert (1s, 60 ep)", "CelebA (40 ep)"],
            [
                ["0.0 (Hinge)", "35.20±2.04", "233.20±3.83", "16.71", "23.52±0.70 (2s)"],
                ["0.3", "31.08±0.41", "28.69±1.45", "**6.38**", "**10.21±0.73 (2s)**"],
                ["0.5", "**28.22±2.12**", "**26.23±2.42**", "7.03", "10.65±0.59 (2s)"],
                ["0.9", "30.87±2.54", "28.05±4.50", "–", "13.47 (1s)"],
                ["1.0 (WGAN-GP)", "32.33±2.84", "27.93±1.58", "12.55", "54.02 (1s)"],
            ],
            [0.68, 0.65, 0.68, 0.66, 0.68], font_pt=6.2, rev_caption=False,
            footnote="'–': run not completed within single-GPU wall-time limit.",
            highlighted=highlighted,
        )
    else:
        add_ieee_table(
            doc,
            f"{t_alp}. FINAL FID ACROSS MIXING WEIGHT α (0=HINGE, 1=WGAN-GP)",
            ["α", "CIFAR-10 (3s)", "EuroSAT (3s)", "CheXpert (1s, 60 ep)"],
            [
                ["0.0 (Hinge)", "35.20±2.04", "233.20±3.83", "16.71"],
                ["0.3", "31.08±0.41", "28.69±1.45", "**6.38**"],
                ["0.5", "**28.22±2.12**", "**26.23±2.42**", "7.03"],
                ["0.9", "30.87±2.54", "28.05±4.50", "–"],
                ["1.0 (WGAN-GP)", "32.33±2.84", "27.93±1.58", "12.55"],
            ],
            [0.85, 0.80, 0.85, 0.85], font_pt=6.8, rev_caption=False,
            footnote="'–': run not completed within single-GPU wall-time limit.",
            highlighted=highlighted,
        )

    add_fig(doc, figs_dir, "fig_alpha.png", [(
        f"Fig. 5. Final FID versus mixing weight α across {'all four domains' if include_celeba else 'CIFAR-10, EuroSAT RGB, and CheXpert'} (mean ± s.d. on CIFAR-10 and EuroSAT; logarithmic vertical scale).",
        False, False, False
    )], width_in=3.32, highlighted=highlighted)

    add_subsec(doc, "C. Cost Function Comparison and Computational Cost")
    cost_segs = [
        (f"{cost_ref} and Fig. 6 compare the divergence/margin properties and measured median epoch times under matched n_critic = 1 on an NVIDIA H100. Because WGAN-GP and HWGP-GAN compute second-order mixed derivatives for the gradient penalty, they incur higher per-epoch cost than unpenalised objectives. On CIFAR-10, Hinge takes 9.2 s/epoch (15.3 min total) versus 13.9 s/epoch (23.2 min) for WGAN-GP—", False, False, False),
        ("roughly 1.5× faster rather than 5×, so any 1/5-cost claim is withdrawn", False, False, True),
        (". On EuroSAT, HWGP-GAN (α = 0.5) averages 12.4 s/epoch (31.2 min over 150 epochs), adding negligible overhead relative to pure WGAN-GP while yielding the best FID and recall on both multi-seed datasets. ", False, False, False),
    ]
    if include_celeba:
        cost_segs.append(("On CelebA (162,770 images), earlier 100-epoch runs averaged ≈ 410 s/epoch under shared-storage I/O contention, whereas subsequent 40-epoch runs averaged 87–131 s/epoch (130.7 s/epoch for WGAN-GP).", False, False, True))
    else:
        cost_segs.append(("On CheXpert (191,027 radiographs, batch size 32), data loading dominates per-epoch runtime (≈403–421 s/epoch across all losses).", False, False, False))
    add_para(doc, cost_segs, highlighted=highlighted)

    if include_celeba:
        add_ieee_table(
            doc,
            f"{t_cost}. COST FUNCTION PROPERTIES AND MEDIAN TIME PER EPOCH (S/EPOCH, H100)",
            ["Loss", "Divergence / Margin", "GP", "C10", "ES", "CX", "CelebA"],
            [
                ["Std GAN", "JS Divergence", "No", "8.5", "16.1", "**403.2**", "410.5"],
                ["LSGAN", "Pearson χ²", "No", "**5.9**", "15.6", "421.4", "410.2"],
                ["WGAN", "Wasserstein-1 (clip)", "No", "9.2", "14.8", "405.9", "410.9"],
                ["Hinge", "SVM Margin", "No", "9.2", "**10.5**", "409.8", "236.6"],
                ["WGAN-GP", "Wasserstein-1 (GP)", "Yes", "13.9", "21.4", "408.1", "**130.7**"],
                ["HWGP (0.5)", "Convex WGAN-GP + Hinge", "Yes", "13.8", "12.4", "408.8", "224.8"],
            ],
            [0.64, 0.96, 0.27, 0.34, 0.34, 0.38, 0.42], font_pt=6.0, rev_caption=False, highlighted=highlighted,
        )
    else:
        add_ieee_table(
            doc,
            f"{t_cost}. COST FUNCTION PROPERTIES AND MEDIAN TIME PER EPOCH (S/EPOCH, H100)",
            ["Loss", "Divergence / Margin", "GP", "C10", "ES", "CX"],
            [
                ["Std GAN", "JS Divergence", "No", "8.5", "16.1", "**403.2**"],
                ["LSGAN", "Pearson χ²", "No", "**5.9**", "15.6", "421.4"],
                ["WGAN", "Wasserstein-1 (clip)", "No", "9.2", "14.8", "405.9"],
                ["Hinge", "SVM Margin", "No", "9.2", "**10.5**", "409.8"],
                ["WGAN-GP", "Wasserstein-1 (GP)", "Yes", "13.9", "21.4", "408.1"],
                ["HWGP (0.5)", "Convex WGAN-GP + Hinge", "Yes", "13.8", "12.4", "408.8"],
            ],
            [0.72, 1.07, 0.34, 0.40, 0.40, 0.42], font_pt=6.4, rev_caption=False, highlighted=highlighted,
        )

    add_fig(doc, figs_dir, "fig_cost_comparison.png", [(
        "Fig. 6. Measured median wall-clock time per epoch across loss functions under matched n_critic = 1 and InstanceNorm2d.",
        False, False, False
    )], width_in=3.32, highlighted=highlighted)

    # V. DISCUSSION
    add_sec(doc, "V. DISCUSSION AND LIMITATIONS")
    add_para(doc, [
        ("What the evidence supports. ", True, False, False),
        ("First, baseline rankings are strongly domain-dependent: Hinge and Standard GAN perform competitively on CIFAR-10 (35.20 and 36.95 FID) yet collapse completely on EuroSAT (233.20 and 218.21 FID, recall < 0.01). Second, gradient-penalised critics (WGAN-GP and HWGP-GAN with α ∈ [0.3, 1.0]) prevent EuroSAT collapse and achieve the top FID/recall cluster across domains. Third, HWGP-GAN (α = 0.5) obtains the lowest mean FID on CIFAR-10 and EuroSAT and significantly outperforms all four non-WGAN-GP baselines (p_Holm ≤ 0.042), though its margin over WGAN-GP is not statistically significant at n = 3.", False, False, False),
    ], highlighted=highlighted)
    add_para(doc, [
        ("What the evidence does not support. ", True, False, True),
        ("Because α = 0 removes both the Wasserstein term and the gradient penalty, the current comparison does not separate the contribution of the hinge margin from that of the gradient penalty alone (which requires a decoupled Hinge+GP baseline).", False, False, True),
    ], highlighted=highlighted)
    lim_celeba_note = " and CelebA currently includes 1–2 completed seeds per objective" if include_celeba else ""
    add_para(doc, [
        ("Limitations. ", True, False, False),
        ("(1) ", True, False, False),
        ("Single backbone and resolution: ", False, True, False),
        ("All experiments use one DCGAN architecture at 32×32 and 64×64; results may differ on residual or style-based architectures at higher resolutions. ", False, False, False),
        ("(2) ", True, False, False),
        ("Sample size and statistical power: ", False, True, False),
        (f"Three seeds on CIFAR-10/EuroSAT limit power for small gaps against WGAN-GP, while CheXpert (60 epochs, batch size 32) uses a single seed{lim_celeba_note}. ", False, False, False),
        ("(3) ", True, False, False),
        ("Evaluation metrics: ", False, True, False),
        ("FID and precision/recall use ImageNet-pretrained Inception-v3 features, which are suboptimal for radiographs; 10,000-sample low-resolution FIDs are not comparable to 50,000-sample benchmarks. ", False, False, False),
        ("(4) ", True, False, False),
        ("Modality and clinical scope: ", False, True, False),
        ("EuroSAT uses only the 3 RGB bands rather than 13 multispectral bands, and clinical utility on CheXpert requires downstream pathology classification or radiologist validation. ", False, False, False),
        ("(5) Incomplete decoupling: A standalone Hinge+GP control and separate variation of αλ remain to be evaluated.", False, False, True),
    ], highlighted=highlighted)

    # VI. CONCLUSION
    add_sec(doc, "VI. CONCLUSION AND FUTURE WORK")
    celeba_conc = ", while α ∈ {0.3, 0.5} also achieves the lowest FID on CheXpert (6.38–7.03) and CelebA (10.21–10.65)" if include_celeba else ", while α ∈ {0.3, 0.5} also achieves the lowest single-seed FID on CheXpert (6.38–7.03)"
    add_para(doc, [
        ("Under a matched protocol controlling architecture, critic normalisation (", False, False, False),
        ("InstanceNorm2d", False, False, False),
        ("), and update schedule (n_critic = 1), HWGP-GAN (α = 0.5) attains the lowest mean FID and highest recall on CIFAR-10 (28.22 ± 2.12, recall 0.381) and EuroSAT (26.23 ± 2.42, recall 0.426)", False, False, False),
        (celeba_conc, False, False, True if include_celeba else False),
        (". Gradient regularisation is the primary factor preventing collapse on structured satellite imagery, whereas baseline rankings shift markedly across domains.", False, False, False),
    ], highlighted=highlighted)
    add_para(doc, [
        ("Future Work. ", True, False, True),
        ("Future extensions will: (i) evaluate a decoupled Hinge+GP baseline alongside finer α ∈ {0.1, 0.7} and dynamic annealing schedules α(t): 1 → 0.5 to isolate hinge-margin effects from Lipschitz regularisation; (ii) extend the matched-protocol benchmark to higher-resolution ResNet and StyleGAN backbones (256×256); (iii) incorporate radiograph-specific CheXpert DenseNet-121 feature distances, SSIM, and downstream diagnostic AUC evaluation; and (iv) benchmark full 13-band multispectral EuroSAT synthesis with isolated FLOPs and GPU-memory profiling.", False, False, True),
    ], highlighted=highlighted)

    # REFERENCES
    add_sec(doc, "REFERENCES")
    refs = [
        ('[1] I. J. Goodfellow et al., "Generative adversarial nets," in Proc. Adv. Neural Inf. Process. Syst. (NeurIPS), vol. 27, 2014, pp. 2672-2680.', False),
        ('[2] T. Karras, S. Laine, and T. Aila, "A style-based generator architecture for generative adversarial networks," in Proc. IEEE/CVF CVPR, 2019, pp. 4401-4410.', False),
        ('[3] A. Brock, J. Donahue, and K. Simonyan, "Large scale GAN training for high fidelity natural image synthesis," in Proc. ICLR, 2019.', False),
        ('[4] J.-Y. Zhu et al., "Unpaired image-to-image translation using cycle-consistent adversarial networks," in Proc. IEEE ICCV, 2017, pp. 2223-2232.', False),
        ('[5] X. Yi, E. Walia, and P. Babyn, "Generative adversarial network in medical imaging: A review," Med. Image Anal., vol. 58, Art. no. 101552, 2019.', False),
        ('[6] M. Frid-Adar et al., "GAN-based synthetic medical image augmentation for increased CNN performance in liver lesion classification," Neurocomputing, vol. 321, pp. 321-331, 2018.', False),
        ('[7] P. Helber et al., "EuroSAT: A novel dataset and deep learning benchmark for land use and land cover classification," IEEE J. Sel. Topics Appl. Earth Observ. Remote Sens., vol. 12, no. 7, pp. 2217-2226, Jul. 2019.', False),
        ('[8] O. Adedeji, O. Aremu, and O. Babatunde, "Image augmentation for satellite images," arXiv:2207.14580, 2022.', False),
        ('[9] M. Arjovsky and L. Bottou, "Towards principled methods for training generative adversarial networks," arXiv:1701.04862, 2017.', False),
        ('[10] X. Mao et al., "Least squares generative adversarial networks," in Proc. IEEE ICCV, 2017, pp. 2794-2802.', False),
        ('[11] M. Arjovsky, S. Chintala, and L. Bottou, "Wasserstein generative adversarial networks," in Proc. ICML, vol. 70, 2017, pp. 214-223.', False),
        ('[12] I. Gulrajani et al., "Improved training of Wasserstein GANs," in Proc. NeurIPS, vol. 30, 2017.', False),
        ('[13] J. H. Lim and J. C. Ye, "Geometric GAN," arXiv:1705.02894, 2017.', False),
        ('[14] T. Miyato et al., "Spectral normalization for generative adversarial networks," in Proc. ICLR, 2018.', False),
        ('[15] M. Lucic et al., "Are GANs created equal? A large-scale study," in Proc. NeurIPS, vol. 31, 2018.', False),
        ('[16] K. Kurach et al., "A large-scale study on regularization and normalization in GANs," in Proc. ICML, 2019.', False),
        ('[17] A. Radford, L. Metz, and S. Chintala, "Unsupervised representation learning with deep convolutional generative adversarial networks," in Proc. ICLR, 2016.', False),
        ('[18] L. Mescheder, A. Geiger, and S. Nowozin, "Which training methods for GANs do actually converge?" in Proc. ICML, 2018, pp. 3481-3490.', False),
        ('[19] D. Nie et al., "Medical image synthesis with context-aware generative adversarial networks," in Proc. MICCAI, 2017, pp. 417-425.', False),
        ('[20] J. M. Wolterink et al., "Generative adversarial networks for noise reduction in low-dose CT," IEEE Trans. Med. Imag., vol. 36, no. 12, pp. 2536-2545, Dec. 2017.', False),
        ('[21] A. Krizhevsky, "Learning multiple layers of features from tiny images," Univ. Toronto, Toronto, ON, Canada, Tech. Rep., 2009.', False),
        ('[22] J. Irvin et al., "CheXpert: A large chest radiograph dataset with uncertainty labels and expert comparison," in Proc. AAAI, vol. 33, no. 1, 2019, pp. 590-597.', False),
    ]
    if include_celeba:
        refs.extend([
            ('[23] Z. Liu, P. Luo, X. Wang, and X. Tang, "Deep learning face attributes in the wild," in Proc. IEEE ICCV, 2015, pp. 3730-3738.', True),
            ('[24] M. Heusel et al., "GANs trained by a two time-scale update rule converge to a local Nash equilibrium," in Proc. NeurIPS, vol. 30, 2017.', False),
            ('[25] C. Szegedy et al., "Rethinking the Inception architecture for computer vision," in Proc. IEEE CVPR, 2016, pp. 2818-2826.', False),
            ('[26] T. Kynkaanniemi et al., "Improved precision and recall metric for assessing generative models," in Proc. NeurIPS, vol. 32, 2019.', False),
        ])
    else:
        refs.extend([
            ('[23] M. Heusel et al., "GANs trained by a two time-scale update rule converge to a local Nash equilibrium," in Proc. NeurIPS, vol. 30, 2017.', False),
            ('[24] C. Szegedy et al., "Rethinking the Inception architecture for computer vision," in Proc. IEEE CVPR, 2016, pp. 2818-2826.', False),
            ('[25] T. Kynkaanniemi et al., "Improved precision and recall metric for assessing generative models," in Proc. NeurIPS, vol. 32, 2019.', False),
        ])
    for rtxt, is_rev in refs:
        add_para(doc, [(rtxt, False, False, is_rev)], space_before=0, space_after=2, size=8.0, highlighted=highlighted)

    doc.save(out_path)
    print(f"Saved {out_path} ({os.path.getsize(out_path)} bytes)")


if __name__ == "__main__":
    scratch_base = r"C:\Users\sans\.gemini\antigravity\scratch\gan_bench_hpc"
    build_two_col_paper(os.path.join(scratch_base, "CelebA_Paper_Highlighted_2Col.docx"), include_celeba=True, highlighted=True)
    build_two_col_paper(os.path.join(scratch_base, "CelebA_Paper_Clean_2Col.docx"), include_celeba=True, highlighted=False)
    build_two_col_paper(os.path.join(scratch_base, "NoCelebA_Paper_Highlighted_2Col.docx"), include_celeba=False, highlighted=True)
    build_two_col_paper(os.path.join(scratch_base, "NoCelebA_Paper_Clean_2Col.docx"), include_celeba=False, highlighted=False)
