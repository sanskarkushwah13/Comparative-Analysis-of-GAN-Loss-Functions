"""Generate an academic 12-slide widescreen PowerPoint deck (.pptx) for:
'A Novel Hybrid GAN Loss Function, Cross-Domain Evaluation & Thereof'

Embeds verified paper tables, equations, execution pipeline, epoch rationale,
limitations, future work, and aspect-ratio-safe figures from paper_hpc/figs/.
"""
import os
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

FIGS = r"C:\Users\sans\.gemini\antigravity\scratch\gan_bench_hpc\paper_hpc\figs"

# Clean Academic Palette (Navy + RoyalBlue + White/Slate)
NAVY = RGBColor(0x0F, 0x27, 0x44)
ROYAL = RGBColor(0x2B, 0x5B, 0xB5)
BLUE_LIGHT = RGBColor(0xEE, 0xF3, 0xFB)
SLATE_BG = RGBColor(0xF6, 0xF8, 0xFB)
BORDER_GRAY = RGBColor(0xD0, 0xD7, 0xE2)
TEXT_DARK = RGBColor(0x1A, 0x1F, 0x2C)
TEXT_MUTED = RGBColor(0x52, 0x5E, 0x70)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREEN_ACCENT = RGBColor(0x16, 0x65, 0x34)
AMBER_BG = RGBColor(0xFF, 0xF7, 0xED)
AMBER_TXT = RGBColor(0x9A, 0x34, 0x12)

FONT_MAIN = "Calibri"


def add_header(slide, title_text, subtitle_text, slide_num, total_slides=12):
    # Top navy bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.88))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    # Thin RoyalBlue accent strip
    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0.88), Inches(13.333), Inches(0.05))
    strip.fill.solid()
    strip.fill.fore_color.rgb = ROYAL
    strip.line.fill.background()

    # Title
    tb = slide.shapes.add_textbox(Inches(0.5), Inches(0.10), Inches(11.6), Inches(0.45))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title_text
    r.font.name = FONT_MAIN
    r.font.size = Pt(22)
    r.font.bold = True
    r.font.color.rgb = WHITE

    # Subtitle
    tb2 = slide.shapes.add_textbox(Inches(0.5), Inches(0.52), Inches(11.6), Inches(0.30))
    tf2 = tb2.text_frame
    tf2.margin_left = tf2.margin_top = tf2.margin_right = tf2.margin_bottom = 0
    p2 = tf2.paragraphs[0]
    r2 = p2.add_run()
    r2.text = subtitle_text
    r2.font.name = FONT_MAIN
    r2.font.size = Pt(12)
    r2.font.color.rgb = RGBColor(0xC9, 0xD8, 0xF0)

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.5), Inches(7.16), Inches(10.0), Inches(0.25))
    ft_p = ft.text_frame.paragraphs[0]
    ft_r = ft_p.add_run()
    ft_r.text = "HWGP-GAN & Cross-Domain Loss Benchmark  |  Dept. of CSE, NIT Srinagar"
    ft_r.font.name = FONT_MAIN
    ft_r.font.size = Pt(9.5)
    ft_r.font.color.rgb = TEXT_MUTED

    pn = slide.shapes.add_textbox(Inches(11.8), Inches(7.16), Inches(1.03), Inches(0.25))
    pn_p = pn.text_frame.paragraphs[0]
    pn_p.alignment = PP_ALIGN.RIGHT
    pn_r = pn_p.add_run()
    pn_r.text = f"{slide_num} / {total_slides}"
    pn_r.font.name = FONT_MAIN
    pn_r.font.size = Pt(10)
    pn_r.font.bold = True
    pn_r.font.color.rgb = ROYAL


def add_card(slide, left, top, width, height, title=None, bg=SLATE_BG, border=BORDER_GRAY, title_color=NAVY):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.adjustments[0] = 0.02
    box.fill.solid()
    box.fill.fore_color.rgb = bg
    if border:
        box.line.color.rgb = border
        box.line.width = Pt(1)
    else:
        box.line.fill.background()

    if title:
        tb = slide.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.12), Inches(width - 0.36), Inches(0.35))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
        p = tf.paragraphs[0]
        r = p.add_run()
        r.text = title
        r.font.name = FONT_MAIN
        r.font.size = Pt(14)
        r.font.bold = True
        r.font.color.rgb = title_color
    return box


def add_bullets(slide, left, top, width, height, items, font_size=12, space_after=6):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.15
        if isinstance(item, tuple):
            lead, body = item
            r0 = p.add_run()
            r0.text = f"• {lead} "
            r0.font.name = FONT_MAIN
            r0.font.size = Pt(font_size)
            r0.font.bold = True
            r0.font.color.rgb = NAVY

            r1 = p.add_run()
            r1.text = body
            r1.font.name = FONT_MAIN
            r1.font.size = Pt(font_size)
            r1.font.color.rgb = TEXT_DARK
        else:
            r = p.add_run()
            r.text = f"• {item}"
            r.font.name = FONT_MAIN
            r.font.size = Pt(font_size)
            r.font.color.rgb = TEXT_DARK
    return tb


def add_fitted_image(slide, img_name, left, top, max_w, max_h):
    path = os.path.join(FIGS, img_name)
    with Image.open(path) as im:
        iw, ih = im.size
    ratio = iw / ih
    w = max_w
    h = w / ratio
    if h > max_h:
        h = max_h
        w = h * ratio
    dx = left + (max_w - w) / 2.0
    dy = top + (max_h - h) / 2.0
    slide.shapes.add_picture(path, Inches(dx), Inches(dy), width=Inches(w), height=Inches(h))


def add_table(slide, left, top, width, headers, rows, col_widths, font_size=10.0, row_h=0.32, highlight_rows=None):
    highlight_rows = set(highlight_rows or [])
    n_rows = 1 + len(rows)
    n_cols = len(headers)
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(row_h * n_rows))
    tbl = shape.table
    for i, cw in enumerate(col_widths):
        tbl.columns[i].width = Inches(cw)

    # Header
    for c_i, h in enumerate(headers):
        cell = tbl.cell(0, c_i)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = cell.margin_right = Pt(4)
        cell.margin_top = cell.margin_bottom = Pt(2)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if c_i == 0 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h
        r.font.name = FONT_MAIN
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = WHITE

    # Rows
    for r_i, row in enumerate(rows):
        is_hl = r_i in highlight_rows
        bg = BLUE_LIGHT if is_hl else (WHITE if r_i % 2 == 0 else SLATE_BG)
        for c_i, val in enumerate(row):
            cell = tbl.cell(r_i + 1, c_i)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = cell.margin_right = Pt(4)
            cell.margin_top = cell.margin_bottom = Pt(2)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c_i == 0 else PP_ALIGN.CENTER
            is_bold = val.startswith("**") and val.endswith("**")
            clean = val[2:-2] if is_bold else val
            r = p.add_run()
            r.text = clean
            r.font.name = FONT_MAIN
            r.font.size = Pt(font_size)
            r.font.bold = is_bold or (is_hl and c_i == 0)
            r.font.color.rgb = ROYAL if (is_hl and is_bold) else (NAVY if is_hl else TEXT_DARK)
    return shape


def build_deck(out_path):
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ------------------------------------------------------------------
    # SLIDE 1: TITLE SLIDE
    # ------------------------------------------------------------------
    s1 = prs.slides.add_slide(blank)
    # Full navy header panel
    hdr = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(4.15))
    hdr.fill.solid()
    hdr.fill.fore_color.rgb = NAVY
    hdr.line.fill.background()

    accent = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(4.15), Inches(13.333), Inches(0.08))
    accent.fill.solid()
    accent.fill.fore_color.rgb = ROYAL
    accent.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.85), Inches(0.85), Inches(11.6), Inches(1.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    r = p.add_run()
    r.text = "A Novel Hybrid GAN Loss Function,\nCross-Domain Evaluation & Thereof"
    r.font.name = FONT_MAIN
    r.font.size = Pt(34)
    r.font.bold = True
    r.font.color.rgb = WHITE

    sub = s1.shapes.add_textbox(Inches(0.85), Inches(2.55), Inches(11.6), Inches(1.2))
    stf = sub.text_frame
    stf.word_wrap = True
    sp1 = stf.paragraphs[0]
    sr1 = sp1.add_run()
    sr1.text = "Controlled Evaluation of Standard, LSGAN, WGAN, WGAN-GP, Hinge, and HWGP-GAN"
    sr1.font.name = FONT_MAIN
    sr1.font.size = Pt(17)
    sr1.font.color.rgb = RGBColor(0xB8, 0xCE, 0xEC)

    sp2 = stf.add_paragraph()
    sp2.space_before = Pt(16)
    sr2 = sp2.add_run()
    sr2.text = "Sanskar Kushwah  •  Tawseef Ayoub Shaikh  •  Mohammad Yaseen Mir\nDepartment of Computer Science & Engineering, NIT Srinagar, J&K, India"
    sr2.font.name = FONT_MAIN
    sr2.font.size = Pt(14)
    sr2.font.color.rgb = WHITE

    # Bottom 4 summary cards on Slide 1
    kpis = [
        ("4 Visual Domains", "CIFAR-10, EuroSAT (RGB),\nCheXpert, CelebA"),
        ("6 Losses + Alpha", "5 Baselines + HWGP-GAN\n(alpha in {0.3, 0.5, 0.9})"),
        ("Confound-Free Setup", "InstanceNorm2d in Critic,\nAdam lr=2e-4, n_critic=1"),
        ("Strict Verification", "10k Final-Epoch FID, P&R,\nTS, Holm Welch t-Tests"),
    ]
    for idx, (k_t, k_b) in enumerate(kpis):
        x = 0.85 + idx * 2.95
        add_card(s1, x, 4.65, 2.75, 1.85, title=k_t, bg=SLATE_BG, border=BORDER_GRAY, title_color=ROYAL)
        tb_k = s1.shapes.add_textbox(Inches(x + 0.18), Inches(5.15), Inches(2.4), Inches(1.2))
        tf_k = tb_k.text_frame
        tf_k.word_wrap = True
        pk = tf_k.paragraphs[0]
        rk = pk.add_run()
        rk.text = k_b
        rk.font.name = FONT_MAIN
        rk.font.size = Pt(13)
        rk.font.color.rgb = TEXT_DARK

    ft1 = s1.shapes.add_textbox(Inches(0.85), Inches(6.85), Inches(11.6), Inches(0.35))
    rft = ft1.text_frame.paragraphs[0].add_run()
    rft.text = "Code & Paper: github.com/sanskarkushwah13/Comparative-Analysis-of-GAN-Loss-Functions  |  Hardware: NVIDIA H100 (NIT Srinagar HPC)"
    rft.font.name = FONT_MAIN
    rft.font.size = Pt(11)
    rft.font.color.rgb = TEXT_MUTED

    # ------------------------------------------------------------------
    # SLIDE 2: PROBLEM STATEMENT & CONFOUND RESOLUTION
    # ------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "1. Problem Statement & Why Controlled Evaluation Matters",
               "Removing architectural, normalisation, and checkpoint-selection confounds", 2)

    add_card(s2, 0.5, 1.2, 5.95, 4.45, title="Flaws in Prior GAN Loss Comparisons", bg=SLATE_BG, title_color=AMBER_TXT)
    add_bullets(s2, 0.7, 1.72, 5.55, 3.7, [
        ("Asymmetric Critic Normalisation:", "Applying Spectral Normalization or TTUR only to Wasserstein/Hinge objectives hides true loss behaviour."),
        ("BatchNorm + Gradient Penalty Clash:", "BatchNorm correlates samples inside a batch, breaking interpolation-based 1-Lipschitz penalty estimation."),
        ("Checkpoint Cherry-Picking:", "Reporting best-observed FID across epochs exaggerates unstable objectives that later diverge."),
        ("Narrow Domain Testing:", "Natural-image rankings (CIFAR-10) fail to predict collapse on structured remote sensing or medical imagery."),
    ], font_size=13, space_after=10)

    add_card(s2, 6.85, 1.2, 5.98, 4.45, title="Our Confound-Free Benchmark Controls", bg=BLUE_LIGHT, border=ROYAL, title_color=NAVY)
    add_bullets(s2, 7.05, 1.72, 5.58, 3.7, [
        ("Uniform Critic Normalisation:", "InstanceNorm2d(affine=True) applied identically to all 6 losses; zero spectral normalization."),
        ("Matched Optimization:", "Adam (lr = 2e-4, beta = (0.5, 0.999)), n_critic = 1 update per generator step across every loss."),
        ("Unbiased Final-Epoch Metrics:", "10,000 generated vs. 10,000 real images at the final checkpoint (plus ModeVar & TS)."),
        ("Statistical Rigor:", "3 random seeds (CIFAR-10, EuroSAT), Welch t-tests with Holm correction and Cohen's d."),
    ], font_size=13, space_after=10)

    add_card(s2, 0.5, 5.85, 12.33, 1.05, bg=NAVY, border=None)
    tb_q = s2.shapes.add_textbox(Inches(0.75), Inches(6.02), Inches(11.8), Inches(0.75))
    tf_q = tb_q.text_frame
    tf_q.word_wrap = True
    pq = tf_q.paragraphs[0]
    rq = pq.add_run()
    rq.text = "Core Question: When architecture, normalisation, and update schedule are strictly matched across 4 distinct domains, which loss avoids collapse and achieves the best fidelity–diversity trade-off?"
    rq.font.name = FONT_MAIN
    rq.font.size = Pt(14)
    rq.font.bold = True
    rq.font.color.rgb = WHITE

    # ------------------------------------------------------------------
    # SLIDE 3: KEY CONTRIBUTIONS & EVALUATION SUITE
    # ------------------------------------------------------------------
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "2. Paper Contributions & Evaluation Suite",
               "What is inside the manuscript & how every model is scored", 3)

    contribs = [
        ("Contribution 1\nCross-Domain Benchmark",
         ["Unified DCGAN backbone across 4 modalities: natural objects (CIFAR-10), satellite RGB (EuroSAT), chest X-rays (CheXpert), and faces (CelebA).",
          "Raw scalar critic logit with zero sigmoid/SN confounds."]),
        ("Contribution 2\nMulti-Seed Statistics",
         ["3 seeds on CIFAR-10 & EuroSAT; 1 seed on CheXpert (60 ep); 1–2 completed seeds on CelebA.",
          "10k FID, k=3 Precision & Recall (2,048 feats), pixel ModeVar, TS, wall-clock cost, Holm Welch t-tests."]),
        ("Contribution 3\nHWGP-GAN & Candid Analysis",
         ["Convex interpolation of WGAN-GP and Hinge critic losses (alpha in [0, 1]) sharing L_G = -E[D(G(z))].",
          "5-point alpha ablation, Proposition 1 with honest caveats, and full limitations."]),
    ]
    for idx, (ct, citems) in enumerate(contribs):
        x = 0.5 + idx * 4.18
        add_card(s3, x, 1.2, 3.98, 3.7, title=ct, bg=SLATE_BG, border=ROYAL if idx == 2 else BORDER_GRAY, title_color=NAVY)
        add_bullets(s3, x + 0.18, 1.92, 3.62, 2.8, citems, font_size=12.5, space_after=10)

    add_card(s3, 0.5, 5.15, 12.33, 1.75, title="Evaluation Metrics Recorded in log.csv & Aggregated via aggregate.py", bg=BLUE_LIGHT, border=ROYAL)
    add_bullets(s3, 0.7, 5.62, 11.9, 1.2, [
        ("FID (10k final):", "Inception-v3 pool-3 distance at final epoch (lower better). Note: 32/64px 10k FID differs from 50k baselines."),
        ("Precision & Recall (k=3):", "Quality (Precision ↑) vs. coverage/diversity (Recall ↑) over 2,048 Inception features."),
        ("ModeVar & TS:", "ModeVar = Var(G(z)) in [-1, 1]; Training Stability TS = sigma_FID / mu_FID across last 5 checkpoints (lower = steadier)."),
    ], font_size=11.5, space_after=4)

    # ------------------------------------------------------------------
    # SLIDE 4: ARCHITECTURE & HPC PIPELINE
    # ------------------------------------------------------------------
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "3. Unified DCGAN Architecture & HPC Execution Flow",
               "Identical 3.58M-param Generator & 2.77M-param Critic across all runs (NIT Srinagar NVIDIA H100)", 4)

    add_card(s4, 0.5, 1.2, 6.25, 5.7, title="Fig. 1. Unified DCGAN Backbone (64×64 / 32×32)", bg=WHITE, border=BORDER_GRAY)
    add_fitted_image(s4, "arch.jpg", 0.65, 1.68, 5.95, 5.05)

    add_card(s4, 6.95, 1.2, 5.88, 2.6, title="Model Details (train.py)", bg=SLATE_BG)
    add_bullets(s4, 7.15, 1.68, 5.48, 2.0, [
        ("Generator (3,576,704 params):", "z in R^100 -> ConvTranspose2d(4x4) + BatchNorm2d + ReLU -> Tanh output in [-1, 1]."),
        ("Critic (2,765,568 params):", "Strided Conv2d + LeakyReLU(0.2) + InstanceNorm2d(affine=True) -> raw logit."),
        ("Strict Fairness:", "No Spectral Norm; WGAN clips only backbone weights to [-0.01, 0.01]."),
    ], font_size=11.5, space_after=6)

    add_card(s4, 6.95, 3.98, 5.88, 2.92, title="End-to-End HPC Execution Pipeline", bg=BLUE_LIGHT, border=ROYAL)
    add_bullets(s4, 7.15, 4.46, 5.48, 2.35, [
        ("1. make_jobs.py:", "Generates reproducible matrix (dataset x loss/alpha x seed) -> jobs.txt."),
        ("2. slurm_array.sh:", "Runs jobs on H100 GPU (shortq, 32GB RAM, 24h wall limit) via train.py."),
        ("3. missing_jobs.py:", "Audits log.csv epochs and flags incomplete/timed-out runs."),
        ("4. aggregate.py:", "Computes mean ± std, TS, Holm Welch t-tests -> LaTeX tables."),
        ("5. make_paper_figs.py:", "Builds sample grids, FID curves, P-R scatter, alpha & cost plots."),
    ], font_size=11.2, space_after=5)

    # ------------------------------------------------------------------
    # SLIDE 5: DATASETS & WHY THESE EPOCH COUNTS
    # ------------------------------------------------------------------
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "4. Datasets, Preprocessing & Rationale Behind Epoch Counts",
               "Balancing generator update budgets against 24-hour H100 SLURM queue limits", 5)

    add_table(
        s5, 0.5, 1.25, 12.33,
        ["Dataset", "Train Images", "Size", "Batch", "Epochs", "Gen. Updates", "Time / Run", "Why This Epoch & Seed Count"],
        [
            ["CIFAR-10 [21]", "50,000", "32×32", "128", "100 (3s)", "~39,000", "10–23 min", "Fast runtime; full 3-seed convergence easily within queue limit"],
            ["EuroSAT RGB [7]", "27,000", "64×64", "64", "150 (3s)", "~63,150", "26–54 min", "Smaller 27k dataset + flips; extra epochs ensure texture convergence"],
            ["CheXpert [22]", "191,027", "64×64", "32", "60 (1s)", "~358,140", "~5.3–7.9 hrs", "191k imgs @ bs=32 -> ~408 s/ep; 100 ep or 3s hits 24h shortq wall cap"],
            ["CelebA [23]", "162,770", "64×64", "128", "40–100 (1–2s)", "~51k–127k", "1.4–11.4 hrs", "Earlier 100 ep ~410 s/ep (I/O load); 40 ep gives ~51k updates cleanly"],
        ],
        [1.45, 1.10, 0.72, 0.68, 1.00, 1.25, 1.15, 4.98],
        font_size=10.5, row_h=0.58, highlight_rows={2, 3},
    )

    add_card(s5, 0.5, 4.35, 6.0, 2.55, title="Pre-processing & Unconditional Rules", bg=SLATE_BG)
    add_bullets(s5, 0.7, 4.82, 5.6, 1.95, [
        ("CIFAR-10:", "Native 32×32 RGB across 10 object classes."),
        ("EuroSAT (RGB):", "Only 3 visible RGB bands used (13-band multispectral tensor NOT used) + H/V flips."),
        ("CheXpert:", "Frontal chest X-rays resized to 64×64 RGB; strictly unconditional (no pathology labels used)."),
        ("CelebA:", "162,770 train faces centre-cropped 178×178 -> 64×64; all normalized to [−1, 1]."),
    ], font_size=11.5, space_after=5)

    add_card(s5, 6.75, 4.35, 6.08, 2.55, title="Why Not 100–150 Epochs Everywhere?", bg=AMBER_BG, border=ROYAL, title_color=NAVY)
    add_bullets(s5, 6.95, 4.82, 5.68, 1.95, [
        ("Update Count vs. Epoch Count:", "At 40 epochs (bs=128), CelebA performs ~50,840 G-updates (more than CIFAR-10's ~39,000 updates in 100 epochs)."),
        ("CheXpert I/O Bottleneck:", "At ~5,969 batches/epoch (bs=32), 60 epochs already takes ~7.9h for HWGP-GAN; CheXpert alpha=0.9 timed out under single-GPU wall limits."),
        ("Fairness Maintained:", "All reported metrics use final checkpoints—never earlier best-epoch snapshots."),
    ], font_size=11.5, space_after=5)

    # ------------------------------------------------------------------
    # SLIDE 6: OBJECTIVES, HWGP-GAN FORMULA & PROPOSITION 1
    # ------------------------------------------------------------------
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "5. Objectives, HWGP-GAN Formulation & Theoretical Caveats",
               "Convex interpolation in the critic with a shared generator objective & candid analysis", 6)

    add_table(
        s6, 0.5, 1.22, 6.4,
        ["Loss", "Critic Objective L_D", "Generator L_G"],
        [
            ["Standard GAN", "−E[log D(x)] − E[log(1−D(G(z)))]", "−E[log D(G(z))]"],
            ["LSGAN", "0.5 E[(D(x)−1)²] + 0.5 E[D(G(z))²]", "0.5 E[(D(G(z))−1)²]"],
            ["WGAN", "−E[D(x)] + E[D(G(z))]  (clip ±0.01)", "−E[D(G(z))]"],
            ["WGAN-GP", "E[D(G(z))] − E[D(x)] + λ GP", "−E[D(G(z))]"],
            ["Hinge", "E[max(0,1−D(x))] + E[max(0,1+D(G(z)))]", "−E[D(G(z))]"],
            ["**HWGP-GAN**", "**α·L_D^GP + (1−α)·L_D^hinge  (λ=10)**", "**−E[D(G(z))]**"],
        ],
        [1.45, 3.30, 1.65],
        font_size=10.5, row_h=0.43, highlight_rows={5},
    )

    add_card(s6, 0.5, 4.45, 6.4, 2.45, title="Hybrid Interpolation Limits & Control", bg=BLUE_LIGHT, border=ROYAL)
    add_bullets(s6, 0.7, 4.92, 6.0, 1.85, [
        ("α = 1.0 -> Pure WGAN-GP:", "Enforces 1-Lipschitz soft gradient penalty (effective weight λ = 10)."),
        ("α = 0.0 -> Unpenalised Hinge:", "SVM-margin critic with zero gradient penalty (collapses on EuroSAT)."),
        ("α in {0.3, 0.5, 0.9}:", "Combines Lipschitz smoothness with hinge saturation to stabilise gradients."),
    ], font_size=12, space_after=7)

    add_card(s6, 7.15, 1.22, 5.68, 5.68, title="Section III-D: What Shared L_G Implies (Proposition 1)", bg=SLATE_BG, border=NAVY)
    add_bullets(s6, 7.35, 1.75, 5.28, 5.0, [
        ("Proposition 1:", "For any fixed critic D, grad_theta L_G = −E_z[ J_theta G(z)^T grad_x D(G(z)) ] does NOT explicitly contain alpha."),
        ("Why This Claim Is Deliberately Modest:", ""),
        ("(i) Indirect Coupling:", "alpha still shapes G updates indirectly because D itself is trained to minimise L_D(alpha); Eq. (7) does NOT prove unconditional stability."),
        ("(ii) Soft Regulariser:", "Gradient penalty is a soft penalty rather than an exact 1-Lipschitz guarantee; effective weight is alpha*lambda (= 5 at alpha=0.5)."),
        ("(iii) Scale & Curvature Mismatch:", "Wasserstein score difference is unbounded/linear while Hinge is bounded/piecewise linear -> alpha is treated empirically."),
    ], font_size=12, space_after=8)

    # ------------------------------------------------------------------
    # SLIDE 7: MULTI-SEED RESULTS (CIFAR-10 & EUROSAT)
    # ------------------------------------------------------------------
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "6. Multi-Seed Quantitative Results: CIFAR-10 & EuroSAT (3 Seeds)",
               "Mean ± sample s.d. at 10,000-sample final checkpoint — ranking reversal & EuroSAT collapse", 7)

    add_table(
        s7, 0.45, 1.25, 6.05,
        ["CIFAR-10 Loss", "FID↓", "Prec.↑", "Rec.↑", "TS↓", "Min"],
        [
            ["Std GAN", "36.95±0.58", ".790±.012", ".310±.015", "**.034**", "14.1"],
            ["LSGAN", "38.81±2.84", ".785±.028", ".272±.019", ".043", "**9.8**"],
            ["WGAN", "69.01±4.82", ".676±.022", ".130±.001", ".072", "15.3"],
            ["WGAN-GP", "32.33±2.84", ".719±.045", ".331±.034", ".106", "23.2"],
            ["Hinge", "35.20±2.04", "**.796±.028**", ".312±.015", ".036", "15.3"],
            ["HWGP (0.3)", "31.08±0.41", ".718±.006", ".351±.019", ".095", "23.2"],
            ["**HWGP (0.5)**", "**28.22±2.12**", ".716±.002", "**.381±.016**", ".090", "22.7"],
            ["HWGP (0.9)", "30.87±2.54", ".723±.022", ".345±.022", ".121", "21.2"],
        ],
        [1.40, 1.15, 0.98, 0.98, 0.72, 0.82],
        font_size=10.0, row_h=0.45, highlight_rows={6},
    )

    add_table(
        s7, 6.80, 1.25, 6.08,
        ["EuroSAT Loss", "FID↓", "Prec.↑", "Rec.↑", "TS↓", "Min"],
        [
            ["Std GAN", "218.21±12.55", ".613±.101", ".003±.005", ".060", "40.1"],
            ["LSGAN", "90.25±8.52", "**.804±.046**", ".134±.025", "**.049**", "38.7"],
            ["WGAN", "71.72±1.60", ".434±.092", ".089±.024", ".050", "37.0"],
            ["WGAN-GP", "27.93±1.58", ".627±.037", ".372±.003", ".078", "53.5"],
            ["Hinge", "233.20±3.83", ".392±.393", ".007±.010", ".081", "**26.1**"],
            ["HWGP (0.3)", "28.69±1.45", ".660±.025", ".389±.042", ".050", "31.2"],
            ["**HWGP (0.5)**", "**26.23±2.42**", ".660±.009", "**.426±.020**", ".071", "31.2"],
            ["HWGP (0.9)", "28.05±4.50", ".627±.007", ".390±.047", ".079", "31.3"],
        ],
        [1.40, 1.22, 0.98, 0.98, 0.68, 0.82],
        font_size=10.0, row_h=0.45, highlight_rows={6},
    )

    add_card(s7, 0.45, 5.45, 12.43, 1.45, title="Key Cross-Domain Finding: Baseline Rankings Reverse Completely", bg=BLUE_LIGHT, border=ROYAL)
    add_bullets(s7, 0.65, 5.90, 12.0, 0.9, [
        ("CIFAR-10:", "Hinge (35.20) & Standard GAN (36.95) perform well in FID & Precision (0.790–0.796), while HWGP-GAN (α=0.5) achieves best FID (28.22) & Recall (0.381)."),
        ("EuroSAT Collapse:", "Without gradient penalty, Standard GAN (218.21, Rec 0.003) & Hinge (233.20, Rec 0.007) collapse; HWGP-GAN (α=0.5) gives best FID (26.23) & Recall (0.426)."),
    ], font_size=11.5, space_after=4)

    # ------------------------------------------------------------------
    # SLIDE 8: CHEXPERT & CELEBA RESULTS
    # ------------------------------------------------------------------
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "7. Medical & Facial Synthesis: CheXpert (60 Ep) & CelebA (1–2 Seeds)",
               "HWGP-GAN (alpha in {0.3, 0.5}) reaches lowest FID across both high-volume 64×64 domains", 8)

    add_table(
        s8, 0.45, 1.25, 5.85,
        ["CheXpert (1s, 60ep)", "FID↓", "Prec.↑", "Rec.↑", "MV"],
        [
            ["Standard GAN", "16.51", "**0.834**", "0.350", "0.288"],
            ["LSGAN", "9.18", "0.795", "0.500", "0.288"],
            ["WGAN", "66.23", "0.197", "0.067", "**0.396**"],
            ["WGAN-GP", "12.55", "0.716", "0.467", "0.320"],
            ["Hinge", "16.71", "0.763", "0.412", "0.292"],
            ["**HWGP (α=0.3)**", "**6.38**", "0.757", "**0.547**", "0.312"],
            ["HWGP (α=0.5)", "7.03", "0.761", "0.538", "0.314"],
        ],
        [1.85, 0.95, 1.00, 1.00, 1.05],
        font_size=10.5, row_h=0.45, highlight_rows={5, 6},
    )

    add_table(
        s8, 6.55, 1.25, 6.33,
        ["CelebA (64×64)", "Ep (Seeds)", "FID↓", "Prec.↑", "Rec.↑", "TS↓"],
        [
            ["Std GAN", "100", "31.60", "**0.805**", "0.260", "0.083"],
            ["LSGAN", "100", "18.92", "0.648", "0.391", "**0.027**"],
            ["WGAN", "100", "37.03", "0.497", "0.245", "0.096"],
            ["WGAN-GP", "40", "54.02", "0.389", "0.093", "0.391"],
            ["Hinge", "40 (2s)", "23.52±0.70", "0.744±0.023", "0.299±0.041", "0.060"],
            ["**HWGP (α=0.3)**", "40 (2s)", "**10.21±0.73**", "0.721±0.052", "0.471±0.044", "0.338"],
            ["HWGP (α=0.5)", "40 (2s)", "10.65±0.59", "0.700±0.001", "**0.483±0.011**", "0.337"],
            ["HWGP (α=0.9)", "40", "13.47", "0.744", "0.424", "0.421"],
        ],
        [1.45, 0.92, 1.15, 1.08, 1.08, 0.65],
        font_size=9.8, row_h=0.42, highlight_rows={5, 6},
    )

    add_card(s8, 0.45, 5.25, 12.43, 1.65, title="Domain-Specific Insights & Methodological Notes", bg=SLATE_BG, border=ROYAL)
    add_bullets(s8, 0.65, 5.72, 12.0, 1.1, [
        ("CheXpert Inception Caveat:", "CheXpert FID magnitudes (6.38–66.23) are lower overall because ImageNet Inception-v3 features are imperfectly aligned with grayscale X-rays — do NOT compare FID across domains."),
        ("CelebA Convergence Advantage:", "Within 40 epochs (~51k updates), HWGP-GAN (α=0.3 & 0.5) reaches 10.21 & 10.65 FID with 0.471–0.483 Recall, strongly beating WGAN-GP (54.02 at 40 ep) and 100-ep baselines."),
    ], font_size=11.5, space_after=5)

    # ------------------------------------------------------------------
    # SLIDE 9: VISUAL EVIDENCE (FIG 2 & FIG 3)
    # ------------------------------------------------------------------
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "8. Visual & Convergence Evidence Across All 4 Domains",
               "Generated 4×4 samples (Fig. 2) and log-scale FID convergence trajectories (Fig. 3)", 9)

    add_card(s9, 0.45, 1.15, 6.2, 5.15, title="Fig. 2. Generated Samples (4 Domains × 6 Objectives)", bg=WHITE)
    add_fitted_image(s9, "fig_samples_comparison.png", 0.55, 1.58, 6.0, 4.6)

    add_card(s9, 6.85, 1.15, 6.03, 5.15, title="Fig. 3. FID Evolution vs. Epoch (Log Vertical Scale)", bg=WHITE)
    add_fitted_image(s9, "fig_fid_curves.png", 6.95, 1.68, 5.83, 4.35)

    add_card(s9, 0.45, 6.40, 12.43, 0.62, bg=BLUE_LIGHT, border=ROYAL)
    tb_v = s9.shapes.add_textbox(Inches(0.65), Inches(6.46), Inches(12.0), Inches(0.50))
    tb_v.text_frame.word_wrap = True
    tb_v.text_frame.margin_left = tb_v.text_frame.margin_right = tb_v.text_frame.margin_top = tb_v.text_frame.margin_bottom = 0
    rv = tb_v.text_frame.paragraphs[0].add_run()
    rv.text = "Visual Confirmation: Standard GAN & Hinge collapse to uniform blue grids on EuroSAT (Fig. 2 Row 2), while HWGP-GAN (α=0.5) preserves crisp objects, land-cover patterns, radiographs, and diverse faces."
    rv.font.name = FONT_MAIN
    rv.font.size = Pt(11.0)
    rv.font.bold = True
    rv.font.color.rgb = NAVY

    # ------------------------------------------------------------------
    # SLIDE 10: SIGNIFICANCE TESTS, QUALITY-DIVERSITY & ALPHA ABLATION
    # ------------------------------------------------------------------
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "9. Statistical Significance, Precision–Recall & Alpha Ablation",
               "Welch's t-tests (Holm-adjusted), Recall trade-offs (Fig. 4), and mixing sensitivity (Fig. 5)", 10)

    add_table(
        s10, 0.45, 1.18, 5.65,
        ["Dataset", "HWGP(0.5) vs.", "ΔFID", "Cohen's d", "p_Holm"],
        [
            ["CIFAR-10", "WGAN-GP", "−4.11", "−1.64", "0.121 (ns)"],
            ["CIFAR-10", "Hinge", "−6.98", "−3.36", "**0.042***"],
            ["CIFAR-10", "Std GAN", "−8.73", "−5.61", "**0.042***"],
            ["CIFAR-10", "LSGAN / WGAN", "−10.6 / −40.8", "−4.2 / −11.0", "**≤ 0.033***"],
            ["EuroSAT", "WGAN-GP", "−1.70", "−0.83", "0.376 (ns)"],
            ["EuroSAT", "Hinge / Std", "−207 / −192", "−64.6 / −21.2", "**≤ 0.003***"],
            ["EuroSAT", "LSGAN / WGAN", "−64.0 / −45.5", "−10.2 / −22.2", "**≤ 0.007***"],
        ],
        [1.00, 1.35, 1.15, 1.08, 1.07],
        font_size=9.5, row_h=0.33, highlight_rows={1, 2, 3, 5, 6},
    )

    add_card(s10, 6.30, 1.18, 6.58, 2.85, title="Fig. 4. Quality–Diversity Trade-off (FID vs. Recall; Top-Left = Best)", bg=WHITE)
    add_fitted_image(s10, "fig_quality_diversity.png", 6.40, 1.60, 6.38, 2.35)

    add_card(s10, 0.45, 4.18, 12.43, 2.80, title="Fig. 5. Five-Point Alpha Ablation (α ∈ {0.0, 0.3, 0.5, 0.9, 1.0})", bg=WHITE)
    add_fitted_image(s10, "fig_alpha.png", 0.60, 4.58, 8.6, 2.32)
    add_bullets(s10, 9.35, 4.65, 3.35, 2.2, [
        ("α=0.0 (Pure Hinge):", "Collapses on EuroSAT (233.20 FID)."),
        ("α ∈ [0.3, 1.0]:", "Stay within ~3 FID on C10/ES."),
        ("α=0.5 Best Overall:", "28.22 (C10) & 26.23 (ES)."),
        ("α=0.3 Strong on 64px:", "Edges out on CX (6.38) & CelebA (10.21)."),
    ], font_size=11, space_after=6)

    # ------------------------------------------------------------------
    # SLIDE 11: COMPUTATIONAL COST & WITHDRAWN CLAIM
    # ------------------------------------------------------------------
    s11 = prs.slides.add_slide(blank)
    add_header(s11, "10. Computational Cost & Withdrawal of Unverified Speedup Claim",
               "Measured NVIDIA H100 wall-clock epoch time under matched n_critic = 1 (Table VIII & Fig. 6)", 11)

    add_table(
        s11, 0.45, 1.25, 6.35,
        ["Loss", "GP", "C10 (s/ep)", "ES (s/ep)", "CX (s/ep)", "CelebA (s/ep)"],
        [
            ["Standard GAN", "No", "8.5", "16.1", "**403.2**", "410.5 (100ep)"],
            ["LSGAN", "No", "**5.9**", "15.6", "421.4", "410.2 (100ep)"],
            ["WGAN (clip)", "No", "9.2", "14.8", "405.9", "410.9 (100ep)"],
            ["Hinge", "No", "9.2", "**10.5**", "409.8", "236.6 (40ep)"],
            ["WGAN-GP", "Yes", "13.9", "21.4", "408.1", "**130.7 (40ep)**"],
            ["**HWGP (α=0.5)**", "Yes", "13.8", "12.4", "408.8", "224.8 (40ep)"],
        ],
        [1.45, 0.55, 0.98, 0.98, 1.02, 1.37],
        font_size=10.2, row_h=0.45, highlight_rows={5},
    )

    add_card(s11, 0.45, 4.65, 6.35, 2.25, title="Honest Correction (Reviewer #1 / #2 Response)", bg=AMBER_BG, border=ROYAL)
    add_bullets(s11, 0.65, 5.12, 5.95, 1.65, [
        ("Withdrawn Claim:", "CIFAR-10 Hinge takes 9.2 s/ep (15.3 min) vs. WGAN-GP 13.9 s/ep (23.2 min) — ~1.5x faster, NOT 5x. Any '1/5 cost' claim is withdrawn."),
        ("EuroSAT & I/O Behavior:", "HWGP-GAN (12.4 s/ep) adds negligible overhead over WGAN-GP while winning FID/Recall; CheXpert (~408 s/ep) & early CelebA (410 s/ep) are data-I/O bound."),
    ], font_size=11, space_after=6)

    add_card(s11, 7.05, 1.25, 5.83, 5.65, title="Fig. 6. Measured Wall-Clock Time per Epoch (H100)", bg=WHITE)
    add_fitted_image(s11, "fig_cost_comparison.png", 7.20, 1.75, 5.53, 4.95)

    # ------------------------------------------------------------------
    # SLIDE 12: LIMITATIONS, FUTURE WORK & DEFENSE SUMMARY
    # ------------------------------------------------------------------
    s12 = prs.slides.add_slide(blank)
    add_header(s12, "11. Limitations, Future Work & 1-Line Defense Summary",
               "Candid scope boundaries, next research extensions, and complete verified takeaways", 12)

    add_card(s12, 0.45, 1.20, 5.95, 3.65, title="Paper Limitations (What Is NOT Claimed)", bg=SLATE_BG, title_color=AMBER_TXT)
    add_bullets(s12, 0.65, 1.68, 5.55, 3.05, [
        ("Single Backbone & Resolution:", "Evaluated only on DCGAN at 32×32 / 64×64 (no ResNet/StyleGAN 256px)."),
        ("Sample Size & Power:", "n=3 on C10/ES limits power vs. WGAN-GP; CheXpert (1s, 60ep) & CelebA (1–2s)."),
        ("Metrics & Bands:", "ImageNet Inception-v3 is suboptimal for X-rays; EuroSAT uses 3 RGB bands only."),
        ("No Decoupled Hinge+GP:", "Cannot yet separate Hinge margin effect from GP Lipschitz regularisation alone."),
    ], font_size=11.5, space_after=6)

    add_card(s12, 6.65, 1.20, 6.23, 3.65, title="Future Work (Section VI)", bg=BLUE_LIGHT, border=ROYAL, title_color=NAVY)
    add_bullets(s12, 6.85, 1.68, 5.83, 3.05, [
        ("1. Decoupled Ablation & Annealing:", "Standalone Hinge+GP, finer alpha in {0.1, 0.7}, dynamic schedule alpha(t): 1 -> 0.5."),
        ("2. Higher-Res Architectures:", "Extend matched InstanceNorm2d benchmark to ResNet & StyleGAN (256×256)."),
        ("3. Domain Clinical Evaluation:", "CheXpert DenseNet-121 feature distances, SSIM, and downstream diagnostic AUC."),
        ("4. Full Multispectral & Profiling:", "13-band EuroSAT synthesis with isolated FLOPs and GPU-memory telemetry."),
    ], font_size=11.5, space_after=6)

    add_card(s12, 0.45, 5.05, 12.43, 1.88, title="One-Line Defense Summary", bg=NAVY, border=None, title_color=RGBColor(0x93, 0xC5, 0xFD))
    tb_f = s12.shapes.add_textbox(Inches(0.65), Inches(5.52), Inches(12.0), Inches(1.25))
    tff = tb_f.text_frame
    tff.word_wrap = True
    pf = tff.paragraphs[0]
    pf.line_spacing = 1.22
    rf = pf.add_run()
    rf.text = (
        "Under strict architectural and optimiser parity (DCGAN + InstanceNorm2d + Adam, n_critic=1), "
        "gradient regularisation prevents structural collapse on EuroSAT, and HWGP-GAN (α ∈ {0.3, 0.5}) achieves "
        "the lowest FID across all 4 domains (28.22 CIFAR-10, 26.23 EuroSAT, 6.38 CheXpert, 10.21 CelebA) with highest Recall.\n"
        "GitHub: https://github.com/sanskarkushwah13/Comparative-Analysis-of-GAN-Loss-Functions  |  Thank You!"
    )
    rf.font.name = FONT_MAIN
    rf.font.size = Pt(12.5)
    rf.font.color.rgb = WHITE

    prs.save(out_path)
    print(f"Saved presentation: {out_path} ({os.path.getsize(out_path)} bytes)")


if __name__ == "__main__":
    out1 = r"C:\Users\sans\.gemini\antigravity\scratch\gan_bench_hpc\HWGP_GAN_Presentation.pptx"
    build_deck(out1)
