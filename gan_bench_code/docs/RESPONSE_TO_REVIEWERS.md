# Point-by-Point Response to Reviewers

**Manuscript ID:** 113  
**Original Title:** *A Novel Hybrid GAN Loss Function, Cross-Domain Evaluation & Thereof*  
**Revised Title:** *Controlled Cross-Domain Evaluation of GAN Loss Functions and a Hybrid Hinge–Wasserstein Objective*  
**Authors:** Sanskar Kushwah, Tawseef Ayoub Shaikh, Mohammad Yaseen Mir (NIT Srinagar)

We sincerely thank all three reviewers for their thorough, constructive, and detailed feedback. In response, we re-engineered our entire benchmarking pipeline into a single unified, deterministic script (`train.py`) and re-ran experiments under strictly standardized controls across **four** domains (**CIFAR-10**, **EuroSAT**, **CheXpert**, and **CelebA**) with **three independent random seeds** (`0, 1, 2`) on CIFAR-10 and EuroSAT (and single-seed evaluations on CheXpert and CelebA), **10,000-sample final-checkpoint FID**, **Precision & Recall**, **Training Stability ($TS$)**, **measured wall-clock cost**, **Welch's $t$-tests with Holm correction and Cohen's $d$**, and a **5-point $\alpha$-mixing ablation** ($\alpha \in \{0.0, 0.3, 0.5, 0.9, 1.0\}$).

---

## Response to Reviewer #1

### R1.1 — Statistical significance tests, computational costs, and reproducibility
- **Significance tests:** We executed 3 independent runs (`seeds 0, 1, 2`) on CIFAR-10 and EuroSAT and report mean $\pm$ s.d. along with **Welch's $t$-test, Holm-adjusted $p$-values, and Cohen's $d$** comparing HWGP-GAN ($\alpha = 0.5$) against each baseline (`Table V` / `tables/signif.tex`). On both datasets, HWGP-GAN ($\alpha = 0.5$) significantly outperforms Standard GAN, LSGAN, WGAN, and Hinge ($p_{\mathrm{Holm}} \le 0.042$), while its improvement over WGAN-GP ($-4.11$ and $-1.70$ FID) is candidly noted as not statistically significant at $n=3$.
- **Reproducibility & hyperparameters:** All losses now share identical architecture, optimizer (`Adam`, $\mathrm{lr} = 2\times 10^{-4}$, $\beta_1 = 0.5$, $\beta_2 = 0.999$), discriminator normalization (`InstanceNorm2d`), update schedule ($n_{\mathrm{critic}} = 1$), and seed management. All training, job generation, and aggregation scripts are released.
- **Computational costs:** Measured median per-epoch wall-clock time (`s/epoch`) and total training time (`min`) on a single NVIDIA H100 GPU are reported in `tables/cost.tex`, `tables/main_cifar10.tex`, `tables/main_eurosat.tex`, and `fig_cost_comparison.pdf`.

### R1.2 — Reduce number of figures and tables, add metrics, and add $\alpha$ ablation
- **Consolidated tables/figures:** Redundant single-run tables and overlapping bar/scatter plots were consolidated into compact tables (`tables/main_*.tex`, `tables/signif.tex`, `tables/alpha.tex`, `tables/cost.tex`) and unified multi-domain figures.
- **Additional metrics:** Added **Precision** (fidelity) and **Recall** (diversity) [Kynkäänniemi et al., 2019] alongside FID, pixel-space Mode Variance, and numerical Training Stability ($TS$).
- **$\alpha$ ablation:** Evaluated HWGP-GAN across $\alpha \in \{0.0\text{ (Hinge)}, 0.3, 0.5, 0.9, 1.0\text{ (WGAN-GP)}\}$. On CIFAR-10 and EuroSAT, $\alpha = 0.5$ consistently yields the best mean FID (`28.22 ± 2.12` and `26.23 ± 2.42`) and highest Recall (`0.381 ± 0.016` and `0.426 ± 0.020`), while $\alpha = 0.3$ achieves the lowest single-seed FID on CheXpert (`6.38`) and CelebA (`9.69`).

---

## Response to Reviewer #2

### R2.1 — Inconsistent experimental results (Major Comment 1)
- **Root cause identified:** Earlier manuscript tables and figures originated from separate dataset scripts that used inconsistent hybrid objectives (e.g., an auxiliary L1/VGG variant in the early CIFAR-10 script vs. the $\alpha$-interpolated Hinge/WGAN-GP objective), different checkpoint selection (best vs. final), and a sigmoid/logit mismatch in Standard GAN.
- **Resolution:** We discarded all legacy results and re-ran every baseline and HWGP-GAN variant from scratch using a single unified codebase (`train.py`), identical evaluation (10,000-sample FID at the final epoch), and automated aggregation (`aggregate.py`) that directly generates the LaTeX tables and figures. Every number in the revised tables and figures now traces deterministically to `results/<dataset>/<method>/seed<k>/log.csv`.

### R2.2 — Incorrect EuroSAT ranking & Standard GAN claim (Major Comment 2)
- Under the newly standardized, confound-free benchmark, the EuroSAT rankings are verified directly from `aggregate.py`: **HWGP-GAN ($\alpha = 0.5$) ranks 1st (`26.23 ± 2.42`)**, followed by WGAN-GP (`27.93 ± 1.58`), HWGP-GAN ($\alpha = 0.9$, `28.05 ± 4.50`), HWGP-GAN ($\alpha = 0.3$, `28.69 ± 1.45`), WGAN (`71.72 ± 1.60`), LSGAN (`90.25 ± 8.52`), Standard GAN (`218.21 ± 12.55`), and Hinge Loss (`233.20 ± 3.83`).
- All rank tables and prose in Section IV have been audited against raw CSV outputs, and unsupported blanket claims regarding Standard GAN across all domains have been revised to reflect domain-specific behavior accurately.

### R2.3 — Insufficient experimental control (Major Comment 3)
- **Removed confounds:**
  - **Normalization:** Replaced BatchNorm in the discriminator with **`InstanceNorm2d`** uniformly across **all six** loss variants (eliminating the BatchNorm + gradient penalty conflict and removing asymmetric spectral normalization).
  - **Schedule & LR:** Standardized **all** losses to `Adam` ($\text{lr} = 2\times 10^{-4}$, $\beta_1 = 0.5$, $\beta_2 = 0.999$) and **$n_{\text{critic}} = 1$** (eliminating the $5\times$ update asymmetry and TTUR confound).
  - **WGAN clipping:** Weight clipping ($c = 0.01$) is applied strictly to discriminator backbone weights without spectral normalization.
- **Literature accuracy:** Revised Section I-A to acknowledge accurately that Lucic et al. [14] and Kurach et al. [15] fixed the backbone architecture across losses, framing our distinct contribution as controlled **cross-domain** evaluation (natural, satellite, medical, facial) under identical normalization and schedules.

### R2.4 — Insufficient theoretical justification (Major Comment 4)
- **Revised claims in Section III-D:** We removed the overstated claim that Eqs. (11a)–(11b) prove non-vanishing gradients or exact 1-Lipschitz enforcement for all $\alpha$.
- We now state accurately that:
  1. Eqs. (11a)–(11b) establish **shared generator gradient form** ($\nabla_\theta \mathcal{L}_G = -\mathbb{E}_z[\nabla_\theta D(G_\theta(z))]$) when $D$ is fixed, while acknowledging that the critic $D$ itself depends on $\alpha$.
  2. The gradient penalty term $\alpha\lambda\mathbb{E}_{\hat{x}}[(\|\nabla_{\hat{x}}D(\hat{x})\|_2 - 1)^2]$ serves as a **soft regularizer** whose effective penalty weight scales linearly as $\alpha\lambda$ (so at $\alpha = 0.5$, the effective GP weight is $0.5\lambda$).
  3. Supported by our **5-point $\alpha$ ablation** ($\alpha \in \{0.0, 0.3, 0.5, 0.9, 1.0\}$), empirical stability and quality peak at $\alpha = 0.5$, outperforming both endpoints ($\alpha = 0$ Hinge and $\alpha = 1$ WGAN-GP).

### R2.5 — Limited statistical validation & evaluation methodology (Major Comment 5)
- **Larger sample pool & unbiased checkpointing:** FID is now computed using **10,000 real and 10,000 generated samples** at the **final training epoch** (no best-checkpoint cherry-picking).
- **Repeated runs:** 3 seeds (`0, 1, 2`) reported as mean $\pm$ s.d. on both CIFAR-10 and EuroSAT. CheXpert (`60` epochs, batch size `32`) and CelebA currently report single-seed runs; this limitation is candidly acknowledged in Section V.
- **Additional metrics:** Added **Precision** and **Recall** and reported **Training Stability ($TS$)** numerically in the results tables.
- **Mode-variance clarification:** Explicitly defined Mode Variance as **pixel-space intra-batch variance** $\mathrm{Var}(G(z))$ over normalized $[-1, 1]$ generated images (explaining the $[0.02, 0.40]$ range).
- **Radiograph evaluation caveat:** Explicitly noted the limitation of ImageNet-pretrained Inception-v3 features for grayscale radiographs (Section V Limitations & Future Work).

### R2.6 — Medical validation & dataset clarifications (Major Comment 6)
- **CheXpert labels & uncertainty policy:** Clarified that all experiments perform strictly **unconditional synthesis** (`G(z)` receives only $z \sim \mathcal{N}(0, I)$; CheXpert pathology labels and uncertain-label policies play no role in generator or critic training).
- **EuroSAT bands:** Corrected the manuscript to explicitly state that **only the 3 visible RGB bands** (`27,000` images, $64 \times 64$) are used, not all 13 multispectral bands.
- **Clinical/downstream validation:** Candidly noted in Limitations and Future Work that downstream diagnostic AUC and radiologist assessment were not conducted in this study and remain essential future steps.

### R2.7 — Limited novelty & ablation (Major Comment 7)
- Reframed the contribution candidly as a strictly controlled four-domain comparative benchmark (adding **CelebA**) and an empirical $\alpha$-ablation ($\alpha \in \{0.0, 0.3, 0.5, 0.9, 1.0\}$). We also explicitly state in Section V that because $\alpha = 0$ removes the gradient penalty alongside the Wasserstein term, isolating the hinge margin from Lipschitz regularization requires a standalone `Hinge+GP` baseline (listed as Future Work).

### R2.8 — Presentation, efficiency & reproducibility (Major Comment 8)
- **Removed unsupported "1/5 cost" claim:** Replaced with measured wall-clock training times on an NVIDIA H100. Under standardized $n_{\mathrm{critic}} = 1$ on CIFAR-10, Hinge takes `15.3 min` (`9.2 s/epoch`) vs. `23.2 min` (`13.9 s/epoch`) for WGAN-GP (~1.5× faster, not 5×).
- **Table III optimizer:** Standardized to **Adam ($\beta_1 = 0.5, \beta_2 = 0.999$)** across all methods.
- **Equations, captions & references fixed:** Fixed Eq. (3)/(4) Wasserstein-1 formula, Eq. (6)/(9) missing `+` operator, Pareto scatter ideal point (**top-left**: low FID, high recall), removed unverified Table X comparisons (`Bendale 2020`, `Wang 2019`, `Zhang 2020`), added `CelebA` [Liu et al., 2015], `Inception-v3` [Szegedy et al., 2016], and `Precision/Recall` [Kynkäänniemi et al., 2019], and revised the title and prose throughout.

---

## Response to Reviewer #3

### R3.1 — $\alpha$ ablation study
- Conducted a 5-point $\alpha$ ablation across $\alpha \in \{0.0\text{ (Hinge)}, 0.3, 0.5, 0.9, 1.0\text{ (WGAN-GP)}\}$. Across CIFAR-10 and EuroSAT, $\alpha = 0.5$ consistently achieves the lowest mean FID and highest Recall without dataset-specific tuning; evaluating $\alpha \in \{0.1, 0.7\}$ and dynamic annealing schedules $\alpha(t)$ is noted in Future Work.

### R3.2 — Downstream task performance
- Added Precision & Recall alongside FID and pixel-space Mode Variance to evaluate both fidelity and mode coverage; downstream task classification (e.g., CheXpert/EuroSAT AUC/accuracy lift) was not executed in this revision and is explicitly listed in Limitations and Future Work.
