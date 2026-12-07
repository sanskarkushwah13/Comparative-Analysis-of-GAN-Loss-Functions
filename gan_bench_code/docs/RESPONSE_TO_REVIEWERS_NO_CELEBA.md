# Point-by-Point Response to Reviewers

**Paper ID:** 113  
**Original Title:** *A Novel Hybrid GAN Loss Function, Cross-Domain Evaluation & Thereof*  
**Revised Title:** *Controlled Cross-Domain Evaluation of GAN Loss Functions and a Hybrid Hinge--Wasserstein Objective*  
**Authors:** Sanskar Kushwah, Tawseef Ayoub Shaikh, Mohammad Yaseen Mir (NIT Srinagar)

We sincerely thank all three reviewers for their detailed and constructive evaluation. We discarded all earlier inconsistent results, re-engineered our benchmark into a single unified codebase (`train.py`, `aggregate.py`), and re-ran experiments under matched controls across all three domains (**CIFAR-10**, **EuroSAT RGB**, and **CheXpert**), using **three seeds** on CIFAR-10 and EuroSAT, **10,000-sample final-checkpoint FID**, **precision and recall**, **pixel-space mode variance**, **numerical training stability ($TS$)**, **measured wall-clock cost**, **Welch's $t$-tests with Holm correction**, and a **5-point $\alpha$ ablation** ($\alpha \in \{0.0, 0.3, 0.5, 0.9, 1.0\}$).

---

## Response to Reviewer #1

1. **Statistical significance tests:** We executed 3 independent seeds (`0, 1, 2`) on CIFAR-10 and EuroSAT and added Welch's $t$-tests with Holm adjustment and Cohen's $d$ comparing HWGP-GAN ($\alpha=0.5$) against every baseline (`Table V`). HWGP-GAN ($\alpha=0.5$) significantly outperforms Standard GAN, LSGAN, WGAN, and Hinge ($p_{\mathrm{Holm}} \le 0.042$), while its margin over WGAN-GP ($-4.11$ and $-1.70$ FID) is candidly reported as non-significant at $n=3$ ($p_{\mathrm{Holm}} = 0.121$ and $0.376$).
2. **Reproducibility & computational costs:** All losses share identical DCGAN architecture, `InstanceNorm2d` critic normalization, `Adam` ($\mathrm{lr}=2\times 10^{-4}$, $\beta=(0.5,0.999)$), and $n_{\mathrm{critic}}=1$. Measured median per-epoch runtime (`s/epoch`) and total minutes on an NVIDIA H100 are reported in `Table VII` and `Fig. 6`, and all scripts are released at GitHub.
3. **Reduced figures/tables & extra metrics:** Consolidated overlapping figures/tables into 7 compact tables and 6 figures, and added **Precision**, **Recall**, and numerical **Training Stability ($TS$)**.
4. **$\alpha$ ablation:** Added a 5-point $\alpha$ ablation ($\alpha \in \{0.0, 0.3, 0.5, 0.9, 1.0\}$) in `Table VI` and `Fig. 5`.

---

## Response to Reviewer #2

1. **Inconsistent experimental results (Major Comment 1):** Earlier discrepancies came from separate legacy scripts, mixed checkpoint selection (best vs. final), and a Standard GAN sigmoid/logit bug. We discarded all legacy outputs and generated every table and figure directly from unified `train.py` logs (`log.csv`) via `aggregate.py` and `make_paper_figs.py`.
2. **EuroSAT ranking & Standard GAN claim (Major Comment 2):** All rankings are audited directly from `aggregate.py`. Under matched controls, HWGP-GAN ($\alpha=0.5$) ranks 1st on EuroSAT (`26.23 ± 2.42`), while Standard GAN (`218.21 ± 12.55`) and Hinge (`233.20 ± 3.83`) collapse on EuroSAT (recall $<0.01$) despite performing competitively on CIFAR-10 (`36.95 ± 0.58` and `35.20 ± 2.04`). Blanket claims across all domains have been removed.
3. **Experimental control (Major Comment 3):** Removed all asymmetric confounds: every loss uses `InstanceNorm2d` (no BatchNorm in the critic, no asymmetric spectral normalization), identical `Adam` ($\mathrm{lr}=2\times 10^{-4}$), and $n_{\mathrm{critic}}=1$ (no TTUR). We also corrected Section I to accurately acknowledge that Lucic et al. [15] and Kurach et al. [16] fixed the architecture across losses.
4. **Theoretical justification (Major Comment 4):** Revised Proposition 1 in Section III-D to clarify that shared generator objective form does not imply unconditional non-vanishing gradients or exact 1-Lipschitz enforcement, as $D$ depends on $\alpha$ and the gradient penalty acts as a soft regularizer with effective weight $\alpha\lambda$ ($0.5\lambda=5$ at $\alpha=0.5$). Supported by the 5-point $\alpha$ ablation.
5. **Statistical validation & evaluation (Major Comment 5):** FID now uses **10,000 samples** at the **final epoch** (no best-checkpoint selection). Repeated 3-seed runs are reported for CIFAR-10 and EuroSAT (single-seed CheXpert at 60 epochs is explicitly noted in Limitations). Added **Precision/Recall**, reported **TS** numerically, defined **Mode Variance** explicitly as pixel-space variance $\mathrm{Var}(G(z))$ over $[-1,1]$ outputs, and noted the limitation of ImageNet Inception-v3 features for radiographs.
6. **Medical validation & dataset clarifications (Major Comment 6):** Clarified that CheXpert generation is strictly **unconditional** (pathology labels and uncertain-label policies play no role in GAN training) and that EuroSAT uses **only the 3 visible RGB bands** (`27,000` images). Downstream clinical validation / radiologist assessment is candidly listed in Limitations and Future Work.
7. **Novelty & ablation (Major Comment 7):** Reframed the contribution as a strictly controlled cross-domain benchmark plus empirical $\alpha$ ablation ($\alpha \in \{0.0, 0.3, 0.5, 0.9, 1.0\}$). Because $\alpha=0$ simultaneously removes the gradient penalty, we explicitly note in Section V that decoupling margin effects requires a standalone `Hinge+GP` baseline (planned in Future Work).
8. **Presentation, efficiency & reproducibility (Major Comment 8):** Withdrew the unsupported "1/5 cost" claim and reported actual measured H100 runtimes (`15.3 min` Hinge vs. `23.2 min` WGAN-GP on CIFAR-10, ~1.5× faster under $n_{\mathrm{critic}}=1$). Clarified optimizer as `Adam` only, corrected Eqs. (3) and (6), updated Fig. 4 caption (ideal point: top-left), removed unverified Table X citations, revised the title, and prepared the full codebase for public release.

---

## Response to Reviewer #3

1. **$\alpha$ ablation:** Evaluated $\alpha \in \{0.0\text{ (Hinge)}, 0.3, 0.5, 0.9, 1.0\text{ (WGAN-GP)}\}$ across CIFAR-10, EuroSAT, and CheXpert (`Table VI`, `Fig. 5`); $\alpha = 0.5$ achieves the lowest mean FID on CIFAR-10 and EuroSAT while $\alpha = 0.3$ reaches `6.38` on CheXpert. Finer interior values (`0.1, 0.7`) and dynamic annealing schedules $\alpha(t)$ are noted in Future Work.
2. **Downstream task performance:** Complemented FID and pixel-space mode variance with Precision and Recall to measure both fidelity and diversity; downstream classification utility on CheXpert/EuroSAT is explicitly included in Limitations and Future Work.
