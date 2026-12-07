# A Novel Hybrid GAN Loss Function, Cross-Domain Evaluation & Thereof

Official reproducible codebase for the manuscript:
> **A Novel Hybrid GAN Loss Function, Cross-Domain Evaluation & Thereof**  
> Sanskar Kushwah, Tawseef Ayoub Shaikh, and Mohammad Yaseen Mir  
> *Department of Computer Science & Engineering, National Institute of Technology Srinagar*

---

## Overview

This repository provides a **confound-free benchmark** comparing five established GAN objectives (**Standard GAN**, **LSGAN**, **WGAN**, **WGAN-GP**, **Hinge Loss**) and the proposed **HWGP-GAN** hybrid loss:

$$\mathcal{L}_D(\alpha) = \alpha\,\mathcal{L}_D^{\text{GP}} + (1 - \alpha)\,\mathcal{L}_D^{\text{hinge}}, \qquad \mathcal{L}_G(\alpha) = -\mathbb{E}_z[D(G(z))]$$

All methods share:
- **Identical DCGAN backbone** (`Generator` + `Discriminator`)
- **Uniform critic normalization**: `InstanceNorm2d(affine=True)` (no BatchNorm + GP conflict, no asymmetric Spectral Normalization)
- **Identical optimization**: `Adam(lr=2e-4, betas=(0.5, 0.999))`, $n_{\text{critic}} = 1$
- **Unbiased evaluation**: Final-checkpoint FID (10,000 samples), Precision & Recall ($k=3$, 2,048 features), pixel-space Mode Variance, and Training Stability ($TS = \sigma_{\text{FID}}/\mu_{\text{FID}}$)

---

## Verified Benchmark Results (Final-Epoch 10k FID $\downarrow$)

### Multi-Seed Controlled Runs (3 Seeds, Mean $\pm$ s.d.)

| Loss | $\alpha$ | CIFAR-10 FID $\downarrow$ | CIFAR-10 Recall $\uparrow$ | EuroSAT RGB FID $\downarrow$ | EuroSAT Recall $\uparrow$ |
|---|---|---|---|---|---|
| **HWGP-GAN (Proposed)** | **0.5** | **28.22 ± 2.12** | **0.381 ± 0.016** | **26.23 ± 2.42** | **0.426 ± 0.020** |
| HWGP-GAN | 0.9 | 30.87 ± 2.54 | 0.345 ± 0.022 | 28.05 ± 4.50 | 0.390 ± 0.047 |
| HWGP-GAN | 0.3 | 31.08 ± 0.41 | 0.351 ± 0.019 | 28.69 ± 1.45 | 0.389 ± 0.042 |
| WGAN-GP | 1.0 | 32.33 ± 2.84 | 0.331 ± 0.034 | 27.93 ± 1.58 | 0.372 ± 0.003 |
| Hinge Loss | 0.0 | 35.20 ± 2.04 | 0.312 ± 0.015 | 233.20 ± 3.83 | 0.007 ± 0.010 |
| Standard GAN | — | 36.95 ± 0.58 | 0.310 ± 0.015 | 218.21 ± 12.55 | 0.003 ± 0.005 |
| LSGAN | — | 38.81 ± 2.84 | 0.272 ± 0.019 | 90.25 ± 8.52 | 0.134 ± 0.025 |
| WGAN | — | 69.01 ± 4.82 | 0.130 ± 0.001 | 71.72 ± 1.60 | 0.089 ± 0.024 |

### CheXpert (1 Seed, 60 Epochs) & CelebA (1–2 Completed Seeds, 40–100 Epochs)

| Loss | CheXpert FID $\downarrow$ | CheXpert Recall $\uparrow$ | CelebA FID $\downarrow$ | CelebA Recall $\uparrow$ |
|---|---|---|---|---|
| HWGP-GAN ($\alpha=0.3$) | **6.38** | **0.547** | **10.21 ± 0.73** (2s) | 0.471 ± 0.044 |
| HWGP-GAN ($\alpha=0.5$) | 7.03 | 0.538 | 10.65 ± 0.59 (2s) | **0.483 ± 0.011** |
| HWGP-GAN ($\alpha=0.9$) | — | — | 13.47 (1s) | 0.424 |
| LSGAN | 9.18 | 0.500 | 18.92 (1s) | 0.391 |
| WGAN-GP | 12.55 | 0.467 | 54.02 (1s) | 0.093 |
| Standard GAN | 16.51 | 0.350 | 31.60 (1s) | 0.260 |
| Hinge Loss | 16.71 | 0.412 | 23.52 ± 0.70 (2s) | 0.299 ± 0.041 |
| WGAN | 66.23 | 0.067 | 37.03 (1s) | 0.245 |

---

## Repository Structure (`gan_bench_code/`)

```text
gan_bench_code/
├── train.py                # Unified controlled DCGAN trainer (all 6 losses + alpha sweep)
├── make_jobs.py            # Generates reproducible SLURM/CLI job matrix
├── missing_jobs.py         # Verifies completed epochs and detects incomplete runs
├── aggregate.py            # Computes mean ± std, TS, Welch t-tests, and LaTeX tables
├── make_paper_figs.py      # Generates sample grids, cost comparison, and FID curves
├── slurm_array.sh          # SLURM job array submission script
├── requirements.txt        # Python dependencies
├── results/                # Aggregated CSVs and timing summaries
├── paper/                  # 4-dataset (with CelebA) LaTeX, tables, figs, PDFs & 2-col Word docs
├── paper_no_celeba/        # 3-dataset (no CelebA) LaTeX, figs, PDFs & 2-col Word docs
├── scripts/                # Document/figure update and 2-col IEEE Word generation scripts
└── docs/                   # Point-by-point reviewer response letters & plan-vs-done reports
```

---

## Quickstart & Reproduction

### 1. Install Dependencies
```bash
cd gan_bench_code
pip install -r requirements.txt
```

### 2. Expected Dataset Layout (`--data_root ~/dataset`)
- **CIFAR-10:** Auto-downloaded by `torchvision` into `~/dataset/cifar10/`
- **EuroSAT (RGB):** `~/dataset/eurosat/EuroSAT_RGB/<class_name>/*.jpg`
- **CheXpert:** `~/dataset/CheXpert-v1.0-small/{train.csv, valid.csv, train/...}` (frontal views; unconditional synthesis)
- **CelebA:** `~/dataset/celeba_raw/img_align_celeba/*.jpg` (first 162,770 sorted images = standard train split)

### 3. Single Run Example
```bash
python train.py --dataset cifar10 --loss hybrid --alpha 0.5 --seed 0 --epochs 100 --batch_size 128 --img_size 32 --fid_pool 10000
```

### 4. Full Benchmark via SLURM
```bash
python make_jobs.py --seeds 0 1 2 --data_root /path/to/dataset --out_root ./results > jobs.txt
sbatch --array=1-$(wc -l < jobs.txt) slurm_array.sh jobs.txt
python missing_jobs.py --jobs jobs.txt --results ./results
python aggregate.py --results ./results --out paper/summary.csv
python make_paper_figs.py --results ./results --out paper/figs
```

---

## Acknowledgements
Experiments were conducted on an NVIDIA H100 GPU at the **High Performance Computing (HPC) Facility, NIT Srinagar**.
