# gan_bench: controlled cross-domain GAN loss benchmark (HWGP-GAN)

One codebase produces **every** number, table and figure of the paper. Nothing is typed by hand.

## What it fixes (reviewer comments)
| Review point | Where |
|---|---|
| Tables/figures contradict each other | `aggregate.py` writes all tables, figures and result sentences from the same `result.json` files |
| Confounds (SN, n_critic, TTUR, BN in critic) | protocols `n1`/`n5`: identical setup for ALL losses (LayerNorm critic, no SN, same lr, same #critic steps). `native` = the old confounded setup, reported for comparison |
| Best-checkpoint FID, 2k samples | final-checkpoint FID, 10k samples (`--n_fid`), best-FID kept only as a diagnostic |
| Only one seed | `--seed`, mean ± std, Welch t-test + Holm correction (`signif.tex`) |
| Only FID / mode variance | + KID, precision/recall, normalised mode variance (L2-normalised features, range [0,2]), stability CV, generator-gradient norm, critic-gradient probe |
| Radiograph features | optional `--feat xrv` (TorchXRayVision DenseNet, `pip install torchxrayvision`) |
| α ablation / schedule | `make_jobs.py` runs α ∈ {0,.1,.3,.5,.7,.9,1} and α: 1.0→0.5 |
| Related hybrid baseline | `hinge_gp` (hinge + gradient penalty) |
| Cost claim unsupported | `cost` in each JSON: s/epoch, peak GPU memory, #params, images/s -> `cost.tex` |
| Downstream utility | `downstream.py` (teacher-pseudo-labelled synthetic images, evaluated on REAL test data) |

## Run
```bash
pip install -r requirements.txt
python make_jobs.py --seeds 0 1 2 3 4 --chexpert_root /path/CheXpert-v1.0-small > jobs.txt
wc -l jobs.txt                      # put this number in #SBATCH --array=1-N in slurm_array.sh
sbatch slurm_array.sh
CHEXPERT_ROOT=/path/CheXpert-v1.0-small ./run_downstream.sh n5      # after training
python aggregate.py --results results --paper ../paper --primary n5 # -> tables/, figs/, results_macros.tex
cd ../paper && pdflatex main && pdflatex main
```
Smoke test (minutes): `python train.py --dataset cifar10 --loss hybrid --epochs 2 --eval_every 1 --n_fid 2000 --out /tmp/t`

Budget tip: 3 protocols x 3 datasets x 7 losses x 5 seeds + ablation = 420 runs. Start with `--protocols n5`
and 3 seeds (about 90 runs), then add `n1`/`native` if time allows.

## Design notes
* **Equal data budget:** every protocol does one critic step per real batch; the generator updates every
  `n_critic`-th step. So n5 sees the same real images but fewer generator updates; this is reported, not hidden.
* **FID numbers are not comparable with published ones** (10k samples, 64x64, own reference set). The paper therefore no longer has a comparison-with-literature table.
* **CheXpert:** unconditional GAN, labels unused for training. Patient-level 90/10 split. `--max_images` caps training images to bound cost.
* **EuroSAT:** torchvision's RGB version (not 13-band multispectral).
* **Generator** follows Fig. 1 (1024→512→256→128→3). Critic has no sigmoid.
* Not tested in the authoring sandbox (no GPU/PyTorch there): run the smoke test first. `aggregate.py` was tested on synthetic JSON files.
