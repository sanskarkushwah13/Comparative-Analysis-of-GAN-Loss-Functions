"""Write jobs.txt (one command per line) for a SLURM array.
python make_jobs.py --seeds 0 1 2 3 4 --chexpert_root /path/to/CheXpert-v1.0-small > jobs.txt
Main grid : protocols n1,n5,native x 3 datasets x 7 losses x seeds   (hybrid at alpha=0.5)
Ablation  : protocol n5 x 3 datasets x hybrid alpha in {0,0.1,0.3,0.5,0.7,0.9,1} x seeds
            + linear schedule alpha 1.0 -> 0.5 (Reviewer 3)
"""
import argparse

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--chexpert_root", default="/path/to/CheXpert-v1.0-small")
ap.add_argument("--protocols", nargs="+", default=["n1", "n5", "native"])
ap.add_argument("--primary", default="n5")
ap.add_argument("--chex_max_images", type=int, default=60000)
a = ap.parse_args()

LOSSES = ["std", "lsgan", "wgan", "wgangp", "hinge", "hinge_gp", "hybrid"]
ALPHAS = [0, 0.1, 0.3, 0.7, 0.9, 1]          # 0.5 is already in the main grid
jobs = []


def cmd(ds, loss, proto, seed, extra=""):
    c = f"python train.py --dataset {ds} --loss {loss} --protocol {proto} --seed {seed} {extra}"
    if ds == "chexpert":
        c += f" --chexpert_root {a.chexpert_root} --max_images {a.chex_max_images}"
    return c.strip()


for proto in a.protocols:
    for ds in ["cifar10", "eurosat", "chexpert"]:
        for loss in LOSSES:
            for s in a.seeds:
                jobs.append(cmd(ds, loss, proto, s, "--alpha 0.5" if loss == "hybrid" else ""))
for ds in ["cifar10", "eurosat", "chexpert"]:
    for al in ALPHAS:
        for s in a.seeds:
            jobs.append(cmd(ds, "hybrid", a.primary, s, f"--alpha {al}"))
    for s in a.seeds:
        jobs.append(cmd(ds, "hybrid", a.primary, s, "--alpha 1.0 --alpha_end 0.5"))
print("\n".join(jobs))
