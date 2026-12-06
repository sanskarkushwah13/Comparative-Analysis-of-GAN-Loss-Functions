"""
make_jobs.py  —  Generate all experiment job commands
======================================================
Usage:
    python make_jobs.py > jobs.txt
    python make_jobs.py --seeds 0 1 2 --epochs 100 > jobs.txt
"""
import argparse, itertools

parser = argparse.ArgumentParser()
parser.add_argument("--seeds",    type=int, nargs="+", default=[0,1,2])
parser.add_argument("--epochs",   type=int, default=100)
parser.add_argument("--fid_pool", type=int, default=10000)
parser.add_argument("--data_root",type=str, default="~/dataset")
parser.add_argument("--out_root", type=str, default="./results")
parser.add_argument("--batch_size",type=int,default=64)
parser.add_argument("--datasets", type=str, nargs="+",
                    default=["cifar10", "eurosat", "chexpert", "celeba"])
parser.add_argument("--num_workers", type=int, default=8)
args = parser.parse_args()

# ── Experiment matrix ──────────────────────────────────────────────────────────
# Standard losses (alpha not needed)
STANDARD_LOSSES = ["standard", "lsgan", "wgan", "wgangp", "hinge"]

# Hybrid alpha values (reviewer requirement: 0.3, 0.5, 0.9)
HYBRID_ALPHAS = [0.3, 0.5, 0.9]

DATASETS = args.datasets

# Dataset-specific epochs (matched ~45k generator updates: 191k/128*30=44.8k, 162k/128*35=44.5k)
DATASET_EPOCHS = {
    "cifar10":  100,
    "eurosat":  150,
    "chexpert": 30,
    "celeba":   35,
}

DATASET_BATCHSIZE = {
    "cifar10":  128,
    "eurosat":  64,
    "chexpert": 128,
    "celeba":   128,
}

DATASET_IMGSIZE = {
    "cifar10":  32,
    "eurosat":  64,
    "chexpert": 64,
    "celeba":   64,
}

cmds = []

# Seed outer loop so seed 0 of all datasets completes before seed 1 and seed 2
for seed, dataset in itertools.product(args.seeds, DATASETS):
    ep = DATASET_EPOCHS[dataset]
    bs = DATASET_BATCHSIZE[dataset]
    sz = DATASET_IMGSIZE[dataset]

    # Standard losses
    for loss in STANDARD_LOSSES:
        cmd = (f"python train.py"
               f" --dataset {dataset}"
               f" --loss {loss}"
               f" --seed {seed}"
               f" --epochs {ep}"
               f" --batch_size {bs}"
               f" --img_size {sz}"
               f" --fid_pool {args.fid_pool}"
               f" --num_workers {args.num_workers}"
               f" --data_root {args.data_root}"
               f" --out_root {args.out_root}")
        cmds.append(cmd)

    # Hybrid with multiple alphas
    for alpha in HYBRID_ALPHAS:
        cmd = (f"python train.py"
               f" --dataset {dataset}"
               f" --loss hybrid"
               f" --alpha {alpha}"
               f" --seed {seed}"
               f" --epochs {ep}"
               f" --batch_size {bs}"
               f" --img_size {sz}"
               f" --fid_pool {args.fid_pool}"
               f" --num_workers {args.num_workers}"
               f" --data_root {args.data_root}"
               f" --out_root {args.out_root}")
        cmds.append(cmd)

# Print all commands
for cmd in cmds:
    print(cmd)

import sys
print(f"\n# Total jobs: {len(cmds)}", file=sys.stderr)
print(f"# Seeds: {args.seeds}", file=sys.stderr)
print(f"# Datasets: {DATASETS}", file=sys.stderr)
print(f"# Losses: {STANDARD_LOSSES} + hybrid x {HYBRID_ALPHAS}", file=sys.stderr)
