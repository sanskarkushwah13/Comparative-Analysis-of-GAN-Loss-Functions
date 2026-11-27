#!/bin/bash
#SBATCH --job-name=ganbench
#SBATCH --partition=shortq          # change to your partition
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00             # adjust: depends on dataset/epochs
#SBATCH --array=1-100%8             # 1-<number of lines in jobs.txt>, max 8 running
#SBATCH --output=logs/%x_%A_%a.out
mkdir -p logs
# Inception weights (pytorch-fid) must be downloadable once; on offline nodes run any
# `python -c "from pytorch_fid.inception import InceptionV3; InceptionV3([3])"` on a login node first.
LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" jobs.txt)
echo "$LINE"
eval "$LINE"
