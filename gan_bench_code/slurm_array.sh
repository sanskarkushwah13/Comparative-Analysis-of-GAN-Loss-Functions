#!/bin/bash
#SBATCH --job-name=gan_bench
#SBATCH --output=logs/slurm_%A_%a.out
#SBATCH --error=logs/slurm_%A_%a.err
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --partition=shortq

# ── Usage ─────────────────────────────────────────────────────────────────────
# Submit ALL jobs:
#   sbatch --array=1-$(wc -l < jobs.txt) slurm_array.sh jobs.txt
#
# Submit MISSING jobs only:
#   sbatch --array=1-$(wc -l < jobs_missing.txt) slurm_array.sh jobs_missing.txt
# ─────────────────────────────────────────────────────────────────────────────

JOBS_FILE=${1:-jobs.txt}
CMD=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$JOBS_FILE")

if [ -z "$CMD" ]; then
    echo "No command at line $SLURM_ARRAY_TASK_ID in $JOBS_FILE"
    exit 1
fi

echo "=============================="
echo "Job ID     : $SLURM_JOB_ID"
echo "Array Task : $SLURM_ARRAY_TASK_ID"
echo "Node       : $(hostname)"
echo "Command    : $CMD"
echo "=============================="

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate base

# Navigate to project directory
cd ~/review/gan_bench

# Run the job
eval "$CMD"
EXIT_CODE=$?

echo "=============================="
echo "Exit code: $EXIT_CODE"
echo "=============================="
exit $EXIT_CODE
