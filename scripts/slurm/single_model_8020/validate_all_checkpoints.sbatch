#!/bin/bash
#SBATCH --job-name=val-checkpoints
#SBATCH --partition=cw
#SBATCH --nodelist=gpu-01
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

TEAM=/data/iyassine/cw-26-dl-5
PY="${PY:-/home/menna.mahmoud06/.conda/envs/dl_clean/bin/python}"   # override with PY=... if needed
REPO="${SLURM_SUBMIT_DIR:-$PWD}"            # submit every job from the repo root
cd "$REPO/src/single_model_8020"

for EPOCH in 005 010 015 020 025 030; do
    CKPT="$TEAM/cache/results_random_8020/random_epoch_${EPOCH}.pt"

    echo "=================================="
    echo "Evaluating Epoch $EPOCH"
    echo "=================================="

    "$PY" evaluate_checkpoints.py \
        --team "$TEAM" \
        --checkpoint "$CKPT"
done

echo "ALL CHECKPOINT EVALUATIONS COMPLETED"
