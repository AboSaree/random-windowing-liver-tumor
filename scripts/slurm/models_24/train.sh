#!/bin/bash
#SBATCH --job-name=dl-train
#SBATCH --partition=cw
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x-%j.out
# Usage:  sbatch train.sh <fold> [rep ...]      one job = one fold, the listed repetitions (default: rep 0), both arms
# One (fold, rep) = 2 models (proposed, then control). The full study is 4 folds x 3 reps = 12 such jobs (24 models).
#   sbatch --job-name=dl-f0r0 train.sh 0            fold 0, repetition 0
#   sbatch --job-name=dl-f1r0 train.sh 1            fold 1, repetition 0   (max 2 jobs per user, max 2 GPUs per team)
#   sbatch --job-name=dl-f0r12 train.sh 0 1 2       fold 0, repetitions 1 and 2
#   sbatch --time=30:00:00 train.sh 0               more time (partition limit: 3 days)
#   sbatch --gres=gpu:rtx3090:1 train.sh 0          a specific card (names: sinfo -p cw -o '%N %G')
# --time: measure the epoch time in the smoke test, then ask a little above (epochs x 2 arms x reps + evaluation).
# If a job stops (time limit, node problem): submit THE SAME command again. Finished models are skipped and the
# unfinished one continues from its last finished epoch (.resume file in $TEAM/cache/results_3cls_full).
set -eo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"            # submit every job from the repo root
source "$REPO/scripts/slurm/setup/env.sh"
cd "$REPO/src/models_24"
module load conda
conda activate dl
FOLD="${1:-0}"; shift || true
REPS="${*:-0}"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -u train.py --stage train --folds $FOLD --reps $REPS
