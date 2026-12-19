#!/bin/bash
#SBATCH --job-name=eval-epoch31
#SBATCH --partition=cw
#SBATCH --nodelist=gpu-01
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"            # submit every job from the repo root
export TEAM=/data/iyassine/cw-26-dl-5
cd "$REPO/src/single_model_8020"
PY="${PY:-/home/menna.mahmoud06/.conda/envs/dl_clean/bin/python}"   # override with PY=... if needed

"$PY" evaluate_epoch31.py --team "$TEAM"
