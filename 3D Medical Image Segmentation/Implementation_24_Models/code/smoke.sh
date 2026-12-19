#!/bin/bash
#SBATCH --job-name=dl-smoke
#SBATCH --partition=cw
#SBATCH --nodelist=gpu-01
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# Smoke test on a GPU (3 epochs x 50 steps per arm). Writes smoke_test.json, which unlocks the full training.
# Read the "peak GPU mem" and the epoch time in the log: they tell you the real training time.
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"            # submit every job from the code/ folder
source ./env.sh
module load conda
conda activate dl_clean
nvidia-smi --query-gpu=name,memory.total --format=csv
python -u train.py --stage smoke "$@"
