#!/bin/bash
#SBATCH --job-name=dl-train-rand
#SBATCH --partition=cw
#SBATCH --nodelist=gpu-01
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=60:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"            # submit every job from the repo root
source "$REPO/scripts/slurm/setup/env.sh"
cd "$REPO/src/single_model_8020"
module load conda
conda activate dl_clean
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
echo "===== GPU CHECK ====="
nvidia-smi
echo "===== STARTING FULL TRAINING ====="
python -u train_random.py --stage train --num-workers 1
