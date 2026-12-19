#!/bin/bash
#SBATCH --job-name=dl-cpu
#SBATCH --partition=cw
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Small CPU stages:   sbatch cpu_stage.sh summary      (Dice table, Wilcoxon, Best_*_Model.pth)
#                     sbatch cpu_stage.sh export       (zip of all checkpoints in $TEAM/final_models.zip)
set -eo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"            # submit every job from the repo root
source "$REPO/scripts/slurm/setup/env.sh"
cd "$REPO/src/models_24"
module load conda
conda activate dl
python -u train.py --stage "$@"
