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
cd "${SLURM_SUBMIT_DIR:-$PWD}"            # submit every job from the code/ folder
source ./env.sh
module load conda
conda activate dl
python -u train.py --stage "$@"
