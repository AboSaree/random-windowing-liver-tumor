#!/bin/bash
#SBATCH --job-name=val-epoch31
#SBATCH --partition=cw
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source ./env.sh
module load conda
conda activate dl_clean

python -u evaluate_epoch31.py
