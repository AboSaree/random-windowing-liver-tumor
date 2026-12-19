#!/bin/bash
#SBATCH --job-name=final-analysis
#SBATCH --partition=cw
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source ./env.sh
module load conda
conda activate dl_clean
python -u final_analysis.py
