#!/bin/bash
#SBATCH --job-name=dl-external
#SBATCH --partition=cw
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
# External test on Task08_HepaticVessel with every trained model. Quick test:  sbatch external.sh --max-ext-cases 5
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"            # submit every job from the code/ folder
source ./env.sh
module load conda
conda activate dl
python -u train.py --stage external "$@"
