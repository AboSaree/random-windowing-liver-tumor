#!/bin/bash
#SBATCH --job-name=create_dl_env
#SBATCH --partition=cw
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/create-env-%j.out
#SBATCH --error=logs/create-env-%j.err

set -e

module load conda

echo "===== Starting environment setup ====="

# Remove only the incomplete environment
rm -rf "$HOME/.conda/envs/dl_clean"

# Use a separate package cache
export CONDA_PKGS_DIRS="$HOME/.conda/pkgs_dl_clean"

# Create a fresh environment
conda create -n dl_clean \
    -c conda-forge \
    python=3.11 pip certifi numpy scipy nibabel \
    pandas matplotlib tqdm ipykernel -y

# Activate and verify
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dl_clean

echo "===== Python version ====="
python --version

echo "===== Testing libraries ====="
python -c "import numpy, scipy, nibabel, pandas, matplotlib, tqdm; print('ALL LIBRARIES IMPORTED SUCCESSFULLY')"

echo "===== Environment setup completed ====="
