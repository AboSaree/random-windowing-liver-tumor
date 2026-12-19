#!/bin/bash
#SBATCH --job-name=install-sitk
#SBATCH --partition=cw
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
module load conda

conda run -n dl_clean python -m pip install SimpleITK --no-cache-dir

conda run -n dl_clean python -c 'import SimpleITK as sitk; print("SimpleITK:", sitk.Version())'
conda run -n dl_clean python -c 'import torch, numpy, scipy, nibabel, SimpleITK, pandas, matplotlib, tqdm; print("ALL IMPORTS OK"); print("CUDA:",torch.cuda.is_available())'

echo "INSTALLATION COMPLETED"
