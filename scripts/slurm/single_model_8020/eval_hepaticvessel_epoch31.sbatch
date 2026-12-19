#!/bin/bash
#SBATCH --job-name=hepatic-ext
#SBATCH --partition=cw
#SBATCH --nodelist=gpu-01
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

set -e

REPO="${SLURM_SUBMIT_DIR:-$PWD}"            # submit every job from the repo root
source "$REPO/scripts/slurm/setup/env.sh"
cd "$REPO/src/single_model_8020"
module load conda/26.3.2
conda activate dl_clean

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

echo "========== GPU CHECK =========="
nvidia-smi

python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); assert torch.cuda.is_available(), 'GPU is not available!'"

echo "========== START HEPATICVESSEL EXTERNAL TEST =========="
python -u evaluate_hepaticvessel_epoch31.py 2>&1 | tee "$REPO/logs/hepaticvessel_external_epoch31.log"

echo "========== EXTERNAL TEST COMPLETED =========="
