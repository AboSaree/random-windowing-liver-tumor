#!/bin/bash
#SBATCH --job-name=torch-setup
#SBATCH --partition=cw
#SBATCH --gres=gpu:1
#SBATCH --time=00:45:00
#SBATCH --output=logs/torch-%j.out
#SBATCH --error=logs/torch-%j.err
set -euo pipefail
cd /data/iyassine/cw-26-dl-5/code
module load conda
conda activate dl_clean
INDEX="https:""/""/download.pytorch.org/whl/cu132"
echo "=== Installing PyTorch ==="
python -m pip install torch==2.14.1 --index-url "$INDEX" --no-cache-dir
echo "=== Testing GPU ==="
python -c 'import torch; print("PyTorch:",torch.__version__); print("CUDA:",torch.cuda.is_available()); print("GPU:",torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NOT FOUND"); assert torch.cuda.is_available(), "CUDA unavailable"; print("GPU TEST PASSED")'
