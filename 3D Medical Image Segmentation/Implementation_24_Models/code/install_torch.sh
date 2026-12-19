#!/bin/bash
#SBATCH --job-name=install-torch
#SBATCH --partition=cw
#SBATCH --gres=gpu:1
#SBATCH --time=00:45:00
#SBATCH --output=logs/torch-%j.out
#SBATCH --error=logs/torch-%j.err

set -euo pipefail
cd /data/iyassine/cw-26-dl-5/code

module load conda
conda activate dl_clean

echo "=== Installing PyTorch ==="
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu132

echo "=== Testing GPU ==="
python -c 'import torch; from importlib.metadata import version; ok=torch.cuda.is_available(); print("PyTorch:",version("torch")); print("CUDA available:",ok); print("GPU:",torch.cuda.get_device_name(0) if ok else "NOT FOUND"); assert ok, "CUDA unavailable"; print("GPU TEST PASSED")'
