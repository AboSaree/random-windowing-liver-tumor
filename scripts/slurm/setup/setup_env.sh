#!/bin/bash
# Run ONCE on the login node:  bash setup_env.sh      (package installs only; if it is refused, run it inside a CPU Jupyter/VS Code session)
set -eo pipefail
cd "$(dirname "$0")/../../.."
module load conda
conda create -n dl python=3.11 -y
conda activate dl
pip install -r requirements.txt
pip install torch                           # check "Software: Conda and Modules" in the wiki if the CUDA build does not fit the GPU driver
pip install jupyterlab ipykernel
python -m ipykernel install --user --name dl --display-name "Python (dl)"
python -c "import torch, SimpleITK, nibabel, scipy; print('torch', torch.__version__, '| cuda available here:', torch.cuda.is_available(), '(False is expected on the login node)')"
