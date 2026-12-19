#!/bin/bash
#SBATCH --job-name=dl-prep
#SBATCH --partition=cw
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
# CPU only: grid check, mask fix, cache build, dataset checks. Resumable (re-submit if it stops).
#   sbatch prep.sh                                   real cache in $TEAM/cache
#   sbatch prep.sh --cache-dir $TEAM/cache_test      separate cache for tests (never mix with the real one)
set -eo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"            # submit every job from the repo root
source "$REPO/scripts/slurm/setup/env.sh"
cd "$REPO/src/models_24"
module load conda
conda activate dl_clean
python -u train.py --stage prep "$@"
