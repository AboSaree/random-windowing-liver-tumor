#!/bin/bash
#SBATCH --job-name=unzip-lits
#SBATCH --partition=cw
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# Unzips Training_Batch1.zip / Training_Batch2.zip from $TEAM/raw/lits_zips into $TEAM/raw/lits.   Submit:  sbatch unzip.sh
set -eo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"            # submit from the repo root
source "$REPO/scripts/slurm/setup/env.sh"
mkdir -p "$TEAM/raw/lits"
shopt -s nullglob
zips=("$TEAM"/raw/lits_zips/Training_Batch*.zip)
[ ${#zips[@]} -gt 0 ] || { echo "no Training_Batch*.zip in $TEAM/raw/lits_zips"; exit 1; }
for z in "${zips[@]}"; do
  echo "unzipping $z"
  unzip -q -o "$z" -d "$TEAM/raw/lits"
done
echo "volumes: $(find "$TEAM/raw/lits" -name 'volume-*.nii*' | wc -l) | segmentations: $(find "$TEAM/raw/lits" -name 'segmentation-*.nii*' | wc -l)   (expected 131 / 131)"
df -h "$TEAM" | tail -1
