# Random Windowing for Liver Tumor Segmentation (LiTS, 3D U-Net)

Comparison of **Random Windowing** vs **Fixed Windowing** for liver tumor segmentation on LiTS,
with an external test on Medical Segmentation Decathlon Task08 (HepaticVessel).

Two experiment packages live in this repo. Do not mix their results.

| Experiment | Code | Slurm | Results |
|---|---|---|---|
| Single model, 80/20 split (Random Windowing) | `src/single_model_8020/` | `scripts/slurm/single_model_8020/` | `results/single_model_8020/` |
| Full study: 4 folds x 3 reps x 2 arms = 24 models | `src/models_24/` | `scripts/slurm/models_24/` | (not run yet) |

## Layout

```
configs/                       YAML configs + split_80_20.json (data split)
docs/                          proposal / literature review PDFs + run guides per experiment
notebooks/                     exploratory notebooks (2D DeepLabv3+, original 3D notebook)
scripts/slurm/setup/           env.sh, conda/torch/SimpleITK install, unzip.sh (shared)
scripts/slurm/models_24/       jobs for the 24-model study
scripts/slurm/single_model_8020/  jobs for the single-model study
src/                           training / evaluation code
results/single_model_8020/     validation + external results, plots, tables
tests/
```

## Running on the cluster

Submit **every job from the repo root** (the scripts find `env.sh` and `src/` from there).

```bash
mkdir -p logs
# 0. edit TEAM in scripts/slurm/setup/env.sh, then once:
bash scripts/slurm/setup/setup_env.sh
sbatch scripts/slurm/setup/unzip.sh                       # unzip LiTS into $TEAM/raw/lits

# Single model 80/20 (Random Windowing)
sbatch scripts/slurm/single_model_8020/smoke_random.sh    # smoke test first
sbatch scripts/slurm/single_model_8020/train_random.sh    # re-submit to resume if time runs out
sbatch scripts/slurm/single_model_8020/validation_epoch31.sh
sbatch scripts/slurm/single_model_8020/final_analysis.sh

# 24-model study
sbatch scripts/slurm/models_24/prep.sh
sbatch scripts/slurm/models_24/smoke.sh
sbatch scripts/slurm/models_24/train.sh 0                 # fold 0 (see docs/models_24_cluster_guide.md)
```

Data, checkpoints (`*.pt`) and logs are not tracked (see `.gitignore`).

## Single-model 80/20 results (Random Windowing, epoch 31)

External test (HepaticVessel, 303 cases): patient-level recall 0.957, precision 1.000, global Dice 0.639.
Full tables and plots: `results/single_model_8020/`.
