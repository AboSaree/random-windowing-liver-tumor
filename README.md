# Random Windowing for Liver Tumor Segmentation

3D U-Net tumor segmentation on **LiTS** (131 CT volumes), comparing **Random Windowing** (random CT intensity
window during training) against **Fixed Windowing**, with an external test on **Medical Segmentation Decathlon
Task08 (HepaticVessel, 303 cases)**. Training runs on a Slurm GPU cluster (partition `cw`).

## Status

| Experiment | What it is | Status |
|---|---|---|
| **Single model 80/20** | One 3D U-Net, Random Windowing, fixed seeded 80/20 split stratified by tumor presence | **Done.** Validated at epochs 5-31, external test on HepaticVessel, analysis tables and plots |
| **Single model 80/20, Fixed Windowing** | Same pipeline with a fixed window | Scripts prepared (`train_fixed.*`, `smoke_fixed.sh`), **not run yet** |
| **24-model study** | 4 folds x 3 repetitions x 2 arms (proposed vs control) | Data prep and smoke test done (`results/models_24/`); **full training not run yet** |
| 2D / 2.5D DeepLabv3+ | Notebook baselines | Notebooks only (`notebooks/`) |

Results of the single-model run must not be presented as results of the 24-model study.

## Results (single model, Random Windowing, epoch 31)

Validation = 26 held-out LiTS cases (23 tumor-positive). External = HepaticVessel, 303 tumor-positive cases.

| | Validation | External (HepaticVessel) |
|---|---|---|
| Mean patient Dice | 0.553 | 0.533 |
| Global (voxel) Dice | 0.629 | 0.639 |
| Patient-level detection sensitivity | 0.913 (21/23) | 0.957 (290/303) |
| Patient-level precision | 0.913 | 1.000 |

Dice per validation epoch (mean patient Dice): 0.280 (ep 5), 0.411 (10), 0.502 (15), 0.457 (20), 0.472 (25), 0.515 (30), 0.553 (31).
External specificity is undefined because every external case contains a tumor.
All tables, plots and per-case CSVs: `results/single_model_8020/`.

## Repository layout

```
configs/        YAML configs (placeholders for the planned models) + split_80_20.json (the data split)
docs/           proposal / literature review / workflow PDFs, run guides for each experiment
notebooks/      CT_Liver_Deeplabv3+ (Scratch, Pretrained) 2D notebooks, DL_Project_Full_Notebook (original 3D notebook)
scripts/slurm/
  setup/                  env.sh (set TEAM here), conda env, torch / SimpleITK install, unzip.sh (shared by both studies)
  single_model_8020/      smoke / train / validation / external-test / analysis jobs
  models_24/              prep / smoke / train / summary / external jobs
src/
  single_model_8020/      train_single.py (core), train_random.py, train_fixed.py, evaluate_*.py, final_analysis.py, ...
  models_24/              train.py (all stages of the 24-model study)
  data/, models/, ...     empty placeholders for a future refactor of the code into modules
results/
  single_model_8020/      validation + external results, tables, plots, split, run logs (logs/)
  models_24/              folds_by_rep.json, smoke_test.json
tests/
logs/                     Slurm job output (not tracked)
```

## How to run (cluster)

Submit **every job from the repo root**: the scripts find `env.sh` and `src/` from there.

```bash
git clone https://github.com/AboSaree/random-windowing-liver-tumor.git && cd random-windowing-liver-tumor
mkdir -p logs
# edit TEAM in scripts/slurm/setup/env.sh, then once:
bash scripts/slurm/setup/setup_env.sh
sbatch scripts/slurm/setup/unzip.sh                 # LiTS zips -> $TEAM/raw/lits
```

Expected data layout: `$TEAM/raw/lits/` (volume-*.nii, segmentation-*.nii), `$TEAM/raw/Task08_HepaticVessel/`,
`$TEAM/cache/` (preprocessed cache + results written by the jobs).

**Single model 80/20** (`scripts/slurm/single_model_8020/`), in this order:

| Step | Command | Notes |
|---|---|---|
| 1 | `sbatch .../smoke_random.sh` | smoke test, run first |
| 2 | `sbatch .../train_random.sh` | resumable: re-submit the same command if the time limit hits |
| 3 | `sbatch .../validate_all_checkpoints.sbatch` | validation at epochs 5, 10, ..., 30 |
| 4 | `sbatch .../validation_epoch31.sh` | final validation |
| 5 | `sbatch .../eval_hepaticvessel_epoch31.sbatch` | external test |
| 6 | `python src/single_model_8020/calculate_external_metrics.py` | patient-level detection metrics (needs `TEAM` set) |
| 7 | `sbatch .../final_analysis.sh` | tables, plots, confusion matrices |

`train_random_gpu.sh` is the variant used for the final training run (pinned to `gpu-01`, 1 data worker).
`eval_epoch31.sbatch` is an earlier validation launcher; `gpu_preprocess_smoke.*` tests the GPU preprocessing path.
The Fixed Windowing experiment uses `smoke_fixed.sh` then `train_fixed.sh` and writes to `$TEAM/cache/results_fixed_8020/`.

**24-model study** (`scripts/slurm/models_24/`): `prep.sh`, `smoke.sh`, `train.sh <fold> [reps]` (12 jobs of 2 models),
`cpu_stage.sh summary`, `external.sh`. Details: `docs/models_24_cluster_guide.md`.

Details for each experiment are in `docs/single_model_8020_guide.md` and `docs/models_24_cluster_guide.md`.

## What is not in this repo

- **Data** (LiTS, HepaticVessel) and the preprocessed cache.
- **Checkpoints** (`*.pt`, `*.resume`, about 229 MB each; blocked by `.gitignore`). The epoch-31 model lives in
  `$TEAM/cache/results_random_8020/model_epoch31.pt` on the cluster.
- `calculate_segmentation_metrics.py` (voxel-level external metrics, produces `external_voxel_metrics_*.csv`): kept on the cluster, add it to `src/single_model_8020/` if needed.

## Notes

- The cluster paths (`TEAM=/data/iyassine/cw-26-dl-5`, the `dl_clean` conda env) are specific to this team; change them in
  `scripts/slurm/setup/env.sh`. Two sbatch files call the conda Python by absolute path; override it with `PY=/path/to/python`.
- `evaluate_epoch31.py` and `evaluate_hepaticvessel_epoch31.py` have `TEAM` hard-coded at the top.
