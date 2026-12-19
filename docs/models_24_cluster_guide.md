> **Repo layout note:** paths in this guide were written for a flat `$TEAM/code/` folder. In this repo, scripts live in `scripts/slurm/<experiment>/`, code in `src/<experiment>/`, and shared setup scripts in `scripts/slurm/setup/`. Submit every job from the **repo root**, e.g. `sbatch scripts/slurm/models_24/prep.sh`.

# Cluster version of DL_Project_Full_Notebook

`train.py` is generated from the notebook: the pipeline, 3D U-Net, loss, training loop, per-epoch resume and evaluation are
the notebook's code, unchanged. Only the Colab parts (Drive, unzip, /content, downloads) were replaced, and the run cells were
split into stages. One stage = one Slurm job.

## Folder layout (TEAM = /data/iyassine/cw-26-dl-5)

    $TEAM/raw/lits_zips/             Training_Batch1.zip, Training_Batch2.zip   (delete after unzip.sh)
    $TEAM/raw/lits/                  volume-*.nii, segmentation-*.nii
    $TEAM/raw/Task08_HepaticVessel/  optional (external test)
    $TEAM/cache/                     cache + results_3cls_full/ (*.pt, *.pt.resume, results.json, smoke_test.json)
    $TEAM/code/                      this folder: open it in Jupyter Lab / VS Code, submit all jobs from here

## Run order (submit every job from $TEAM/code)

    0. edit env.sh (team number); mkdir -p logs; bash setup_env.sh      # once: conda env "dl"
    1. sbatch unzip.sh                                                    # CPU
    2. sbatch prep.sh                                                     # CPU: mask fix, cache, dataset checks (resumable)
    3. sbatch smoke.sh                                                    # GPU: smoke test, unlocks full training
    4. sbatch --job-name=dl-f0r0 train.sh 0                               # GPU: fold 0, repetition 0 (proposed + control)
       sbatch --job-name=dl-f1r0 train.sh 1                               # fold 1 (max 2 jobs per user)
       ... then the other folds, and repetitions 1 and 2:  sbatch train.sh 0 1 2   (fold 0, reps 1 and 2)
       Full study = 4 folds x 3 repetitions = 12 jobs of 2 models each.
    5. sbatch cpu_stage.sh summary                                        # Dice table, Wilcoxon, Best_*_Model.pth
    6. sbatch external.sh                                                 # optional: HepaticVessel test
    7. sbatch cpu_stage.sh export                                         # optional: $TEAM/final_models.zip

If a job stops (time limit, node problem), submit the SAME command again: finished models are skipped, an unfinished
one continues from its last finished epoch.

## Notes

* `DL_Project_Full_Notebook.ipynb` is the original Colab notebook, kept for reference only. The cluster runs `train.py`.
* Every finished model also gets a loss curve file `{arm}_r{rep}_f{fold}.losses.json` (mean loss per epoch) next to its `.pt`.
* The script expects all 131 LiTS cases (same asserts as the notebook). For a dry run of the pipeline use a separate cache
  folder, e.g. `sbatch prep.sh --cache-dir $TEAM/cache_test`, so test results never mix with the real ones.
* `--num-workers` defaults to 2 (notebook value). If the log shows the GPU waiting for data, try `sbatch train.sh 0` with
  `--num-workers 3` added in train.sh.
* `--local-cache /tmp/<you>_cache` copies the cache to the node's local disk before smoke / train / external (faster random reads).
* results.json is merge-safe: several fold jobs can run at the same time.
* Time: read the epoch time in the smoke test log and set `--time` a bit above (epochs x 2 arms x 3 repetitions per fold job).
