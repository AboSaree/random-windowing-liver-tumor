# Single-model 80/20 training deployment

- `train_single.py`: shared training implementation.
- `train_random.py` / `train_fixed.py`: entrypoints for Random / Fixed Windowing.
- `smoke_random.sh`, `train_random.sh`: current Random Windowing workflow.
- Fixed scripts are prepared for a later, separate Fixed Windowing experiment.

The implementation uses the existing `$TEAM/cache` data and does not rebuild it. Results are isolated under:
- `$TEAM/cache/results_random_8020/`
- `$TEAM/cache/results_fixed_8020/`

The split is fixed, seeded, 80/20, and stratified by tumor presence. It is saved as `split_80_20.json`.
A `.resume` state is saved after every epoch; full model+optimizer+scaler archival states are saved at epochs 5, 10, ..., 50.
The final validation evaluation runs once after training completes.

Run `sbatch smoke_random.sh` first. After it passes, run `sbatch train_random.sh`. If a job reaches the time limit, re-submit the same `train_random.sh`; it resumes from the last completed epoch.
