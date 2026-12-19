import os
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = (Path(os.environ["TEAM"]) / "cache" if os.environ.get("TEAM") else Path("../cache")) / "results_random_8020"
OUT = ROOT / "final_analysis_epoch31"
for d in ["tables", "plots", "per_epoch", "detection"]:
    (OUT / d).mkdir(parents=True, exist_ok=True)

epochs = [5, 10, 15, 20, 25, 30, 31]
epoch_rows = []
all_patient = []

for ep in epochs:
    f = ROOT / ("validation_epoch31_per_case.csv" if ep == 31 else f"validation_epoch{ep:03d}_per_case.csv")
    df = pd.read_csv(f)
    df["dataset"] = "Validation"
    df["epoch"] = ep
    df["gt_tumor_present"] = df["gt_tumor_voxels"].fillna(0) > 0
    df["pred_tumor_present"] = df["pred_tumor_voxels"].fillna(0) > 0
    all_patient.append(df)

    scored = df[df["status"] == "scored"].copy()
    dice = pd.to_numeric(scored["dice"], errors="coerce").dropna()
    inter = pd.to_numeric(scored["intersection"], errors="coerce").sum()
    gt = pd.to_numeric(scored["gt_tumor_voxels"], errors="coerce").sum()
    pred = pd.to_numeric(scored["pred_tumor_voxels"], errors="coerce").sum()
    micro = (2 * inter / (gt + pred)) if gt + pred else np.nan

    epoch_rows.append({
        "epoch": ep,
        "total_cases": len(df),
        "tumor_positive_cases": len(scored),
        "macro_patient_dice": dice.mean(),
        "micro_global_dice": micro,
        "median_patient_dice": dice.median(),
        "std_patient_dice": dice.std(ddof=0),
        "min_patient_dice": dice.min(),
        "max_patient_dice": dice.max()
    })

epoch_df = pd.DataFrame(epoch_rows)
epoch_df.to_csv(OUT / "per_epoch/validation_dice_per_epoch.csv", index=False)

val = pd.read_csv(ROOT / "validation_epoch31_per_case.csv")
ext = pd.read_csv(ROOT / "hepaticvessel_external_epoch31/per_case_results.csv")

val["dataset"] = "Validation"
ext["dataset"] = "External"
val["epoch"] = 31
ext["epoch"] = 31

combined = pd.concat([val, ext], ignore_index=True, sort=False)
for c in ["gt_tumor_voxels", "pred_tumor_voxels",
          "intersection", "false_positive_voxels", "false_negative_voxels", "dice"]:
    if c in combined:
        combined[c] = pd.to_numeric(combined[c], errors="coerce")

combined["gt_tumor_present"] = combined["gt_tumor_voxels"].fillna(0) > 0
combined["pred_tumor_present"] = combined["pred_tumor_voxels"].fillna(0) > 0

def detection(df):
    gt = df["gt_tumor_present"]
    pr = df["pred_tumor_present"]
    return {
        "TP": int((gt & pr).sum()),
        "FN": int((gt & ~pr).sum()),
        "FP": int((~gt & pr).sum()),
        "TN": int((~gt & ~pr).sum())
    }

combined.to_csv(OUT / "tables/combined_results.csv", index=False)
val.to_csv(OUT / "tables/validation_results.csv", index=False)
ext.to_csv(OUT / "tables/external_results.csv", index=False)

for df in (val, ext):
    df["gt_tumor_present"] = df["gt_tumor_voxels"].fillna(0) > 0
    df["pred_tumor_present"] = df["pred_tumor_voxels"].fillna(0) > 0

det = {}
for name, df in [("Validation", val), ("External", ext), ("Combined", combined)]:
    counts = detection(df)
    tp, fn, fp, tn = counts["TP"], counts["FN"], counts["FP"], counts["TN"]
    counts["sensitivity"] = tp / (tp + fn) if tp + fn else None
    counts["specificity"] = tn / (tn + fp) if tn + fp else None
    counts["precision"] = tp / (tp + fp) if tp + fp else None
    counts["accuracy"] = (tp + tn) / len(df) if len(df) else None
    det[name] = counts

pd.DataFrame([
    {"dataset": k, **v} for k, v in det.items()
]).to_csv(OUT / "detection/detection_metrics.csv", index=False)

summary = {
    "checkpoint_epoch": 31,
    "validation_cases": len(val),
    "validation_tumor_positive": int(val["gt_tumor_voxels"].fillna(0).gt(0).sum()),
    "external_cases": len(ext),
    "external_tumor_positive": int(ext["gt_tumor_voxels"].fillna(0).gt(0).sum()),
    "validation_mean_patient_dice": float(pd.to_numeric(val["dice"], errors="coerce").mean()),
    "external_mean_patient_dice": float(pd.to_numeric(ext["dice"], errors="coerce").mean()),
    "detection": det,
    "per_epoch": epoch_rows
}
with open(OUT / "final_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

# Per-epoch Dice curves
plt.figure(figsize=(9, 5))
plt.plot(epoch_df["epoch"], epoch_df["macro_patient_dice"], marker="o", label="Macro Dice")
plt.plot(epoch_df["epoch"], epoch_df["micro_global_dice"], marker="s", label="Micro Dice")
plt.xlabel("Epoch")
plt.ylabel("Dice")
plt.title("Validation Dice Across Epochs")
plt.xticks(epochs)
plt.grid(True, alpha=.3)
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "plots/dice_per_epoch.png", dpi=180)
plt.close()

# Validation vs external Dice distributions
plt.figure(figsize=(8, 5))
v = pd.to_numeric(val["dice"], errors="coerce").dropna()
e = pd.to_numeric(ext["dice"], errors="coerce").dropna()
plt.boxplot([v, e], tick_labels=["Validation", "External"])
plt.ylabel("Per-patient Dice")
plt.title("Epoch 31: Validation vs External")
plt.grid(True, axis="y", alpha=.3)
plt.tight_layout()
plt.savefig(OUT / "plots/validation_vs_external.png", dpi=180)
plt.close()

# Per-case Dice distributions
plt.figure(figsize=(9, 5))
plt.hist(v, bins=20, alpha=.65, label="Validation")
plt.hist(e, bins=20, alpha=.65, label="External")
plt.xlabel("Dice")
plt.ylabel("Number of cases")
plt.title("Epoch 31 Dice Distribution")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "plots/dice_distribution.png", dpi=180)
plt.close()

# Detection confusion matrices
for name, df in [("validation", val), ("external", ext), ("combined", combined)]:
    c = detection(df)
    matrix = np.array([[c["TN"], c["FP"]], [c["FN"], c["TP"]]])
    plt.figure(figsize=(5, 4))
    plt.imshow(matrix)
    plt.xticks([0, 1], ["Predicted No Tumor", "Predicted Tumor"])
    plt.yticks([0, 1], ["GT No Tumor", "GT Tumor"])
    for (i, j), value in np.ndenumerate(matrix):
        plt.text(j, i, str(value), ha="center", va="center")
    plt.title(f"{name.title()} Tumor Detection")
    plt.tight_layout()
    plt.savefig(OUT / f"plots/{name}_detection_confusion_matrix.png", dpi=180)
    plt.close()

print("FINAL ANALYSIS COMPLETED")
print("Output:", OUT.resolve())
print("Validation/External/Combined tables saved.")
print("Per-epoch Macro and Micro Dice saved.")
print("Detection metrics and plots saved.")
print(epoch_df.to_string(index=False))
print(pd.DataFrame([{"dataset": k, **v} for k, v in det.items()]).to_string(index=False))
