import os
import pandas as pd
import numpy as np

BASE = (os.environ["TEAM"] + "/cache") if os.environ.get("TEAM") else "../cache"
BASE = BASE + "/results_random_8020"
path = BASE + "/hepaticvessel_external_epoch31/per_case_results.csv"
df = pd.read_csv(path)

print("COLUMNS:", df.columns.tolist())

gt = df["gt_tumor_voxels"] > 0
pred = df["pred_tumor_voxels"] > 0

TP = int((gt & pred).sum())
FN = int((gt & ~pred).sum())
FP = int((~gt & pred).sum())
TN = int((~gt & ~pred).sum())

precision = TP / (TP + FP) if TP + FP else 0
recall = TP / (TP + FN) if TP + FN else 0
f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0

gt_vox = df["gt_tumor_voxels"].sum()
pred_vox = df["pred_tumor_voxels"].sum()
intersection = df["intersection"].sum()
global_dice = 2 * intersection / (gt_vox + pred_vox)

print("\n========== EXTERNAL TEST METRICS ==========")
print("Cases:", len(df))
print(f"TP: {TP} | FP: {FP} | FN: {FN} | TN: {TN}")
print(f"Patient-level Precision: {precision:.6f}")
print(f"Patient-level Recall:    {recall:.6f}")
print(f"Patient-level F1:        {f1:.6f}")
print(f"Global Dice:             {global_dice:.6f}")
print("===========================================")

results = {
    "TP": TP,
    "FP": FP,
    "FN": FN,
    "TN": TN,
    "Precision": precision,
    "Recall": recall,
    "F1": f1,
    "Global_Dice": global_dice
}

pd.DataFrame([results]).to_csv(
    BASE + "/external_metrics_epoch31.csv",
    index=False
)

print("\nResults saved successfully!")
