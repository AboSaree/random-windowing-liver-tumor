import os
import re
import glob
import csv
import json
import numpy as np
import torch
import SimpleITK as sitk

from evaluate_epoch31 import (
    UNet3D,
    predict_prob,
    to_original_grid,
    TUMOR_LABEL,
    NEW_SPACING,
)

TEAM = "/data/iyassine/cw-26-dl-5"
DATA_ROOT = f"{TEAM}/raw/Task08_HepaticVessel"
CKPT = f"{TEAM}/cache/results_random_8020/model_epoch31.pt"
OUT_DIR = f"{TEAM}/cache/results_random_8020/hepaticvessel_external_epoch31"
PRED_DIR = f"{OUT_DIR}/predictions"

os.makedirs(PRED_DIR, exist_ok=True)


def case_id(path):
    match = re.search(r"hepaticvessel_(\d+)\.nii\.gz$", os.path.basename(path))
    if not match:
        raise ValueError(f"Cannot extract case ID from: {path}")
    return int(match.group(1))


def resample_image_to_model_spacing(image_path):
    image = sitk.ReadImage(image_path)

    old_size = image.GetSize()
    old_spacing = image.GetSpacing()

    new_size = [
        round(old_size[i] * old_spacing[i] / NEW_SPACING[i])
        for i in range(3)
    ]

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(NEW_SPACING)
    resampler.SetSize(new_size)
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetInterpolator(sitk.sitkLinear)

    resampled = resampler.Execute(image)
    volume_hu = sitk.GetArrayFromImage(resampled)

    return volume_hu, image


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, flush=True)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0), flush=True)

    # Load and verify the selected LiTS checkpoint.
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)

    assert int(ck["epoch"]) == 31
    assert ck["windowing"] == "random"
    assert int(ck["cfg"]["BASE"]) == 32
    assert int(ck["cfg"]["PATCH"]) == 96

    model = UNet3D(base=32).to(device)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()

    print("Loaded checkpoint:", CKPT, flush=True)
    print("Checkpoint epoch:", ck["epoch"], flush=True)

    # Match images and labels using their numeric case IDs.
    image_paths = glob.glob(f"{DATA_ROOT}/imagesTr/*.nii.gz")
    label_paths = glob.glob(f"{DATA_ROOT}/labelsTr/*.nii.gz")

    images = {case_id(p): p for p in image_paths}
    labels = {case_id(p): p for p in label_paths}

    common_ids = sorted(set(images) & set(labels))

    if len(images) != 303 or len(labels) != 303 or len(common_ids) != 303:
        raise RuntimeError(
            f"Unexpected dataset: images={len(images)}, "
            f"labels={len(labels)}, matched={len(common_ids)}"
        )

    print(f"Matched labeled cases: {len(common_ids)}", flush=True)
    print("Ground-truth tumor label:", TUMOR_LABEL, flush=True)

    rows = []

    for n, cid in enumerate(common_ids, 1):
        print(f"\n[{n}/{len(common_ids)}] Case {cid:03d}", flush=True)

        # Resample CT exactly to the model's 1.5 mm input spacing.
        vol_hu, original_img = resample_image_to_model_spacing(images[cid])

        # Read ground truth on its original grid.
        gt_img = sitk.ReadImage(labels[cid])
        gt_array = sitk.GetArrayFromImage(gt_img)

        if not (
            original_img.GetSize() == gt_img.GetSize()
            and np.allclose(original_img.GetSpacing(), gt_img.GetSpacing())
            and np.allclose(original_img.GetOrigin(), gt_img.GetOrigin())
            and np.allclose(original_img.GetDirection(), gt_img.GetDirection())
        ):
            raise RuntimeError(
                f"Image/label geometry mismatch for case {cid:03d}. "
                "Check the original dataset alignment before scoring."
            )

        # Predict probabilities and map them back to the original GT grid.
        prob = predict_prob(model, vol_hu, device)
        pred = to_original_grid(prob, gt_img)

        # HepaticVessel label 2 = Tumour; label 1 = Vessel, not tumor.
        gt = gt_array == TUMOR_LABEL

        gt_voxels = int(gt.sum())
        pred_voxels = int(pred.sum())
        intersection = int((pred & gt).sum())
        fp = int((pred & ~gt).sum())
        fn = int((~pred & gt).sum())

        if gt_voxels > 0:
            dice = 2.0 * intersection / (pred_voxels + gt_voxels)
            status = "scored"
            print(f"  Tumor Dice: {dice:.5f}", flush=True)
        else:
            dice = ""
            status = "empty_gt"
            print(f"  No ground-truth tumor; predicted voxels: {pred_voxels}", flush=True)

        rows.append({
            "case_id": cid,
            "status": status,
            "dice": dice,
            "gt_tumor_voxels": gt_voxels,
            "pred_tumor_voxels": pred_voxels,
            "intersection": intersection,
            "false_positive_voxels": fp,
            "false_negative_voxels": fn,
        })

        # Save binary tumor prediction on the original image grid.
        pred_img = sitk.GetImageFromArray(pred.astype(np.uint8))
        pred_img.CopyInformation(gt_img)

        pred_path = f"{PRED_DIR}/hepaticvessel_{cid:03d}_tumor_pred.nii.gz"
        sitk.WriteImage(pred_img, pred_path)

    # Save per-case results.
    csv_path = f"{OUT_DIR}/per_case_results.csv"
    fields = [
        "case_id", "status", "dice", "gt_tumor_voxels",
        "pred_tumor_voxels", "intersection",
        "false_positive_voxels", "false_negative_voxels",
    ]

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    # Aggregate Dice over tumor-positive cases only.
    scored = [r for r in rows if r["status"] == "scored"]
    scores = np.array([float(r["dice"]) for r in scored], dtype=float)
    empty_gt = [r for r in rows if r["status"] == "empty_gt"]

    if len(scores) == 0:
        raise RuntimeError("No tumor-positive HepaticVessel cases were found.")

    summary = {
        "dataset": "Task08_HepaticVessel",
        "checkpoint": CKPT,
        "checkpoint_epoch": int(ck["epoch"]),
        "windowing": ck["windowing"],
        "input_spacing_mm": list(NEW_SPACING),
        "tumor_label": TUMOR_LABEL,
        "total_cases": len(rows),
        "tumor_positive_cases_scored": len(scored),
        "empty_tumor_gt_cases": len(empty_gt),
        "mean_tumor_dice": float(np.mean(scores)),
        "std_tumor_dice_population": float(np.std(scores)),
        "median_tumor_dice": float(np.median(scores)),
        "min_tumor_dice": float(np.min(scores)),
        "max_tumor_dice": float(np.max(scores)),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
    }

    summary_path = f"{OUT_DIR}/summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n========== EXTERNAL TEST SUMMARY ==========", flush=True)
    for key, value in summary.items():
        print(f"{key}: {value}", flush=True)

    print("\nSaved files:", flush=True)
    print("Per-case CSV:", csv_path, flush=True)
    print("Summary JSON:", summary_path, flush=True)
    print("Prediction masks:", PRED_DIR, flush=True)


if __name__ == "__main__":
    main()
