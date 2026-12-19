import os, re, glob, json, csv, argparse
import numpy as np
import torch
import torch.nn as nn
import SimpleITK as sitk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEAM = "/data/iyassine/cw-26-dl-5"
CACHE_DIR = f"{TEAM}/cache"
RESULTS_DIR = f"{CACHE_DIR}/results_random_8020"
CKPT = f"{RESULTS_DIR}/model_epoch31.pt"
SPLIT_PATH = f"{RESULTS_DIR}/split_80_20.json"
LOSS_CSV = f"{RESULTS_DIR}/training_losses_epoch31.csv"

# Same inference settings as train_single.py
N_CLASSES = 3
TUMOR_LABEL = 2
PAD_HU = -1024
L_BASE, W_BASE = 65, 169
GAUSSIAN_BLEND = True
PROB_RESAMPLE = True
NEW_SPACING = (1.5, 1.5, 1.5)
WIN, OVERLAP, BS = 96, 0.5, 4


def conv_block(i, mid, o):
    return nn.Sequential(
        nn.Conv3d(i, mid, 3, padding=1, bias=False),
        nn.BatchNorm3d(mid),
        nn.LeakyReLU(0.01, inplace=True),
        nn.Conv3d(mid, o, 3, padding=1, bias=False),
        nn.BatchNorm3d(o),
        nn.LeakyReLU(0.01, inplace=True),
    )


class UNet3D(nn.Module):
    def __init__(self, in_ch=1, n_cls=3, base=32):
        super().__init__()
        c = lambda l: base * 2 ** l
        self.enc = nn.ModuleList([
            conv_block(in_ch if l == 0 else c(l), c(l), c(l + 1))
            for l in range(4)
        ])
        self.pool = nn.MaxPool3d(2)
        self.up = nn.ModuleList([
            nn.ConvTranspose3d(c(l + 2), c(l + 2), 2, stride=2)
            for l in (2, 1, 0)
        ])
        self.dec = nn.ModuleList([
            conv_block(c(l + 2) + c(l + 1), c(l + 1), c(l + 1))
            for l in (2, 1, 0)
        ])
        self.heads = nn.ModuleList([
            nn.Conv3d(c(l + 1), n_cls, 1) for l in (2, 1, 0)
        ])

    def forward(self, x):
        skips = []
        for i, enc in enumerate(self.enc):
            x = enc(x if i == 0 else self.pool(x))
            skips.append(x)
        outs = []
        for up, dec, head, skip in zip(
            self.up, self.dec, self.heads, skips[-2::-1]
        ):
            x = dec(torch.cat([up(x), skip], 1))
            outs.append(head(x))
        outs = outs[::-1]
        return outs if self.training else outs[0]


def pad_to_min(x, size, value):
    pad = [(0, max(0, size - n)) for n in x.shape]
    return np.pad(x, pad, constant_values=value) if any(b for _, b in pad) else x


def starts(n, win, stride):
    s = list(range(0, max(n - win, 0) + 1, stride))
    if s[-1] != max(n - win, 0):
        s.append(max(n - win, 0))
    return s


def gaussian_weight(win, sigma_scale=1 / 8):
    ax = np.arange(win) - (win - 1) / 2
    g = np.exp(-(ax ** 2) / (2 * (win * sigma_scale) ** 2))
    w = g[:, None, None] * g[None, :, None] * g[None, None, :]
    return np.maximum(w / w.max(), 1e-8).astype(np.float32)


def sliding_window(x, infer, win=96, overlap=0.5, bs=4):
    assert min(x.shape) >= win
    stride = max(1, int(win * (1 - overlap)))
    g = gaussian_weight(win) if GAUSSIAN_BLEND else np.ones(
        (win, win, win), np.float32
    )
    acc = None
    cnt = np.zeros(x.shape, np.float32)
    D, H, W = x.shape
    coords = [
        (d, h, w)
        for d in starts(D, win, stride)
        for h in starts(H, win, stride)
        for w in starts(W, win, stride)
    ]
    for b in range(0, len(coords), bs):
        cb = coords[b:b + bs]
        batch = np.stack([
            x[d:d+win, h:h+win, w:w+win] for d, h, w in cb
        ])[:, None]
        for p, (d, h, w) in zip(infer(batch), cb):
            if acc is None:
                acc = np.zeros((p.shape[0],) + x.shape, np.float32)
            acc[:, d:d+win, h:h+win, w:w+win] += p * g
            cnt[d:d+win, h:h+win, w:w+win] += g
    return acc / cnt


def predict_prob(model, vol_hu, device):
    model.eval()
    D, H, W = vol_hu.shape
    vol = pad_to_min(vol_hu.astype(np.float32), WIN, PAD_HU)
    lower = L_BASE - W_BASE / 2
    upper = L_BASE + W_BASE / 2
    x = (np.clip(vol, lower, upper) - lower) / (upper - lower)

    def infer(batch):
        t = torch.from_numpy(batch).to(device)
        with torch.autocast(
            device_type="cuda", dtype=torch.float16,
            enabled=(device.type == "cuda")
        ):
            out = model(t)
        return torch.softmax(out.float(), 1).detach().cpu().numpy()

    return sliding_window(x, infer, WIN, OVERLAP, BS)[:, :D, :H, :W]


def resample_to_ref(arr, ref_img, interpolator):
    p = sitk.GetImageFromArray(arr)
    p.SetSpacing(NEW_SPACING)
    p.SetOrigin(ref_img.GetOrigin())
    p.SetDirection(ref_img.GetDirection())
    rs = sitk.ResampleImageFilter()
    rs.SetReferenceImage(ref_img)
    rs.SetDefaultPixelValue(0)
    rs.SetInterpolator(interpolator)
    return sitk.GetArrayFromImage(rs.Execute(p))


def to_original_grid(prob, ref_img):
    if not PROB_RESAMPLE:
        lab = prob.argmax(0).astype(np.uint8)
        return resample_to_ref(
            lab, ref_img, sitk.sitkNearestNeighbor
        ) == TUMOR_LABEL

    best = idx = None
    for c in range(prob.shape[0]):
        o = resample_to_ref(
            np.ascontiguousarray(prob[c], dtype=np.float32),
            ref_img, sitk.sitkLinear
        )
        if best is None:
            best = o
            idx = np.zeros(o.shape, np.uint8)
        else:
            m = o > best
            best = np.where(m, o, best)
            idx[m] = c
    return idx == TUMOR_LABEL


def dice_score(pred, gt):
    den = pred.sum() + gt.sum()
    return float(2 * (pred & gt).sum() / den) if den > 0 else float("nan")


def get_val_ids(split):
    # Accommodate the key names used by the saved split JSON.
    for key in ("val_ids", "validation_ids", "val", "validation"):
        if key in split and isinstance(split[key], list):
            return [int(x) for x in split[key]]
    raise KeyError(f"Cannot identify validation IDs. Split keys: {list(split)}")


def case_number(path):
    m = re.search(r"(\d+)(?=\.nii)", os.path.basename(path))
    if not m:
        raise ValueError(f"Cannot extract case number from {path}")
    return int(m.group(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", default=TEAM)
    args = ap.parse_args()

    global CACHE_DIR, RESULTS_DIR, CKPT, SPLIT_PATH, LOSS_CSV
    CACHE_DIR = f"{args.team}/cache"
    RESULTS_DIR = f"{CACHE_DIR}/results_random_8020"
    CKPT = f"{RESULTS_DIR}/model_epoch31.pt"
    SPLIT_PATH = f"{RESULTS_DIR}/split_80_20.json"
    LOSS_CSV = f"{RESULTS_DIR}/training_losses_epoch31.csv"
    os.makedirs(RESULTS_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    assert int(ck["epoch"]) == 31, f"Unexpected checkpoint epoch: {ck['epoch']}"
    assert ck["windowing"] == "random"
    assert int(ck["cfg"]["BASE"]) == 32
    assert int(ck["cfg"]["PATCH"]) == 96

    model = UNet3D(base=32).to(device)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    print("Loaded checkpoint epoch", ck["epoch"])

    with open(SPLIT_PATH) as f:
        split = json.load(f)
    val_ids = get_val_ids(split)
    print("Validation cases:", len(val_ids))

    data_root = f"{args.team}/raw/lits"
    vols = sorted(
        glob.glob(f"{data_root}/**/volume-*.nii*", recursive=True),
        key=case_number
    )
    segs = sorted(
        glob.glob(f"{data_root}/**/segmentation-*.nii*", recursive=True),
        key=case_number
    )
    assert len(vols) == 131 and len(segs) == 131, (
        f"Expected 131 volumes and segmentations; got {len(vols)}, {len(segs)}"
    )
    vol_by_id = {case_number(p): p for p in vols}
    seg_by_id = {case_number(p): p for p in segs}

    rows = []
    for n, i in enumerate(val_ids, 1):
        print(f"[{n}/{len(val_ids)}] Case index {i}", flush=True)
        if i not in vol_by_id or i not in seg_by_id:
            raise KeyError(f"Case {i} not found in NIfTI files")

        gt_img = sitk.ReadImage(seg_by_id[i])
        gt = sitk.GetArrayFromImage(gt_img) == TUMOR_LABEL
        gt_voxels = int(gt.sum())

        img_path = f"{CACHE_DIR}/{i:03d}_img.npy"
        if not os.path.exists(img_path):
            raise FileNotFoundError(img_path)

        vol_hu = np.load(img_path)
        prob = predict_prob(model, vol_hu, device)
        pred = to_original_grid(prob, gt_img)

        pred_dir = f"{RESULTS_DIR}/validation_epoch31/predictions"
        os.makedirs(pred_dir, exist_ok=True)
        pred_img = sitk.GetImageFromArray(pred.astype(np.uint8))
        pred_img.CopyInformation(gt_img)
        pred_path = f"{pred_dir}/lits_{i:03d}_tumor_pred.nii.gz"
        sitk.WriteImage(pred_img, pred_path)
        pred_voxels = int(pred.sum())

        if gt_voxels == 0:
            rows.append({
                "case_index": i, "case_id": case_number(seg_by_id[i]),
                "status": "skipped_no_gt_tumor", "dice": "",
                "gt_tumor_voxels": 0, "pred_tumor_voxels": pred_voxels,
                "intersection": 0, "false_positive_voxels": pred_voxels,
                "false_negative_voxels": 0
            })
            continue

        intersection = int((pred & gt).sum())
        dice = dice_score(pred, gt)
        rows.append({
            "case_index": i, "case_id": case_number(seg_by_id[i]),
            "status": "scored", "dice": dice,
            "gt_tumor_voxels": gt_voxels,
            "pred_tumor_voxels": pred_voxels,
            "intersection": intersection,
            "false_positive_voxels": int((pred & ~gt).sum()),
            "false_negative_voxels": int((~pred & gt).sum())
        })
        print(f"  Tumor Dice: {dice:.5f}", flush=True)
        print(f"  Saved prediction: {pred_path}", flush=True)

    csv_path = f"{RESULTS_DIR}/validation_epoch31_per_case.csv"
    fields = [
        "case_index", "case_id", "status", "dice",
        "gt_tumor_voxels", "pred_tumor_voxels", "intersection",
        "false_positive_voxels", "false_negative_voxels"
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    scored = [r for r in rows if r["status"] == "scored"]
    scores = np.array([float(r["dice"]) for r in scored], dtype=float)
    if len(scores) == 0:
        raise RuntimeError("No tumor-positive validation cases were scored")

    summary = {
        "checkpoint_epoch": int(ck["epoch"]),
        "windowing": ck["windowing"],
        "validation_cases_total": len(val_ids),
        "tumor_positive_cases_scored": len(scores),
        "no_tumor_cases_skipped": len(val_ids) - len(scores),
        "mean_tumor_dice": float(np.mean(scores)),
        "std_tumor_dice_population": float(np.std(scores)),
        "median_tumor_dice": float(np.median(scores)),
        "min_tumor_dice": float(np.min(scores)),
        "max_tumor_dice": float(np.max(scores)),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    }
    with open(f"{RESULTS_DIR}/validation_epoch31_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Per-case validation Dice
    plt.figure(figsize=(12, 5))
    plt.bar(
        [str(r["case_id"]) for r in scored],
        [float(r["dice"]) for r in scored]
    )
    plt.xlabel("Case ID")
    plt.ylabel("Tumor Dice")
    plt.title("Epoch 31 — Validation Tumor Dice per Case")
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/validation_epoch31_dice_per_case.png", dpi=160)
    plt.close()

    # Training loss curve (training losses only; no fabricated validation curve)
    if os.path.exists(LOSS_CSV):
        epochs, losses = [], []
        with open(LOSS_CSV) as f:
            for r in csv.DictReader(f):
                epochs.append(int(r["epoch"]))
                losses.append(float(r["training_loss"]))
        plt.figure(figsize=(8, 5))
        plt.plot(epochs, losses, marker="o", markersize=3)
        plt.xlabel("Epoch")
        plt.ylabel("Training Loss")
        plt.title("Training Loss — Epochs 1 to 31")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f"{RESULTS_DIR}/training_loss_epoch31.png", dpi=160)
        plt.close()

    print("\n===== VALIDATION SUMMARY =====")
    print(json.dumps(summary, indent=2))
    print("\nSaved:", csv_path)
    print("Saved:", f"{RESULTS_DIR}/validation_epoch31_summary.json")
    print("Saved validation Dice and training loss graphs.")


if __name__ == "__main__":
    main()
