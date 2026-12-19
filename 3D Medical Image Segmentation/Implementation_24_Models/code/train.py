#!/usr/bin/env python
"""
Random Windowing for Liver Tumor Segmentation (3D): cluster version of DL_Project_Full_Notebook.ipynb

GENERATED from the notebook cells. The pipeline, the 3D U-Net, the loss, the training loop, the resume logic and the
evaluation are the notebook's code, unchanged. Only the Colab-specific parts were replaced (Drive mount, unzip, local
disk, downloads) and the notebook's run cells were split into stages, so that each stage is one Slurm job:

  --stage prep      CPU : check grids, fix LiTS masks 48-52, build the cache, run the dataset checks   (resumable)
  --stage smoke     GPU : smoke test (section 8b); it unlocks the full training (smoke_test.json)
  --stage train     GPU : train the models of the chosen --folds / --reps / --arms (resumable per epoch)
  --stage summary   CPU : tumor Dice table, Wilcoxon tests, Best_*_Model.pth
  --stage external  GPU : external test on Task08_HepaticVessel
  --stage export    CPU : zip all checkpoints + results.json into $TEAM/final_models.zip

Folders (TEAM = the team folder on the cluster, e.g. /data/iyassine/cw-26-dl-3):
  $TEAM/raw/lits/                  volume-*.nii, segmentation-*.nii
  $TEAM/raw/Task08_HepaticVessel/  optional, for the external test
  $TEAM/cache/                     cache + results_3cls_full/ (checkpoints, .resume files, results.json)
"""
import argparse
import os
import sys

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--stage", required=True, choices=["prep", "smoke", "train", "summary", "external", "export"])
ap.add_argument("--team", default=os.environ.get("TEAM"), help="team folder (default: $TEAM)")
ap.add_argument("--cache-dir", default=None, help="cache + results folder (default: $TEAM/cache). Use another folder for test runs.")
ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3], help="train / summary: folds to use (default 0 1 2 3)")
ap.add_argument("--reps", type=int, nargs="+", default=[0, 1, 2], help="repetitions of the 4-fold CV (default 0 1 2)")
ap.add_argument("--arms", nargs="+", default=["proposed", "control"], choices=["proposed", "control"], help="train: arms to train")
ap.add_argument("--num-workers", type=int, default=2, help="DataLoader workers (notebook value: 2)")
ap.add_argument("--local-cache", default=None, help="optional node-local folder: the cache is copied there before smoke/train/external (faster reads)")
ap.add_argument("--max-ext-cases", type=int, default=None, help="external: limit the number of cases (quick test)")
args = ap.parse_args()
STAGE = args.stage
if not args.team:
    sys.exit("set --team or the TEAM environment variable (the team folder, e.g. /data/iyassine/cw-26-dl-3)")
TEAM = args.team.rstrip("/")

import matplotlib
matplotlib.use("Agg")                                   # no display on the cluster
print(f"stage={STAGE} | team={TEAM} | host={os.uname().nodename} | slurm job={os.environ.get('SLURM_JOB_ID', '-')}", flush=True)


# ====================================================================================================
# Imports (notebook cell 3)
# ====================================================================================================
import os
import re
import glob
import random
import numpy as np
import nibabel as nib
import SimpleITK as sitk
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from random import uniform


# ====================================================================================================
# LiTS file lists (notebook cell 10; the data is unzipped by unzip.sh, no Drive / no unzip here)
# ====================================================================================================
DATA_ROOT = f"{TEAM}/raw/lits"
def _num(f):
    return int(re.findall(r'-(\d+)\.nii', f)[0])

vols = sorted(glob.glob(f"{DATA_ROOT}/**/volume-*.nii*", recursive=True), key=_num)
segs = sorted(glob.glob(f"{DATA_ROOT}/**/segmentation-*.nii*", recursive=True), key=_num)

print("volumes:", len(vols), "| segmentations:", len(segs))
print(vols[:2])
print(segs[:2])

assert len(vols) == len(segs) == 131, "Expected 131 volumes and 131 segmentations!"
assert all(_num(v) == _num(s) for v, s in zip(vols, segs)), "Volume/segmentation ids do not match!"


# ====================================================================================================
# Part 1: imports, tumor base window, Pipeline (notebook cells 12, 13, 14)
# ====================================================================================================
import SimpleITK as sitk
from scipy import ndimage as ndi
import os
import glob
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from random import uniform
import pandas as pd
import json as js

# Tumor base (based on the paper)
L_min = 12
L_max = 130
W_min = 129
W_max = 298
W_base = 169
L_base = 65
pl = 0.163
pw = 0.163

class Pipeline:

  def __init__(self , is_training , L_min = L_min , L_max = L_max   , W_min = W_min  , W_max = W_max , W_base = W_base , L_base = L_base , pl = pl  , pw = pw):
      self.is_training = is_training
      self.L_min = L_min
      self.L_max = L_max
      self.W_min = W_min
      self.W_max = W_max
      self.W_base = W_base
      self.L_base = L_base
      self.pl = pl
      self.pw = pw
      self.new_spacing = (1.5, 1.5, 1.5)


  def _resampling(self , volume_path , mask_path):

    image = sitk.ReadImage(volume_path)
    mask = sitk.ReadImage(mask_path)
    image_original_size = image.GetSize()
    image_original_spacing = image.GetSpacing()

    mask_original_size = mask.GetSize()
    mask_original_spacing = mask.GetSpacing()

    image_new_size = [
    round(image_original_size[i] * image_original_spacing[i] / self.new_spacing[i])
    for i in range(3)]

    mask_new_size = [
        round(mask_original_size[i] * mask_original_spacing[i] / self.new_spacing[i])
        for i in range(3)
    ]

    resampler_image = sitk.ResampleImageFilter()
    resampler_image.SetOutputSpacing(self.new_spacing)
    resampler_image.SetSize(image_new_size)
    resampler_image.SetOutputOrigin(image.GetOrigin())
    resampler_image.SetOutputDirection(image.GetDirection())
    resampler_image.SetInterpolator(sitk.sitkLinear)


    resampler_mask = sitk.ResampleImageFilter()
    resampler_mask.SetOutputSpacing(self.new_spacing)
    resampler_mask.SetSize(mask_new_size)
    resampler_mask.SetOutputOrigin(mask.GetOrigin())
    resampler_mask.SetOutputDirection(mask.GetDirection())
    resampler_mask.SetInterpolator(sitk.sitkNearestNeighbor)

    resampled_image = resampler_image.Execute(image)
    resampled_mask = resampler_mask.Execute(mask)

    return sitk.GetArrayFromImage(resampled_image) , sitk.GetArrayFromImage(resampled_mask)


  def _windowing(self , matrix , lower , upper , to_grayscale = True):
    result = (np.clip(matrix , lower , upper) - lower) / (upper - lower)
    if to_grayscale:
      return 255 * result

    return result


  def _random_windowing(self , matrix, to_grayscale = True):
    L = self.L_base
    W = self.W_base

    if self.is_training:
      if np.random.uniform() < self.pl:
        L = uniform(self.L_min , self.L_max)

      if np.random.uniform() < self.pw:
        W = uniform(self.W_min , self.W_max)

    lower = L - W / 2
    upper = L + W / 2

    return self._windowing(matrix  , lower , upper , to_grayscale)


  def _create_foreground_mask(self, image):
      # Threshold: exclude most surrounding air
      foreground = image > -500

      # Connect small gaps in the body region
      structure = np.ones((3, 3, 3))
      foreground = ndi.binary_closing(
          foreground,
          structure=structure
      )

      # Keep the largest connected component
      labels, num_labels = ndi.label(foreground)

      if num_labels > 0:
          sizes = np.bincount(labels.ravel())
          sizes[0] = 0

          largest_component = np.argmax(sizes)
          foreground = labels == largest_component

      return foreground.astype(np.uint8)

  def _random_foreground_crop(self, image, mask, foreground, crop_size=(96, 96, 96)):
        D, H, W = image.shape
        cd, ch, cw = crop_size

        # Find foreground voxel coordinates
        coords = np.argwhere(foreground > 0)

        # Select a random foreground voxel
        random_idx = np.random.randint(len(coords))
        center_d, center_h, center_w = coords[random_idx]

        # Calculate crop boundaries
        d_start = center_d - cd // 2
        h_start = center_h - ch // 2
        w_start = center_w - cw // 2

        # Keep crop inside image boundaries
        d_start = np.clip(d_start, 0, D - cd)
        h_start = np.clip(h_start, 0, H - ch)
        w_start = np.clip(w_start, 0, W - cw)

        # Crop image and mask using identical coordinates
        image_crop = image[
            d_start:d_start+cd,
            h_start:h_start+ch,
            w_start:w_start+cw
        ]

        mask_crop = mask[
            d_start:d_start+cd,
            h_start:h_start+ch,
            w_start:w_start+cw
        ]

        return image_crop, mask_crop

  def _random_flip(self , image, mask, p=0.5):

      for axis in range(3):

          if np.random.random() < p:

              image = np.flip(image, axis=axis)
              mask = np.flip(mask, axis=axis)

      return np.ascontiguousarray(image), np.ascontiguousarray(mask)

  def execute(self, volume_path, mask_path):

      # 1. Resampling
      Final_image, Final_mask = self._resampling(
          volume_path,
          mask_path
      )


      # 2. Create foreground mask from original HU values
      foreground = self._create_foreground_mask(Final_image)

      # 3. Random windowing
      Final_image = self._random_windowing(Final_image , to_grayscale = False)


      # 4. Random foreground crop
      Final_image, Final_mask = self._random_foreground_crop(
          Final_image,
          Final_mask,
          foreground
      )

      # 5. Random flipping
      Final_image, Final_mask = self._random_flip(
          Final_image,
          Final_mask
      )

      Final_image , Final_mask = np.moveaxis(Final_image, 0, -1) , np.moveaxis(Final_mask, 0, -1)

      return Final_image, Final_mask


# ====================================================================================================
# HepaticVessel metadata for the external test (notebook cell 18)
# ====================================================================================================
HV_DIR = f"{TEAM}/raw/Task08_HepaticVessel"   # folder that contains dataset.json, imagesTr/, labelsTr/ (optional: without it the external test is skipped)
test_data = HV_DIR
if os.path.exists(os.path.join(test_data, "dataset.json")):
    with open(os.path.join(test_data , "dataset.json")) as f:
        test_metadata  = js.load(f)["training"]

    total_samples = len(test_metadata)
    test_sample_index = 0
    test_data_path = os.path.join( test_data , test_metadata[test_sample_index]["image"][2:])
    test_mask_path = os.path.join( test_data , test_metadata[test_sample_index]["label"][2:])
    print("HepaticVessel:", total_samples, "cases")
else:
    print("HepaticVessel not found at", test_data, "-> external test skipped (set HV_DIR to the Task08_HepaticVessel folder to enable it)")


# ====================================================================================================
# Experimental configuration (notebook cell 22)
# ====================================================================================================
# ============================================================
# EXPERIMENTAL CONFIGURATION - five decisions fixed by the project (Part 1 is untouched). Run this cell FIRST.
# ============================================================
import os, random
import numpy as np
import torch

# --- Decision 1: multi-class segmentation, original labels unchanged ---------------------------------------------------
LABELS = {0: "background", 1: "liver", 2: "tumor"}
N_CLASSES = len(LABELS)          # 3 output channels
TUMOR_LABEL = 2                  # the only class that is scored (the paper reports tumor DSC)

# --- Decision 2: random-windowing probability ---------------------------------------------------------------------------
P_TOTAL = 0.3                                # probability that at least one of the two augmentations is applied
P_L = P_W = 1 - np.sqrt(1 - P_TOTAL)         # 1 - sqrt(0.7) = 0.16334 ; independent window-level / window-width draws
assert abs(1 - (1 - P_L) * (1 - P_W) - P_TOTAL) < 1e-12

# --- Decision 3: reproducibility ----------------------------------------------------------------------------------------
SEED = 42
CUDNN_DETERMINISTIC = True       # slower convolutions, repeatable results (see the limits in the markdown above)


def seed_all(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    if CUDNN_DETERMINISTIC:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    # a DataLoader worker starts with seed = base_seed + worker_id (base_seed comes from the seeded generator below);
    # PyTorch seeds `random` and `torch` itself, NumPy is seeded here so the Dataset's np.random calls are reproducible too
    s = torch.initial_seed() % 2 ** 32
    random.seed(s); np.random.seed(s)


def make_generator(seed=SEED):
    g = torch.Generator(); g.manual_seed(seed); return g


# --- Decision 4: forced-foreground patch sampling -------------------------------------------------------------------------
FG_LABELS = (1, 2)               # "foreground" = liver (1) or tumor (2) voxels; background (0) is not foreground
FG_FRAC = 1 / 3                  # at least this share of the patches of EVERY batch is centred on a FG_LABELS voxel
assert set(FG_LABELS) <= set(LABELS) - {0}
# --- Decision 5: the full training configuration is CFG in the config cell (batch 8, 96^3, 500 x 50, AdamW 1e-3, wd 0.01, base 32)

seed_all(SEED)
print(f"N_CLASSES = {N_CLASSES} {LABELS} | P_L = P_W = {P_L:.5f} (P(at least one) = {1 - (1 - P_L) * (1 - P_W):.4f}) | SEED = {SEED} | FG_LABELS = {FG_LABELS}, FG_FRAC = {FG_FRAC:.4f}")


# ====================================================================================================
# Part 2 setup (notebook cell 24)
# ====================================================================================================
# Part 2 uses the file lists built by the Colab setup section (vols / segs, sorted by case id; the files are on the local disk /content/lits).
# The cache files are named by list position i, so position i MUST be case id i (volume-i / segmentation-i, i = 0..130).
assert len(vols) == len(segs) == 131, f"expected 131 volumes / segmentations, found {len(vols)} / {len(segs)}"
assert all(_num(v) == _num(s) == i for i, (v, s) in enumerate(zip(vols, segs))), "position in vols / segs is not the case id"
print(len(vols), "volumes found, position i = case id i")


# ====================================================================================================
# Cache definitions (notebook cell 30, the build call itself is in --stage prep)
# ====================================================================================================
LOCAL_CACHE = None
# ============================================================
# CELL A  -  Build the cache (run ONCE, resumable)
# Uses the existing Pipeline methods as-is. Nothing in Pipeline changes.
# Saves per case:  *_img.npy (int16 raw HU @1.5mm), *_msk.npy (uint8, labels 0/1/2),
#                  *_fg.npy  (200k random body-foreground voxel coords = crop centres)
#                  *_lbl.npy (<=200k random LABELLED voxel coords, label in FG_LABELS = liver/tumor = forced-foreground crop centres) [Decision 4]
# An existing cache (img/msk/fg only) is topped up with *_lbl.npy from the cached masks (no resampling, no re-reading of the .nii files).
# ============================================================
import os
import numpy as np
from tqdm import tqdm

DRIVE_CACHE = args.cache_dir or f"{TEAM}/cache"   # persistent (team folder): cache + results live here
CACHE_DIR = DRIVE_CACHE
N_FG_COORDS = 200_000
os.makedirs(CACHE_DIR, exist_ok=True)

prep = Pipeline(True)                            # Part 1 class, unchanged (only its resampling / foreground / windowing methods are used here)


def build_cache(vols, segs, seed=SEED):          # [Decision 3] seed 42 (a cache built earlier with seed 0 only differs in WHICH 200k centre voxels were kept)
    rng = np.random.default_rng(seed)
    for i, (v, s) in enumerate(tqdm(list(zip(vols, segs)))):
        stem = f"{CACHE_DIR}/{i:03d}"
        if not os.path.exists(f"{stem}_fg.npy"):  # _fg is saved last of the three = "done" marker of the base cache
            img, msk = prep._resampling(v, s)
            fg = prep._create_foreground_mask(img)    # computed on raw HU, before windowing
            coords = np.argwhere(fg > 0)
            keep = rng.choice(len(coords), min(N_FG_COORDS, len(coords)), replace=False)
            np.save(f"{stem}_img.npy", img.astype(np.int16))
            np.save(f"{stem}_msk.npy", msk.astype(np.uint8))
            np.save(f"{stem}_fg.npy", coords[keep].astype(np.int16))
        if not os.path.exists(f"{stem}_lbl.npy"):  # [Decision 4] labelled-foreground centres, built from the cached mask
            m = np.load(f"{stem}_msk.npy")
            assert set(np.unique(m).tolist()) <= set(LABELS), f"case {i}: labels outside {sorted(LABELS)}: {np.unique(m)}"   # label mapping check
            lc = np.argwhere(np.isin(m, FG_LABELS))
            lrng = np.random.default_rng([seed, 1, i])          # separate stream per case: independent of what was already cached
            lkeep = lrng.choice(len(lc), min(N_FG_COORDS, len(lc)), replace=False) if len(lc) else np.zeros(0, int)
            np.save(f"{stem}_lbl.npy", lc[lkeep].astype(np.int16).reshape(-1, 3))


# ====================================================================================================
# Patch dataset (notebook cell 36)
# ====================================================================================================
# ============================================================
# CELL B  -  Patch Dataset (random window on RAW HU, per the paper) with FORCED-FOREGROUND sampling [Decision 4]
# Order: crop (centre rule below) -> random windowing -> flip -> mask.
# Cases: drawn uniformly at random for every patch.
# Crop centre:
#   * FORCED patches: uniformly random voxel with label in FG_LABELS (liver or tumor) of the drawn case (cache *_lbl.npy).
#     Which patches are forced is POSITION based: sample idx is forced iff  idx % batch >= batch - n_forced,
#     n_forced = ceil(batch * FG_FRAC)  (batch 8 -> 3 patches = 37.5 %).  So EVERY batch has >= 1/3 forced patches
#     (needs a sequential sampler: DataLoader shuffle=False, as in fit()).
#   * the other patches: uniformly random voxel of the body-foreground mask (HU > -500, largest component) = Part 1 rule (cache *_fg.npy)
#   [Paper] "random foreground crop", patch 96^3 - the paper does NOT give a centre rule or over-sampling: forced foreground is a PROJECT DECISION (Decision 4), not a paper fact.
# The centre voxel always lies inside the crop (also after clipping the crop to the volume and for padded small volumes),
# so a forced patch always contains a liver/tumor voxel; a runtime guard enforces it.
# Windowing is pointwise, so windowing the crop == windowing the whole volume.
# Padding: raw HU -> PAD_HU (air), mask -> 0, before windowing (see policy below).
# Output layout: (1, D, H, W). Mask: ORIGINAL labels kept (0 background / 1 liver / 2 tumor) [Decision 1], stored as float32 so that
# F.interpolate(mode='nearest') can build the deep-supervision targets; the loss casts them back to long.
# ============================================================
import math
import torch
from torch.utils.data import Dataset, DataLoader

# --- Padding policy [Assumption; the paper is silent] ------------------------------------------
# A volume with a side < 96 voxels is padded at the END of that axis: raw HU with PAD_HU (air), mask with 0,
# and only THEN windowed. Every window floor (min over L - W/2) is far above -1024, so padded voxels are 0.0 after windowing.
PAD_HU = -1024
assert PAD_HU < min(L_min - W_max / 2, L_base - W_base / 2), "PAD_HU must be below every window floor"


def pad_to_min(x, size, value):
    pad = [(0, max(0, size - n)) for n in x.shape]
    return np.pad(x, pad, constant_values=value) if any(b for _, b in pad) else x


class LiTSPatchDataset(Dataset):
    def __init__(self, case_ids, pipeline, steps=4000, patch=96, batch=8, fg_frac=None):
        self.ids, self.pipe = list(case_ids), pipeline
        self.steps, self.p, self.batch = steps, patch, batch      # [Paper] 500 steps x batch 8 per epoch
        fg_frac = FG_FRAC if fg_frac is None else fg_frac
        self.n_forced = min(batch, math.ceil(batch * fg_frac - 1e-9))   # batch 8, 1/3 -> 3 ; batch 2 -> 1 ; fg_frac 0 -> 0

    def __len__(self):
        return self.steps

    def is_forced(self, idx):
        return (idx % self.batch) >= self.batch - self.n_forced

    def _draw_centre(self, forced):
        for _ in range(1000):
            i = self.ids[np.random.randint(len(self.ids))]            # random case
            stem = f"{CACHE_DIR}/{i:03d}"
            pts = np.load(f"{stem}_{'lbl' if forced else 'fg'}.npy")
            if len(pts):                                              # a case without any labelled voxel cannot give a forced patch -> draw another case
                return stem, pts[np.random.randint(len(pts))]
        raise RuntimeError("no case with labelled foreground voxels among the training ids")

    def sample(self, idx):
        forced = self.is_forced(idx)
        stem, c = self._draw_centre(forced)
        img = np.load(f"{stem}_img.npy", mmap_mode="r")   # reads only the crop from disk
        msk = np.load(f"{stem}_msk.npy", mmap_mode="r")
        sl = tuple(
            slice(s, s + self.p)
            for s in (int(np.clip(c[a] - self.p // 2, 0, max(img.shape[a] - self.p, 0)))
                      for a in range(3))
        )
        x, y = np.array(img[sl]), np.array(msk[sl])

        x, y = pad_to_min(x, self.p, PAD_HU), pad_to_min(y, self.p, 0)   # only if a volume is < patch (policy above)
        if forced and not np.isin(y, FG_LABELS).any():
            raise RuntimeError(f"forced-foreground patch without liver/tumor voxel (case {stem}, centre {c.tolist()})")

        x = self.pipe._random_windowing(x.astype(np.float32), to_grayscale=False)   # Part 1 default is 0-255 -> always pass False ([0,1], Algorithm 1)
        x, y = self.pipe._random_flip(x, y)
        y = y.astype(np.float32)                          # [Decision 1] labels 0/1/2 unchanged (no binarisation)
        return torch.from_numpy(x[None].astype(np.float32)), torch.from_numpy(y[None]), forced

    def __getitem__(self, idx):
        x, y, _ = self.sample(idx)
        return x, y


def patch_stats(ds, n_batches=100):
    """Statistics over n_batches consecutive batches (index order = the order a sequential DataLoader uses)."""
    B = ds.batch; n = n_batches * B
    fg = np.zeros(n, bool); tum = np.zeros(n, bool); forced = np.zeros(n, bool); vox = np.zeros(N_CLASSES); vals = set()
    for k in range(n):
        _, y, f = ds.sample(k)
        u, cnt = torch.unique(y, return_counts=True)
        vals |= set(u.tolist()); vox[[int(v) for v in u]] += cnt.numpy()
        forced[k] = f; fg[k] = bool(np.isin(y.numpy(), FG_LABELS).any()); tum[k] = bool((y == TUMOR_LABEL).any())
    per_batch_fg = fg.reshape(n_batches, B).mean(1)
    return dict(n=n, forced=forced.mean(), fg=fg.mean(), tumor=tum.mean(), min_batch_fg=per_batch_fg.min(),
                forced_all_fg=bool(fg[forced].all()) if forced.any() else None, fg_nonforced=float(fg[~forced].mean()) if (~forced).any() else float("nan"),
                class_vox=vox / vox.sum(), label_values=sorted(vals))


def tumor_fraction(ds, n=200):                            # share of patches containing >= 1 TUMOR voxel (label 2); uses consecutive indices (position-based forcing)
    return sum((ds[k][1] == TUMOR_LABEL).any().item() for k in range(n)) / n


# Usage:
#   proposed = Pipeline(True, pl=float(P_L), pw=float(P_W))    # random window, P_L = P_W = 1 - sqrt(0.7) [Decision 2]
#   control  = Pipeline(False)   # base window L=65, W=169 only
#   ds = LiTSPatchDataset(train_ids, proposed, steps=..., patch=96, batch=8)
#   print(patch_stats(ds))


# ====================================================================================================
# Config (notebook cell 40; REPS_TO_RUN / NUM_WORKERS come from the command line)
# ====================================================================================================
import os, json, time, random
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader

device = "cuda" if torch.cuda.is_available() else "cpu"

# [Paper] Appendix A: batch size 8, 500 steps x 50 epochs, patch 96^3, AdamW lr 1e-3, constant (no schedule stated).  [Decision 5]
# [Assumption] BASE=32 = width of the original Cicek 3D U-Net (the paper gives no widths); weight decay 0.01 (not stated in the paper).
PAPER = dict(EPOCHS=50, STEPS=500, BATCH=8, ACCUM=1, BASE=32, PATCH=96)    # full training configuration (APPROVED)
SMOKE = dict(PAPER, EPOCHS=3, STEPS=50)                                     # smoke test ONLY: identical to PAPER (batch 8, 96^3, base 32) but 3 epochs x 50 steps
CFG = PAPER            # same for both arms. No fallback config is defined: if batch 8 does not fit, the smoke test reports it and stops (needs approval for any change).
# --- inference [Assumption: the paper only says "base window at inference"] -------------------------------------------
GAUSSIAN_BLEND = True  # nnU-Net default: Gaussian importance weights (sigma = 1/8 of the patch); False = plain average (v5)
PROB_RESAMPLE = True   # resample the 3 class-PROBABILITY maps (linear) to the original grid, then argmax; False = argmax first, then nearest-neighbour on the labels
# --- loss [Paper: CE + Dice, no class reweighing; the rest = nnU-Net conventions] ------------------------------------
BATCH_DICE = True      # Dice over the whole batch (nnU-Net rule for patches that do not cover the whole patient); False = per sample
DICE_SMOOTH = 1e-5
DS_WEIGHTS = (1.0, 0.5, 0.25)   # deep supervision, full / 1/2 / 1/4 resolution (normalised in ds_loss)

LR = 1e-3              # [Paper] AdamW lr 0.001, constant (no scheduler anywhere in this notebook)
WEIGHT_DECAY = 0.01    # [Assumption / Decision 5] AdamW weight decay 0.01 (explicit; equals the PyTorch default)
LR_SCHEDULE = "constant"
L_BASE, W_BASE = L_base, W_base   # [Paper] tumor base window (Table III), taken from Part 1
# SEED, N_CLASSES, TUMOR_LABEL, P_L, P_W, seed_all, seed_worker: see the 'Experimental configuration' cell (run before the cache)
REPEATS = 3            # [Paper] Tab. III / Sec. V-F: "3 x repeated 4-fold CV". Repetition r uses fold seed SEED + r
REPS_TO_RUN = list(args.reps)  # [0] = 4-fold once (Sec. V-A wording, 4 models/arm) | [0, 1, 2] = 3 x 4-fold (12 models/arm, 24 trainings in total)
NUM_WORKERS = args.num_workers
RESULTS_DIR = f"{DRIVE_CACHE}/results_3cls_full" # always on Drive (persistent), even if CACHE_DIR is the local copy. NEW folder: results / checkpoints of the earlier 2-class and QUICK (base 16) runs are not compatible with this configuration
os.makedirs(RESULTS_DIR, exist_ok=True)
print(device, CFG)
print("optimizer: AdamW lr", LR, "(", LR_SCHEDULE, ") weight decay", WEIGHT_DECAY, "| loss: CE + soft Dice, DS weights", DS_WEIGHTS, "| classes:", N_CLASSES,
      "| forced foreground >=", f"{FG_FRAC:.3f}", "of every batch")
print("optimizer steps / epoch:", CFG["STEPS"], "| patches per epoch:", CFG["STEPS"] * CFG["BATCH"] * CFG["ACCUM"],
      "| total patches per run:", CFG["EPOCHS"] * CFG["STEPS"] * CFG["BATCH"] * CFG["ACCUM"])
assert CFG == PAPER, "CFG must be the approved PAPER configuration"

FOLDS_TO_RUN = list(args.folds)


# ====================================================================================================
# Cross-validation folds (notebook cell 42)
# ====================================================================================================
def make_folds(n_cases, k=4, seed=SEED):
    perm = np.random.RandomState(seed).permutation(n_cases)
    return [sorted(int(i) for i in f) for f in np.array_split(perm, k)]


# one independent 4-fold split per repetition; repetition 0 (seed 42) is exactly the v5 split
FOLDS_BY_REP = {r: make_folds(len(vols), 4, seed=SEED + r) for r in range(REPEATS)}
FOLDS = FOLDS_BY_REP[0]
json.dump({str(r): f for r, f in FOLDS_BY_REP.items()}, open(f"{RESULTS_DIR}/folds_by_rep.json", "w"))
print({r: [len(f) for f in fl] for r, fl in FOLDS_BY_REP.items()})


# ====================================================================================================
# 3D U-Net (notebook cell 44)
# ====================================================================================================
def conv_block(i, mid, o):
    return nn.Sequential(
        nn.Conv3d(i, mid, 3, padding=1, bias=False), nn.BatchNorm3d(mid), nn.LeakyReLU(0.01, inplace=True),
        nn.Conv3d(mid, o, 3, padding=1, bias=False), nn.BatchNorm3d(o), nn.LeakyReLU(0.01, inplace=True))


class UNet3D(nn.Module):
    # Levels l = 0..3 (96 -> 48 -> 24 -> 12). Encoder level l: (in) -> base*2^l -> base*2^(l+1).
    # Decoder levels l = 2,1,0: up-conv (keeps channels) -> concat skip -> two convs -> base*2^(l+1).
    # Deep supervision: 1x1x1 heads after each decoder level (full, 1/2, 1/4 resolution); train mode returns all, eval returns full-res only.
    def __init__(self, in_ch=1, n_cls=None, base=32):
        super().__init__()
        n_cls = N_CLASSES if n_cls is None else n_cls          # [Decision 1] 3 classes
        c = lambda l: base * 2 ** l
        self.enc = nn.ModuleList([conv_block(in_ch if l == 0 else c(l), c(l), c(l + 1)) for l in range(4)])
        self.pool = nn.MaxPool3d(2)
        self.up = nn.ModuleList([nn.ConvTranspose3d(c(l + 2), c(l + 2), 2, stride=2) for l in (2, 1, 0)])
        self.dec = nn.ModuleList([conv_block(c(l + 2) + c(l + 1), c(l + 1), c(l + 1)) for l in (2, 1, 0)])
        self.heads = nn.ModuleList([nn.Conv3d(c(l + 1), n_cls, 1) for l in (2, 1, 0)])

    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else self.pool(x))
            skips.append(x)
        outs = []
        for up, dec, head, skip in zip(self.up, self.dec, self.heads, skips[-2::-1]):
            x = dec(torch.cat([up(x), skip], 1))
            outs.append(head(x))
        outs = outs[::-1]                      # [full-res, 1/2, 1/4]
        return outs if self.training else outs[0]


# sanity check: parameter count (expect ~19 M for base=32) and output shapes
_m = UNet3D(base=32)
print("params (M):", round(sum(p.numel() for p in _m.parameters()) / 1e6, 2))
del _m

# output shape check (eval mode, tiny input): expect (1, 3, 32, 32, 32)
_m = UNet3D(base=8).eval()
with torch.no_grad():
    print("output shape:", tuple(_m(torch.zeros(1, 1, 32, 32, 32)).shape))
del _m


# ====================================================================================================
# Loss (notebook cell 46)
# ====================================================================================================
# [Paper] combined Cross-entropy + Dice loss (as in nnU-Net), no class re-weighting.
# [Decision 1] 3 classes, labels 0 / 1 / 2 (background / liver / tumor).
# [Assumption] (nnU-Net conventions, switches in the config cell):
#   * CE and Dice summed with equal weights (1 : 1); CE = mean over all voxels (softmax over the 3 classes)
#   * Dice = soft Dice of the 2 FOREGROUND classes (liver, tumor), background not part of the Dice (nnU-Net do_bg=False), smooth 1e-5:
#         per class  (2*sum(p*t) + s) / (sum(p) + sum(t) + s);   loss = 1 - mean over the foreground classes
#   * BATCH_DICE=True : sums over the whole batch (one pseudo-volume); False : Dice per sample, then mean over the batch
#     (nnU-Net uses per-sample Dice only if the patch covers almost the whole patient; a 96^3 @ 1.5 mm patch does not)
#   * deep supervision: DS_WEIGHTS = 1, 1/2, 1/4 (normalised); targets for the lower-resolution heads by nearest-neighbour
def dice_ce(logits, y, batch_dice=None, smooth=None):
    batch_dice = BATCH_DICE if batch_dice is None else batch_dice
    smooth = DICE_SMOOTH if smooth is None else smooth
    logits = logits.float()                                    # losses in fp32 even under autocast
    yl = y[:, 0].long()                                        # (B,D,H,W) labels 0/1/2
    ce = F.cross_entropy(logits, yl)
    p = torch.softmax(logits, 1)[:, 1:]                        # foreground-class probabilities (B,2,D,H,W): liver, tumor
    t = (yl.unsqueeze(1) == torch.arange(1, N_CLASSES, device=yl.device).view(1, -1, 1, 1, 1)).float()   # one-hot of the same classes
    dims = (0, 2, 3, 4) if batch_dice else (2, 3, 4)
    dice = (2 * (p * t).sum(dims) + smooth) / (p.sum(dims) + t.sum(dims) + smooth)   # (2,) with batch Dice, (B,2) per sample
    return ce + (1 - dice.mean())


def ds_loss(outs, y):
    w = DS_WEIGHTS[:len(outs)]
    tot = 0.0
    for o, wi in zip(outs, w):
        yi = y if o.shape[2:] == y.shape[2:] else F.interpolate(y, size=o.shape[2:], mode="nearest")
        tot = tot + wi * dice_ce(o, yi)
    return tot / sum(w)


# ====================================================================================================
# Validation / inference (notebook cell 48)
# ====================================================================================================
import SimpleITK as sitk


def _starts(n, win, stride):
    s = list(range(0, max(n - win, 0) + 1, stride))
    if s[-1] != max(n - win, 0):
        s.append(max(n - win, 0))
    return s


def _gaussian_weight(win, sigma_scale=1 / 8):
    ax = np.arange(win) - (win - 1) / 2
    g = np.exp(-(ax ** 2) / (2 * (win * sigma_scale) ** 2))
    w = g[:, None, None] * g[None, :, None] * g[None, None, :]
    return np.maximum(w / w.max(), 1e-8).astype(np.float32)


def sliding_window(x, infer, win=96, overlap=0.5, bs=4):
    # x: (D,H,W) float array in [0,1], every side >= win; infer(batch (B,1,win,win,win) np) -> class probabilities (B,C,win,win,win) np
    # returns (C,D,H,W)
    assert min(x.shape) >= win, "pad the raw-HU volume with pad_to_min(..., PAD_HU) BEFORE windowing (see predict_prob)"
    stride = max(1, int(win * (1 - overlap)))
    g = _gaussian_weight(win) if GAUSSIAN_BLEND else np.ones((win, win, win), np.float32)
    acc = None; cnt = np.zeros(x.shape, np.float32)
    Dp, Hp, Wp = x.shape
    coords = [(d, h, w) for d in _starts(Dp, win, stride) for h in _starts(Hp, win, stride) for w in _starts(Wp, win, stride)]
    for b in range(0, len(coords), bs):
        cb = coords[b:b + bs]
        batch = np.stack([x[d:d + win, h:h + win, w:w + win] for d, h, w in cb])[:, None]
        for p, (d, h, w) in zip(infer(batch), cb):
            if acc is None:
                acc = np.zeros((p.shape[0],) + x.shape, np.float32)
            acc[:, d:d + win, h:h + win, w:w + win] += p * g
            cnt[d:d + win, h:h + win, w:w + win] += g
    return acc / cnt


@torch.no_grad()
def predict_prob(model, vol_hu, win=96, overlap=0.5, bs=4):
    # vol_hu: raw HU (D,H,W) already resampled to 1.5 mm. Returns the class-PROBABILITY maps (C=3, D, H, W), float32, same grid.
    model.eval()
    D, H, W = vol_hu.shape
    vol = pad_to_min(vol_hu.astype(np.float32), win, PAD_HU)                 # padding policy: raw HU -> air, THEN window
    x = prep._windowing(vol, L_BASE - W_BASE / 2, L_BASE + W_BASE / 2, to_grayscale=False)   # base window (no random window)

    def infer(batch):
        t = torch.from_numpy(batch).to(device)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
            out = model(t)
        return torch.softmax(out.float(), 1).cpu().numpy()                   # (B,3,win,win,win)

    return sliding_window(x, infer, win, overlap, bs)[:, :D, :H, :W]


def predict_volume(model, vol_hu, win=96, overlap=0.5, bs=4):
    return predict_prob(model, vol_hu, win, overlap, bs).argmax(0) == TUMOR_LABEL   # boolean tumor mask on the 1.5 mm grid (convenience)


def _resample_to_ref(arr, ref_img, interpolator):
    p = sitk.GetImageFromArray(arr)
    p.SetSpacing(prep.new_spacing); p.SetOrigin(ref_img.GetOrigin()); p.SetDirection(ref_img.GetDirection())
    rs = sitk.ResampleImageFilter()
    rs.SetReferenceImage(ref_img); rs.SetDefaultPixelValue(0); rs.SetInterpolator(interpolator)
    return sitk.GetArrayFromImage(rs.Execute(p))


def to_original_grid(prob, ref_img, linear=None):
    # prob: (C,D,H,W) class probabilities on the 1.5 mm grid built by Pipeline._resampling (same origin / direction as the original scan)
    # -> boolean TUMOR mask (argmax == TUMOR_LABEL) on the ORIGINAL scan grid.
    #   linear=True : resample every probability map (linear), then argmax          (nnU-Net style, default)
    #   linear=False: argmax on the 1.5 mm grid, then nearest-neighbour on the labels
    linear = PROB_RESAMPLE if linear is None else linear
    if not linear:
        lab = prob.argmax(0).astype(np.uint8)
        return _resample_to_ref(lab, ref_img, sitk.sitkNearestNeighbor) == TUMOR_LABEL
    best = idx = None                                                        # running argmax: never holds all C maps at once
    for c in range(prob.shape[0]):
        o = _resample_to_ref(np.ascontiguousarray(prob[c], dtype=np.float32), ref_img, sitk.sitkLinear)
        if best is None:
            best, idx = o, np.zeros(o.shape, np.uint8)
        else:
            m = o > best
            best = np.where(m, o, best); idx[m] = c
    return idx == TUMOR_LABEL


def dice_score(pred, gt):
    den = pred.sum() + gt.sum()
    return float(2 * (pred & gt).sum() / den) if den > 0 else float("nan")


def evaluate(model, case_ids):
    # TUMOR DSC per case on the ORIGINAL mask; cases with no tumor in the ground truth are skipped (Dice undefined)
    res = {}
    for i in case_ids:
        gt_img = sitk.ReadImage(segs[i])
        gt = sitk.GetArrayFromImage(gt_img) == TUMOR_LABEL
        if gt.sum() == 0:
            continue
        prob = predict_prob(model, np.load(f"{CACHE_DIR}/{i:03d}_img.npy"))
        res[int(i)] = dice_score(to_original_grid(prob, gt_img), gt)
    return res


# ====================================================================================================
# Train one fold for one arm, with resume (notebook cell 50; + loss curve saved as *.losses.json)
# ====================================================================================================
def make_pipeline(arm):
    if arm == "proposed":
        return Pipeline(True, pl=float(P_L), pw=float(P_W))   # Part 1 class: random windowing, P_L = P_W = 1 - sqrt(0.7) [Decision 2]
    if arm == "control":
        return Pipeline(False)       # Part 1: is_training=False -> base window only (no random windowing)
    raise ValueError(arm)


def run_key(arm, rep, fold):  return f"{arm}_r{rep}_f{fold}"
def ckpt_path(arm, rep, fold): return f"{RESULTS_DIR}/{arm}_r{rep}_f{fold}.pt"


def load_model(arm, rep, fold):
    m = UNet3D(base=CFG["BASE"]).to(device)                 # BASE must equal the width used for training
    m.load_state_dict(torch.load(ckpt_path(arm, rep, fold), map_location=device))
    return m.eval()


def fit(train_ids, arm, cfg, tag="", resume_path=None):
    """Train one model with `cfg`. Returns (model, list of mean epoch losses). Used by train_fold (full run) and the smoke test."""
    seed_all(SEED)                                           # [Decision 3] seed 42 for EVERY run (both arms, all folds / repetitions): Python, NumPy, PyTorch, CUDA
                                                             # same init for both arms; data streams stay seeded, but the proposed arm draws extra random numbers
                                                             # (Part 1 uses the global NumPy RNG for the window decision), so crops / flips diverge after the first patch
    accum = cfg["ACCUM"]
    ds = LiTSPatchDataset(train_ids, make_pipeline(arm), steps=cfg["STEPS"] * cfg["BATCH"] * accum, patch=cfg["PATCH"], batch=cfg["BATCH"])   # forced foreground [Decision 4]
    ck = None                                                # RESUME (Colab can disconnect during a multi-hour run): state saved after every epoch
    if resume_path and os.path.exists(resume_path):
        ck = torch.load(resume_path, map_location=device)
        if not (ck.get("arm") == arm and ck.get("cfg") == cfg and ck.get("ids") == list(train_ids)):
            print(f"[{tag or arm}] resume file belongs to another run -> ignored, training from scratch"); ck = None
    start_ep = ck["epoch"] if ck else 0                      # fresh run: start_ep = 0 -> identical to the version without resume
    dl = DataLoader(ds, batch_size=cfg["BATCH"], shuffle=False, num_workers=NUM_WORKERS, worker_init_fn=seed_worker, generator=make_generator(SEED + start_ep),
                    persistent_workers=NUM_WORKERS > 0, pin_memory=(device == "cuda"))     # shuffle=False is REQUIRED: forcing is position based (idx % BATCH)
    model = UNet3D(base=cfg["BASE"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)   # constant LR, weight decay 0.01 (explicit)
    scaler = torch.amp.GradScaler(device, enabled=(device == "cuda"))
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    losses = []
    if ck:
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"]); losses = list(ck["losses"])
        print(f"[{tag or arm}] RESUMED after epoch {start_ep}/{cfg['EPOCHS']} (the patch stream restarts with seed SEED + {start_ep}; RNG state is not restored)")
        del ck
    for ep in range(start_ep, cfg["EPOCHS"]):
        model.train(); t0 = time.time(); run = 0.0
        opt.zero_grad(set_to_none=True)
        for it, (x, y) in enumerate(dl):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
                loss = ds_loss(model(x), y)
            scaler.scale(loss / accum).backward()
            run += loss.item()
            if (it + 1) % accum == 0:                         # one optimizer step = BATCH x ACCUM patches
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        losses.append(run / len(dl))
        mem = f"  peak GPU mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB" if device == "cuda" else ""
        print(f"[{tag or arm}] epoch {ep + 1}/{cfg['EPOCHS']}  loss {losses[-1]:.4f}  {time.time() - t0:.0f}s{mem}")
        if resume_path:
            tmp = resume_path + ".tmp"
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), epoch=ep + 1, losses=losses,
                            cfg=cfg, arm=arm, ids=list(train_ids)), tmp)
            os.replace(tmp, resume_path)                     # atomic: a disconnect during the save never leaves a broken file
    return model, losses


def train_fold(rep, fold, arm, cfg=None):
    cfg = cfg or CFG                                         # read CFG at call time, not at definition time
    folds = FOLDS_BY_REP[rep]
    train_ids = [i for f, ids in enumerate(folds) if f != fold for i in ids]
    resume = ckpt_path(arm, rep, fold) + ".resume"           # on Drive (RESULTS_DIR): survives a Colab disconnect
    model, losses = fit(train_ids, arm, cfg, tag=f"{arm} r{rep} f{fold}", resume_path=resume)
    torch.save(model.state_dict(), ckpt_path(arm, rep, fold))
    json.dump([float(l) for l in losses], open(ckpt_path(arm, rep, fold)[:-3] + ".losses.json", "w"))   # cluster version: loss curve (mean loss per epoch) kept next to the weights
    if os.path.exists(resume):
        os.remove(resume)                                    # final weights are saved; the resume file (model + optimizer) is not needed any more
    return evaluate(model, folds[fold])                      # model after the LAST epoch (no best-checkpoint picking)

if STAGE in ("smoke", "train", "external") and device != "cuda":
    sys.exit("this stage needs a GPU: submit it with #SBATCH --partition=cw --gres=gpu:1 (see smoke.sh / train.sh / external.sh)")


# ====================================================================================================
# STAGE prep (CPU)
# ====================================================================================================
if STAGE == "prep":
    os.system(f"df -h {TEAM} | tail -1")

    # ---- grid / orientation check (notebook cell 26)

    # ============================================================
    # CELL 0b - GRID / ORIENTATION CHECK (read-only: file headers only, nothing is changed or saved)
    # ============================================================
    import collections
    import numpy as np
    import SimpleITK as sitk


    def _hdr(path):
        r = sitk.ImageFileReader(); r.SetFileName(path); r.ReadImageInformation(); return r


    def _code(r):
        try:
            return sitk.DICOMOrientImageFilter_GetOrientationFromDirectionCosines(r.GetDirection())
        except Exception:
            return "n/a"


    def grid_check(name, vs, ss=None, tol=1e-3):
        codes, spac, mism = collections.Counter(), [], []
        for k, v in enumerate(vs):
            a = _hdr(v); codes[_code(a)] += 1; spac.append(a.GetSpacing())
            if ss is not None:
                b = _hdr(ss[k])
                same = (a.GetSize() == b.GetSize()
                        and max(abs(x - y) for x, y in zip(a.GetSpacing(), b.GetSpacing())) < tol
                        and max(abs(x - y) for x, y in zip(a.GetOrigin(), b.GetOrigin())) < tol
                        and max(abs(x - y) for x, y in zip(a.GetDirection(), b.GetDirection())) < tol)
                if not same:
                    mism.append(k)
        sp = np.array(spac)
        print(f"{name}: {len(vs)} cases | orientation codes {dict(codes)} | in-plane spacing {sp[:, :2].min():.2f}-{sp[:, :2].max():.2f} mm | slice spacing {sp[:, 2].min():.2f}-{sp[:, 2].max():.2f} mm")
        if ss is not None:
            print("    image and mask on the same grid:", "all cases" if not mism else f"MISMATCH in {len(mism)} case(s), e.g. {mism[:5]}")
        return codes, mism


    _c_lits, _m_lits = grid_check("LiTS", vols, segs)
    _c_ext, _m_ext = None, []
    if "test_metadata" in globals():       # Part 1 test cell loaded HepaticVessel
        _c_ext, _m_ext = grid_check("HepaticVessel",
                                    [os.path.join(test_data, m["image"][2:]) for m in test_metadata],
                                    [os.path.join(test_data, m["label"][2:]) for m in test_metadata])
    else:
        print("HepaticVessel not loaded (run Part 1's test cells first): external orientation not checked")

    _warn = (len(_c_lits) > 1 or bool(_m_lits) or (_c_ext is not None and (len(_c_ext) > 1 or set(_c_lits) != set(_c_ext) or bool(_m_ext))))
    print("\nWARNING: orientation / grid is NOT consistent -> decide on a reorientation (e.g. sitk.DICOMOrient to one code) before training and evaluation"
          if _warn else "\norientation codes and grids are consistent within and across the datasets -> OK")

    # ---- fix LiTS masks 48-52, rewrites those 5 mask files in raw/lits (notebook cell 28)

    # ============================================================
    # FIX: LiTS masks 48-52 have a default header (spacing 1,1,1 / origin -1,-1,1).
    # Copies the image header onto them, checks the alignment with HU statistics,
    # deletes the stale cache of these cases and rebuilds it. Safe to re-run.
    # ============================================================
    import os, glob
    import numpy as np
    import SimpleITK as sitk

    BAD_CASES = [48, 49, 50, 51, 52]


    def _same_grid(a, b, tol=1e-3):
        return (a.GetSize() == b.GetSize()
                and max(abs(x - y) for x, y in zip(a.GetSpacing(), b.GetSpacing())) < tol
                and max(abs(x - y) for x, y in zip(a.GetOrigin(), b.GetOrigin())) < tol
                and max(abs(x - y) for x, y in zip(a.GetDirection(), b.GetDirection())) < tol)


    fixed = []
    for i in BAD_CASES:
        img, msk = sitk.ReadImage(vols[i]), sitk.ReadImage(segs[i])
        if _same_grid(img, msk):
            print(f"case {i}: already fine")
            continue
        assert img.GetSize() == msk.GetSize(), f"case {i}: sizes differ -> needs resampling, not a header copy"

        ia = sitk.GetArrayFromImage(img).astype(np.float32)          # (z, y, x)
        ma = sitk.GetArrayFromImage(msk)
        assert (ma > 0).any(), f"case {i}: empty mask"

        # which array orientation of the mask lies on the liver? (misaligned masks cover mixed tissue/air -> large HU std)
        options = {"as-is": ma, "flip x": ma[:, :, ::-1], "flip y": ma[:, ::-1, :], "flip xy": ma[:, ::-1, ::-1]}
        stats = {}
        for name, m in options.items():
            v = ia[m > 0]
            stats[name] = (float(v.mean()), float(v.std()))
        best = min(stats, key=lambda k: stats[k][1])
        print(f"case {i}: " + " | ".join(f"{k}: mean {s[0]:.0f} std {s[1]:.0f}" for k, s in stats.items()) + f"  -> best: {best}")
        assert 20 < stats[best][0] < 160, f"case {i}: mean HU {stats[best][0]:.0f} under the mask is not liver-like, check by hand"

        new = sitk.GetImageFromArray(np.ascontiguousarray(options[best]).astype(ma.dtype))
        new.CopyInformation(img)                                      # spacing / origin / direction of the image
        sitk.WriteImage(new, segs[i])                                 # local copy on /content/lits, not on Drive
        fixed.append(i)

    # stale cache of the fixed cases (Drive cache and the optional local copy)
    dirs = [d for d in {globals().get("DRIVE_CACHE"), globals().get("LOCAL_CACHE")} if d]
    for i in fixed:
        for d in dirs:
            for f in glob.glob(f"{d}/{i:03d}_*"):
                os.remove(f)
    print("fixed cases:", fixed, "| cache cleared in:", dirs)

    if fixed and "build_cache" in globals():
        build_cache(vols, segs)                                       # rebuilds only the missing (fixed) cases
    if "grid_check" in globals():
        grid_check("LiTS", vols, segs)                                # MISMATCH line should be gone now

    # ---- build the cache (notebook cell 30, resumable)
    build_cache(vols, segs)

    # ---- check + repair the cache of cases 48-52 (notebook cell 34)

    # ============================================================
    # CHECK + REPAIR the cache of cases 48-52 (the Drive cache may have been built before the mask-header fix). Safe to re-run.
    # ============================================================
    import os, glob, shutil
    import numpy as np
    import SimpleITK as sitk

    BAD_CASES = [48, 49, 50, 51, 52]
    LOCAL = globals().get("LOCAL_CACHE")
    dirs = [d for d in (DRIVE_CACHE, LOCAL) if d]


    def _cache_state(d, i):
        ip, mp = f"{d}/{i:03d}_img.npy", f"{d}/{i:03d}_msk.npy"
        if not (os.path.exists(ip) and os.path.exists(mp)):
            return "missing"
        h = sitk.ReadImage(vols[i])
        exp = tuple(round(s * p / 1.5) for s, p in zip(h.GetSize(), h.GetSpacing()))[::-1]      # (z, y, x) at 1.5 mm
        img, msk = np.load(ip, mmap_mode="r"), np.load(mp, mmap_mode="r")
        if not (img.shape == msk.shape == exp):
            return f"STALE (img {img.shape}, msk {msk.shape}, expected {exp})"
        hu = float(np.asarray(img)[np.asarray(msk) > 0].mean())
        return "ok" if 20 < hu < 160 else f"STALE (mean HU under mask {hu:.0f})"


    stale = []
    for i in BAD_CASES:
        st = {d: _cache_state(d, i) for d in dirs}
        print(f"case {i}:", {os.path.basename(d): s for d, s in st.items()})
        if any(s.startswith("STALE") for s in st.values()):
            stale.append(i)

    if stale:
        print("rebuilding:", stale)
        for i in stale:
            for d in dirs:
                for f in glob.glob(f"{d}/{i:03d}_*"):
                    os.remove(f)
        CACHE_DIR = DRIVE_CACHE
        build_cache(vols, segs)                      # only the deleted cases are rebuilt

    if LOCAL:                                        # make sure the local copy has the repaired / missing files too
        for i in BAD_CASES:
            for f in glob.glob(f"{DRIVE_CACHE}/{i:03d}_*"):
                if not os.path.exists(f"{LOCAL}/{os.path.basename(f)}"):
                    shutil.copy(f, LOCAL)
    CACHE_DIR = LOCAL if LOCAL else DRIVE_CACHE

    print("\nafter repair:")
    for i in BAD_CASES:
        print(f"case {i}:", {os.path.basename(d): _cache_state(d, i) for d in dirs})

    # ---- dataset checks (notebook cell 38; the figure is saved as windowing_check.png in the cache folder)

    # ============================================================
    # CELL B2 - dataset preparation checks (run once after the cache exists; nothing here changes the pipeline)
    # (1) cache complete  (2) labels are 0/1/2 + class distribution  (3) forced-foreground sampling really selects liver/tumor
    # (4) padding of volumes < 96^3 (real cases + synthetic self-test)  (5) one random window per patch
    # ============================================================
    import tempfile, shutil
    import matplotlib.pyplot as plt
    from scipy import ndimage as ndi

    proposed = Pipeline(True, pl=float(P_L), pw=float(P_W))           # Part 1 class; random window with P_L = P_W = 1 - sqrt(0.7) [Decision 2]
    control  = Pipeline(False)                                        # Part 1: base window L=65, W=169
    CASES = range(len(vols))

    # (1) cache completeness -------------------------------------------------------------------------------------------------
    miss = [f"{i:03d}_{s}" for i in CASES for s in ("img", "msk", "fg", "lbl") if not os.path.exists(f"{CACHE_DIR}/{i:03d}_{s}.npy")]
    assert not miss, f"cache incomplete (run the cache cell again), e.g. {miss[:4]}"
    print(f"(1) cache complete: {len(CASES)} cases x (img, msk, fg, lbl)")

    # (2) labels + class distribution (cached, resampled masks) -------------------------------------------------------------
    cnt = np.zeros((len(CASES), N_CLASSES), np.int64)
    for i in CASES:
        m = np.load(f"{CACHE_DIR}/{i:03d}_msk.npy", mmap_mode="r")
        b = np.bincount(np.asarray(m).ravel(), minlength=N_CLASSES + 1)
        assert b[N_CLASSES:].sum() == 0, f"case {i}: label values outside {sorted(LABELS)}"      # nothing above class 2
        cnt[i] = b[:N_CLASSES]
    tot = cnt.sum(0)
    print("(2) label values in every cached mask are within", sorted(LABELS), "-> OK")
    print("    voxel share  : " + " | ".join(f"{LABELS[c]} {100 * tot[c] / tot.sum():.3f}%" for c in range(N_CLASSES)))
    print(f"    cases with liver: {(cnt[:, 1] > 0).sum()}/{len(CASES)} | with tumor: {(cnt[:, 2] > 0).sum()}/{len(CASES)} | tumor voxels per tumor case (median): {int(np.median(cnt[cnt[:, 2] > 0, 2]))}")
    # the cached labelled-voxel centres really sit on liver/tumor voxels
    rngc = np.random.default_rng(0); bad = 0; n_lbl = 0
    for i in CASES:
        lc = np.load(f"{CACHE_DIR}/{i:03d}_lbl.npy")
        if len(lc) == 0:
            continue
        m = np.load(f"{CACHE_DIR}/{i:03d}_msk.npy", mmap_mode="r")
        pick = lc[rngc.choice(len(lc), min(500, len(lc)), replace=False)].astype(int)
        vals_at = np.asarray(m)[pick[:, 0], pick[:, 1], pick[:, 2]]
        bad += int((~np.isin(vals_at, FG_LABELS)).sum()); n_lbl += len(pick)
    assert bad == 0, f"{bad} cached forced-foreground centres are not on a liver/tumor voxel"
    print(f"    forced-foreground centres checked: {n_lbl} sampled coordinates, all on liver/tumor voxels -> OK")

    # (3) forced-foreground sampling, batch 8, 100 batches (800 patches) -------------------------------------------------------
    B = 8
    ds_fg = LiTSPatchDataset(CASES, proposed, steps=100 * B, batch=B)                    # FG_FRAC = 1/3
    ds_nofg = LiTSPatchDataset(CASES, proposed, steps=100 * B, batch=B, fg_frac=0.0)     # reference: Part 1 rule only (no forcing)
    s1, s0 = patch_stats(ds_fg, 100), patch_stats(ds_nofg, 100)
    print(f"(3) forced patches per batch: {ds_fg.n_forced}/{B} = {100 * ds_fg.n_forced / B:.1f}% (required >= {100 * FG_FRAC:.1f}%)")
    print(f"    WITH forcing   : patches with liver/tumor voxel {100 * s1['fg']:.0f}% | with tumor voxel {100 * s1['tumor']:.0f}% | worst batch {100 * s1['min_batch_fg']:.0f}% | non-forced patches with fg by chance {100 * s1['fg_nonforced']:.0f}%")
    print(f"    WITHOUT forcing: patches with liver/tumor voxel {100 * s0['fg']:.0f}% | with tumor voxel {100 * s0['tumor']:.0f}%")
    print("    voxel share in patches (bg / liver / tumor):", np.round(100 * s1["class_vox"], 2), "% | label values:", s1["label_values"])
    assert s1["forced_all_fg"], "a forced patch has no liver/tumor voxel"
    assert s1["min_batch_fg"] >= FG_FRAC - 1e-9, "a batch has less than 1/3 patches with labelled foreground"
    assert set(s1["label_values"]) <= set(range(N_CLASSES)), "unexpected label values in patches"

    # (4) padding: real cases < 96 on a side + a synthetic self-test (volume 70 x 120 x 80 with liver/tumor near the short side) ---------
    small = [(i, np.load(f"{CACHE_DIR}/{i:03d}_img.npy", mmap_mode="r").shape) for i in CASES
             if min(np.load(f"{CACHE_DIR}/{i:03d}_img.npy", mmap_mode="r").shape) < 96]
    print("(4) real volumes with a side < 96 voxels (padded with PAD_HU / 0):", small if small else "none")


    def padding_selftest():
        global CACHE_DIR
        old, tmp = CACHE_DIR, tempfile.mkdtemp()
        try:
            D, H, W = 70, 120, 80                                              # D < 96 and W < 96 -> padding needed on two axes
            img = np.full((D, H, W), -1000, np.int16); msk = np.zeros((D, H, W), np.uint8)
            img[5:65, 10:110, 5:75] = 40; msk[5:65, 10:110, 5:75] = 1; img[5:65, 10:110, 5:75] += 20
            img[30:40, 50:60, 30:40] = 90; msk[30:40, 50:60, 30:40] = 2
            np.save(f"{tmp}/999_img.npy", img); np.save(f"{tmp}/999_msk.npy", msk)
            np.save(f"{tmp}/999_fg.npy", np.argwhere(img > -500).astype(np.int16)); np.save(f"{tmp}/999_lbl.npy", np.argwhere(msk > 0).astype(np.int16))
            CACHE_DIR = tmp
            ds = LiTSPatchDataset([999], proposed, steps=64, batch=8)
            for k in range(64):
                x, y, forced = ds.sample(k)
                assert x.shape == (1, 96, 96, 96) and y.shape == (1, 96, 96, 96), (x.shape, y.shape)
                assert set(torch.unique(y).tolist()) <= {0.0, 1.0, 2.0}
                assert float(x.min()) >= 0 and float(x.max()) <= 1
                if forced:
                    assert (y > 0).any()
            # padded region (beyond the real volume) must be: mask 0 and window value exactly 0.0, for the base window AND for random windows
            for pipe in (control, proposed):
                for _ in range(20):
                    # crop at the origin => voxels [70:, :, :] along the first (D) axis are padding
                    xx = np.array(img[:, :, :]); xx = pad_to_min(xx, 96, PAD_HU); yy = pad_to_min(msk, 96, 0)
                    w = pipe._random_windowing(xx.astype(np.float32), to_grayscale=False)
                    assert (w[D:] == 0).all() and (w[:, :, W:] == 0).all() and (yy[D:] == 0).all() and (yy[:, :, W:] == 0).all()
            return True
        finally:
            CACHE_DIR = old; shutil.rmtree(tmp, ignore_errors=True)


    padding_selftest()
    print("    synthetic 70x120x80 volume: shape (1,96,96,96), labels in {0,1,2}, padded voxels = mask 0 / window 0.0, forced patches contain liver/tumor -> OK")

    # (5) The same raw-HU crop windowed 5 times: every call draws a NEW window -> one window per patch.
    for i in CASES:
        msk_i = np.load(f"{CACHE_DIR}/{i:03d}_msk.npy", mmap_mode="r")
        if (msk_i == 2).sum() > 500:
            break
    else:
        raise RuntimeError("no case with enough tumor voxels found")
    img_i = np.load(f"{CACHE_DIR}/{i:03d}_img.npy", mmap_mode="r")
    z = int((np.asarray(msk_i) == 2).sum(axis=(1, 2)).argmax())
    cy, cx = [int(v) for v in ndi.center_of_mass(np.asarray(msk_i[z]) == 2)]
    y0 = int(np.clip(cy - 48, 0, img_i.shape[1] - 96)); x0 = int(np.clip(cx - 48, 0, img_i.shape[2] - 96))
    crop = np.array(img_i[z, y0:y0 + 96, x0:x0 + 96], dtype=np.float32)

    fig, ax = plt.subplots(1, 6, figsize=(18, 3.2))
    ax[0].imshow(control._random_windowing(crop, to_grayscale=False), cmap="gray", vmin=0, vmax=1); ax[0].set_title("control (fixed 65/169)")
    for k in range(1, 6):
        ax[k].imshow(proposed._random_windowing(crop, to_grayscale=False), cmap="gray", vmin=0, vmax=1); ax[k].set_title(f"proposed draw {k}")
    for a in ax:
        a.axis("off")
    plt.savefig(f"{DRIVE_CACHE}/windowing_check.png", dpi=100, bbox_inches="tight"); plt.close()
    print("2b checks passed")

    print("prep done: cache in", DRIVE_CACHE)


# ====================================================================================================
# Optional node-local copy of the cache (notebook cell 32, only with --local-cache)
# ====================================================================================================
if args.local_cache and STAGE in ("smoke", "train", "external"):
    # ============================================================
    # CELL A2 - OPTIONAL: copy the cache to a node-local disk (random reads from the shared storage can be slow).
    # Results/checkpoints still go to Drive (RESULTS_DIR is built from DRIVE_CACHE below).
    # ============================================================
    import shutil
    LOCAL_CACHE = args.local_cache
    if not all(os.path.exists(f"{LOCAL_CACHE}/{len(vols) - 1:03d}_{s}.npy") for s in ("fg", "lbl")):   # *_lbl.npy is new (Decision 4)
        shutil.copytree(DRIVE_CACHE, LOCAL_CACHE, dirs_exist_ok=True, ignore=shutil.ignore_patterns("results*"))
    CACHE_DIR = LOCAL_CACHE
    print("CACHE_DIR ->", CACHE_DIR)


# ====================================================================================================
# STAGE smoke (GPU): notebook cell 52
# ====================================================================================================
if STAGE == "smoke":
    # ============================================================
    # CELL 8b - SMOKE TEST. Nothing here changes the pipeline; it only checks it. Results -> RESULTS_DIR/smoke_test.json
    # ============================================================
    import datetime


    def three_class_checks():
        """3-class end-to-end checks on synthetic data (no dataset needed). Raises AssertionError on any inconsistency."""
        assert N_CLASSES == 3 and sorted(LABELS) == [0, 1, 2] and TUMOR_LABEL == 2
        # (a) model: 3 output channels, 3 deep-supervision heads (full, 1/2, 1/4 resolution), eval returns full-res only
        m = UNet3D(base=4)
        m.train(); outs = m(torch.zeros(2, 1, 32, 32, 32))
        assert [tuple(o.shape) for o in outs] == [(2, 3, 32, 32, 32), (2, 3, 16, 16, 16), (2, 3, 8, 8, 8)], [tuple(o.shape) for o in outs]
        m.eval(); assert tuple(m(torch.zeros(1, 1, 32, 32, 32)).shape) == (1, 3, 32, 32, 32)
        # (b) loss: labels 0/1/2, DS targets keep 0/1/2 under nearest interpolation, class mapping (channel c <-> label c)
        g = torch.Generator().manual_seed(0)
        y = torch.zeros(2, 1, 32, 32, 32); y[:, :, 4:28, 4:28, 4:28] = 1; y[:, :, 12:20, 12:20, 12:20] = 2
        for s in (16, 8):
            assert set(torch.unique(F.interpolate(y, size=(s,) * 3, mode="nearest")).tolist()) <= {0.0, 1.0, 2.0}
        onehot = lambda lab: F.one_hot(lab.long()[:, 0], 3).permute(0, 4, 1, 2, 3).float()
        perfect = 20 * onehot(y)
        assert dice_ce(perfect, y).item() < 1e-3, "perfect prediction must give ~0 loss"
        swapped = 20 * onehot(torch.where(y == 1, torch.full_like(y, 2), torch.where(y == 2, torch.ones_like(y), y)))   # liver <-> tumor swapped
        assert dice_ce(swapped, y).item() > 1.0, "swapping liver and tumor must be punished (class mapping)"
        assert ds_loss([perfect, perfect[:, :, ::2, ::2, ::2], perfect[:, :, ::4, ::4, ::4]], y).item() < 1e-3
        # (c) predict_prob on a small volume (side < 96 -> padding): (3,D,H,W), probabilities sum to 1, argmax in {0,1,2}
        vol = np.full((70, 100, 60), -1000.0, np.float32); vol[10:60, 10:90, 10:50] = 60.0
        mm = UNet3D(base=4).to(device)
        pr = predict_prob(mm, vol, bs=2)
        assert pr.shape == (3, 70, 100, 60) and np.allclose(pr.sum(0), 1, atol=1e-3), pr.shape
        assert set(np.unique(pr.argmax(0)).tolist()) <= {0, 1, 2}
        # (d) to_original_grid: tumor = channel 2 only (liver = channel 1 must NOT count as tumor), both resampling modes
        ref = sitk.GetImageFromArray(np.zeros((40, 50, 30), np.int16)); ref.SetSpacing(prep.new_spacing)
        p = np.zeros((3, 40, 50, 30), np.float32); p[0] = 0.5
        p[2, 5:15, 5:15, 5:15] = 0.9; p[1, 20:35, 20:35, 10:25] = 0.9
        for lin in (True, False):
            t = to_original_grid(p, ref, linear=lin)
            assert t.dtype == bool and t.shape == (40, 50, 30)
            assert t[8:12, 8:12, 8:12].all() and not t[22:33, 22:33, 12:23].any() and not t[0:3, 0:3, 0:3].any(), f"tumor mapping wrong (linear={lin})"
        # (e) evaluation uses label 2 only
        gt = np.zeros((10, 10, 10), bool); gt[2:6, 2:6, 2:6] = True
        assert abs(dice_score(gt, gt) - 1.0) < 1e-9 and dice_score(np.zeros_like(gt), gt) == 0.0
        print("three_class_checks: OK (3 output channels, 3 DS heads, loss class mapping, predict_prob, to_original_grid, dice_score)")


    def _val_cases_with_tumor(fold_ids, n):
        out = []
        for i in fold_ids:
            if (np.load(f"{CACHE_DIR}/{i:03d}_msk.npy", mmap_mode="r") == TUMOR_LABEL).sum() > 500:
                out.append(i)
            if len(out) == n:
                break
        return out


    def smoke_test(rep=0, fold=0, n_val=3, require_tumor=True, cfg=None):
        cfg = SMOKE if cfg is None else cfg
        three_class_checks()
        rec = dict(date=datetime.datetime.now().isoformat(timespec="seconds"), smoke_cfg=cfg, full_cfg=CFG, device=device, arms={}, passed=False, oom=False)
        if device == "cuda":
            rec["gpu"] = torch.cuda.get_device_name(0); rec["gpu_total_GiB"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
            print("GPU:", rec["gpu"], f"{rec['gpu_total_GiB']} GiB")
        else:
            print("WARNING: no GPU - the memory check is not possible on CPU")
        folds = FOLDS_BY_REP[rep]
        train_ids = [i for f, ids in enumerate(folds) if f != fold for i in ids]
        val_ids = _val_cases_with_tumor(folds[fold], n_val)
        ok = True
        for arm in ("proposed", "control"):
            a = {}
            try:
                model, losses = fit(train_ids, arm, cfg, tag=f"smoke {arm}")
            except torch.cuda.OutOfMemoryError as e:
                rec["oom"] = True; rec["oom_arm"] = arm
                json.dump(rec, open(f"{RESULTS_DIR}/smoke_test.json", "w"), indent=1)
                print(f"\nOUT OF MEMORY with batch {cfg['BATCH']} (patch {cfg['PATCH']}, base {cfg['BASE']}) on {rec.get('gpu')}.\n"
                      "The batch size was NOT changed. Report this and choose an alternative (needs approval), e.g.:\n"
                      "  A) BATCH=2, ACCUM=4 (same effective batch 8; BatchNorm statistics over 2 patches = Mismatch)\n"
                      "  B) BATCH=4, ACCUM=2 (effective batch 8; BatchNorm over 4)\n"
                      "  C) a GPU with more memory, keeping batch 8 (recommended if the paper settings must be kept)")
                raise RuntimeError("smoke test stopped: batch size does not fit") from e
            a["losses"] = [round(l, 4) for l in losses]
            a["loss_decreased"] = bool(np.isfinite(losses).all() and losses[-1] < losses[0])
            if device == "cuda":
                a["peak_mem_GiB"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            # predictions on validation cases with tumor
            pred_vox = np.zeros(N_CLASSES, np.int64); dsc = []
            for i in val_ids:
                gt_img = sitk.ReadImage(segs[i]); gt = sitk.GetArrayFromImage(gt_img) == TUMOR_LABEL
                prob = predict_prob(model, np.load(f"{CACHE_DIR}/{i:03d}_img.npy"))
                pred_vox += np.bincount(prob.argmax(0).ravel(), minlength=N_CLASSES)
                dsc.append(dice_score(to_original_grid(prob, gt_img), gt))
            a["pred_voxels_bg_liver_tumor"] = [int(v) for v in pred_vox]
            a["classes_present"] = [bool(v > 0) for v in pred_vox]
            a["tumor_dice_val"] = [round(d, 3) for d in dsc]
            a["ok"] = bool(a["loss_decreased"] and a["classes_present"][0] and a["classes_present"][1] and (a["classes_present"][2] or not require_tumor))
            ok &= a["ok"]; rec["arms"][arm] = a
            print(f"[{arm}] loss {a['losses']} decreased: {a['loss_decreased']} | predicted voxels bg/liver/tumor: {a['pred_voxels_bg_liver_tumor']} | "
                  f"tumor Dice on {len(val_ids)} val cases: {a['tumor_dice_val']} | peak GPU mem: {a.get('peak_mem_GiB', 'n/a')} GiB")
            del model
            if device == "cuda":
                torch.cuda.empty_cache()
        rec["passed"] = bool(ok)
        json.dump(rec, open(f"{RESULTS_DIR}/smoke_test.json", "w"), indent=1)
        print("SMOKE TEST", "PASSED" if ok else "FAILED (see above; full training stays blocked)")
        return rec


    # require_tumor=False: after only 3 x 50 steps the rare tumor class is often not predicted yet; loss decrease, no NaN/OOM, background + liver are still required
    SMOKE_REC = smoke_test(require_tumor=False)


# ====================================================================================================
# STAGE train (GPU): notebook cell 54 (folds / arms from the command line, results.json merge-safe)
# ====================================================================================================
if STAGE == "train":
    import re
    RES_PATH = f"{RESULTS_DIR}/results.json"
    RESULTS = json.load(open(RES_PATH)) if os.path.exists(RES_PATH) else {}

    def save_results(res):
        # one job per fold may run at the same time: merge with what is on disk, then write atomically (os.replace)
        res = json.loads(json.dumps(res))
        cur = json.load(open(RES_PATH)) if os.path.exists(RES_PATH) else {}
        if all(cur.get(k) == res.get(k) for k in ("_exp_cfg", "_infer_cfg", "_folds")):
            cur.update(res); res = cur
        tmp = f"{RES_PATH}.tmp{os.getpid()}"
        json.dump(res, open(tmp, "w")); os.replace(tmp, RES_PATH)


    # (1) everything stored in RESULTS_DIR belongs to ONE experimental configuration; refuse to mix (QUICK vs PAPER, other classes / probabilities / seed ...)
    EXP_CFG = dict(fg_frac=round(FG_FRAC, 8), fg_labels=list(FG_LABELS), weight_decay=WEIGHT_DECAY, n_classes=N_CLASSES, p_l=round(float(P_L), 8), p_w=round(float(P_W), 8), seed=SEED,
                   batch_dice=BATCH_DICE, ds_weights=list(DS_WEIGHTS), cfg=CFG)
    if "_exp_cfg" in RESULTS and RESULTS["_exp_cfg"] != EXP_CFG:
        raise RuntimeError(f"RESULTS_DIR holds results of another configuration.\n stored: {RESULTS['_exp_cfg']}\n now   : {EXP_CFG}\n"
                           "-> use another RESULTS_DIR (or delete results.json and the *.pt files)")
    RESULTS["_exp_cfg"] = EXP_CFG
    _FOLDS_JSON = {str(r): f for r, f in FOLDS_BY_REP.items()}   # fold assignment of every repetition (depends on dataset size / order and SEED + r)
    if RESULTS.get("_folds", _FOLDS_JSON) != _FOLDS_JSON:
        raise RuntimeError("RESULTS_DIR holds results computed with different fold assignments (dataset or seed changed) -> use another RESULTS_DIR")
    RESULTS["_folds"] = _FOLDS_JSON

    # (2) scores are only comparable if they were computed with the SAME inference chain; otherwise re-score from the checkpoints
    INFER_CFG = dict(gaussian=GAUSSIAN_BLEND, prob_resample=PROB_RESAMPLE, decision="argmax", n_classes=N_CLASSES, overlap=0.5, win=96)
    if RESULTS.get("_infer_cfg") != INFER_CFG:
        if any(not k.startswith("_") for k in RESULTS):
            print("inference settings changed -> old scores dropped, checkpoints will be re-evaluated (no retraining)")
        RESULTS = {"_exp_cfg": EXP_CFG, "_infer_cfg": INFER_CFG, "_folds": _FOLDS_JSON}

    # (3) GATE: full training only after the smoke test (section 8b) passed with exactly this configuration
    SMOKE_PATH = f"{RESULTS_DIR}/smoke_test.json"
    _sm = json.load(open(SMOKE_PATH)) if os.path.exists(SMOKE_PATH) else {}
    if not (_sm.get("passed") and _sm.get("smoke_cfg") == SMOKE and _sm.get("full_cfg") == CFG):
        raise RuntimeError("Full training is blocked: run the smoke test (section 8b) first; it must pass with cfg=SMOKE and CFG=PAPER. "
                           f"Found: {_sm if _sm else 'no smoke_test.json'}")

    FOLDS_TO_RUN = list(args.folds)   # full 4-fold CV (3 reps x 4 folds x 2 arms = 24 runs). Use [0] for a single fold
    for rep in REPS_TO_RUN:       # REPS_TO_RUN is set in the config cell: [0] or [0, 1, 2]
        for fold in FOLDS_TO_RUN:
            for arm in args.arms:
                key = run_key(arm, rep, fold)
                if key in RESULTS:
                    continue
                if os.path.exists(ckpt_path(arm, rep, fold)):     # trained earlier: only evaluate
                    print("re-evaluating checkpoint", key)
                    RESULTS[key] = evaluate(load_model(arm, rep, fold), FOLDS_BY_REP[rep][fold])
                else:
                    RESULTS[key] = train_fold(rep, fold, arm)
                save_results(RESULTS)
                print(key, "mean tumor DSC:", np.mean(list(RESULTS[key].values())))


# ====================================================================================================
# STAGE summary (CPU): notebook cell 56
# ====================================================================================================
if STAGE == "summary":
    RES_PATH = f"{RESULTS_DIR}/results.json"
    RESULTS = json.load(open(RES_PATH))
    from scipy.stats import wilcoxon
    from collections import defaultdict
    import re

    # [Paper] tumor DSC, Wilcoxon signed-rank test at p < 0.05. The paper does not say what the pairs are (Tab. III: "between folds").
    # [Assumption] both readings are reported:
    #   (a) FOLD LEVEL : pairs = (repetition, fold) mean Dice of the two arms. n = 4 (1 repetition) can never reach p < 0.05
    #                    (min two-sided p = 0.125); n = 12 (3 x 4-fold) can (min p = 2/4096).
    #   (b) PER CASE   : pairs = the same out-of-fold case under both arms (Dice averaged over the repetitions).
    def _parse(results):
        out = {"proposed": {}, "control": {}}
        for k, v in results.items():
            m = re.fullmatch(r"(proposed|control)_r(\d+)_f(\d+)", k)
            if m:
                out[m[1]][(int(m[2]), int(m[3]))] = {int(c): d for c, d in v.items()}
        return out


    def _per_case(arm_runs):
        acc = defaultdict(list)
        for v in arm_runs.values():
            for c, d in v.items():
                if not np.isnan(d):
                    acc[c].append(d)
        return {c: float(np.mean(d)) for c, d in acc.items()}


    def _wilcoxon(a, b, label):
        n = len(a)
        if n < 2:
            print(f"{label}: n = {n}, not enough pairs"); return
        p = wilcoxon(a, b).pvalue
        note = "" if n >= 6 else f"  (n = {n}: min possible two-sided p = {2 / 2 ** n:.4f}, p < 0.05 unreachable)"
        print(f"{label}: n = {n} pairs, mean diff (proposed - control) = {np.mean(np.array(a) - np.array(b)):+.4f}, "
              f"Wilcoxon p = {p:.4f} -> {'significant' if p < 0.05 else 'not significant'} at 0.05{note}")


    def summarize(results):
        runs = _parse(results)
        for a in ("proposed", "control"):
            fm = [float(np.nanmean(list(v.values()))) for _, v in sorted(runs[a].items())]
            if not fm:
                continue
            pc = np.array(list(_per_case(runs[a]).values()))
            print(f"{a:9s} {len(fm):2d} model(s) | DSC per (rep,fold): {np.round(fm, 3)}")
            print(f"{'':9s} mean {np.mean(fm):.3f} +- {np.std(fm):.3f} (std over models) | per-case {pc.mean():.3f} +- {pc.std():.3f} ({len(pc)} cases)")
        common = sorted(set(runs["proposed"]) & set(runs["control"]))
        if common:
            a = [float(np.nanmean(list(runs["proposed"][k].values()))) for k in common]
            b = [float(np.nanmean(list(runs["control"][k].values()))) for k in common]
            _wilcoxon(a, b, "(a) fold level ")
        pa, pb = _per_case(runs["proposed"]), _per_case(runs["control"])
        cc = sorted(set(pa) & set(pb))
        if len(cc) >= 6:
            _wilcoxon([pa[c] for c in cc], [pb[c] for c in cc], "(b) per case   ")


    summarize({k: v for k, v in RESULTS.items() if not k.startswith("_")})

    # ---- final model selection: best of the 12 runs per method (highest mean tumor DSC); proposed = Random Windowing, control = Fixed Windowing ----
    # ---- -> Best_Random_Windowing_Model.pth / Best_Fixed_Windowing_Model.pth ----
    import shutil
    for _arm, _name in (("proposed", "Best_Random_Windowing_Model.pth"), ("control", "Best_Fixed_Windowing_Model.pth")):
        _runs = {(r, f): float(np.nanmean(list(RESULTS[run_key(_arm, r, f)].values()))) for r in REPS_TO_RUN for f in FOLDS_TO_RUN}
        assert len(_runs) == 12, f"{_arm}: expected 12 runs, found {len(_runs)}"
        _r, _f = max(_runs, key=_runs.get)
        assert os.path.exists(ckpt_path(_arm, _r, _f)), f"{_arm}: checkpoint of the best run is missing: {ckpt_path(_arm, _r, _f)}"
        shutil.copyfile(ckpt_path(_arm, _r, _f), f"{RESULTS_DIR}/{_name}")
        print(f"{_arm} ({_name[5:-10].replace('_', ' ')}): best = rep {_r}, fold {_f} (mean tumor DSC {_runs[(_r, _f)]:.4f}) -> {RESULTS_DIR}/{_name}")


# ====================================================================================================
# STAGE external (GPU): notebook cells 58, 60
# ====================================================================================================
if STAGE == "external":
    def predict_external(models_by_arm, vol_path, seg_path, tumor_label=2):
        # resample the case ONCE, predict with every model; returns {arm: [DSC per model]} on the dataset's ORIGINAL mask (nan if no tumor)
        gt_img = sitk.ReadImage(seg_path)
        gt = sitk.GetArrayFromImage(gt_img) == tumor_label
        n = {a: len(m) for a, m in models_by_arm.items()}
        if gt.sum() == 0:
            return {a: [np.nan] * n[a] for a in models_by_arm}
        img, _ = prep._resampling(vol_path, seg_path)
        return {a: [dice_score(to_original_grid(predict_prob(m, img), gt_img), gt) for m in ms] for a, ms in models_by_arm.items()}


    import glob
    from scipy.stats import wilcoxon


    def load_models(arm, reps, folds):
        return [load_model(arm, r, f) for r in reps for f in folds if os.path.exists(ckpt_path(arm, r, f))]


    # Fill in the paths (check each dataset's label convention first!).
    EXTERNAL = {
        # "HepaticVessel": dict(vols=sorted(glob.glob("/content/ext/HV/imagesTr/*.nii*")),
        #                       segs=sorted(glob.glob("/content/ext/HV/labelsTr/*.nii*")), tumor_label=2),
        # "CRLM":          dict(vols=[...], segs=[...], tumor_label=...),
        # "HCC-TACE":      dict(vols=[...], segs=[...], tumor_label=...),
    }
    if "test_metadata" in globals():     # Part 1 already loaded HepaticVessel (Task08): use ALL its cases
        EXTERNAL["HepaticVessel"] = dict(vols=[os.path.join(test_data, m["image"][2:]) for m in test_metadata],
                                         segs=[os.path.join(test_data, m["label"][2:]) for m in test_metadata], tumor_label=2)


    def run_external(name, reps=None, folds=(0, 1, 2, 3), max_cases=None):
        reps = tuple(REPS_TO_RUN) if reps is None else tuple(reps)
        ds = EXTERNAL[name]
        vs, ss = ds["vols"][:max_cases], ds["segs"][:max_cases]
        models = {arm: load_models(arm, reps, folds) for arm in ("proposed", "control")}   # all on `device` (~80 MB each at BASE=32)
        print({a: len(m) for a, m in models.items()}, "models per arm")
        assert len(models["proposed"]) == len(models["control"]) > 0, "both arms need the same, non-zero number of checkpoints"
        out = {a: np.full((len(models[a]), len(vs)), np.nan) for a in models}                 # (models, cases)
        for j, (v, s) in enumerate(tqdm(list(zip(vs, ss)))):
            for a, d in predict_external(models, v, s, ds["tumor_label"]).items():
                out[a][:, j] = d
        valid = ~(np.isnan(out["proposed"]).any(0) | np.isnan(out["control"]).any(0))        # cases with a tumor in the GT
        for arm in out:
            fm = out[arm][:, valid].mean(axis=1)                 # mean tumor DSC of each model
            print(f"{name:14s} {arm:9s} DSC per model {np.round(fm, 3)}  mean {fm.mean():.3f} +- {fm.std():.3f}")
        a, b = out["proposed"][:, valid].mean(0), out["control"][:, valid].mean(0)
        p = wilcoxon(a, b).pvalue
        print(f"{name:14s} {int(valid.sum())} cases | Wilcoxon (per case, models averaged) p = {p:.4f} -> {'significant' if p < 0.05 else 'not significant'} at 0.05")
        return out


    # Usage (after filling EXTERNAL):  EXT_RES = {n: run_external(n) for n in EXTERNAL}

    MAX_EXT_CASES = args.max_ext_cases
    if "HepaticVessel" in EXTERNAL:
        EXT_RES = {"HepaticVessel": run_external("HepaticVessel", max_cases=MAX_EXT_CASES)}
    else:
        print("HepaticVessel is not loaded (see the Test Pipeline section: HV_DIR) -> external test skipped")


# ====================================================================================================
# STAGE export (CPU): notebook cell 62
# ====================================================================================================
if STAGE == "export":
    import glob, zipfile
    ckpts = sorted(glob.glob(f"{RESULTS_DIR}/*_r*_f*.pt"))
    extra = [p for p in (f"{RESULTS_DIR}/results.json", f"{RESULTS_DIR}/smoke_test.json") if os.path.exists(p)]
    print(len(ckpts), "model(s):", [os.path.basename(p) for p in ckpts])
    print("results folder:", RESULTS_DIR)
    ZIP_PATH = f"{TEAM}/final_models.zip"
    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_STORED) as z:
        for p in ckpts + extra:
            z.write(p, os.path.basename(p))
    print(f"zip: {os.path.getsize(ZIP_PATH) / 2**20:.0f} MB")
    print("zip written to", ZIP_PATH, "-> download it from OnDemand > Files")

