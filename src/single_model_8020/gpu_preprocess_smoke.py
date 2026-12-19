import ast
import numpy as np
import torch
import random
from pathlib import Path

CACHE = Path("/data/iyassine/cw-26-dl-5/cache")
PATCH = 96
BATCH = 8

# Extract the actual GPU preprocessing function from train_single.py
source = Path("train_single.py").read_text()
tree = ast.parse(source)
node = next(
    n for n in tree.body
    if isinstance(n, ast.FunctionDef) and n.name == "gpu_prepare_batch"
)
ns = {"torch": torch}
exec(compile(ast.Module(body=[node], type_ignores=[]),
            "train_single.py", "exec"), ns)
gpu_prepare_batch = ns["gpu_prepare_batch"]

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available")

img = np.load(CACHE / "000_img.npy", mmap_mode="r")
msk = np.load(CACHE / "000_msk.npy", mmap_mode="r")
fg = np.load(CACHE / "000_fg.npy")
lbl = np.load(CACHE / "000_lbl.npy")

if len(fg) == 0 or len(lbl) == 0:
    raise RuntimeError("Case 000 does not have the required foreground coordinates")

xs, ys, lowers, uppers, flips = [], [], [], [], []

for i in range(BATCH):
    forced = i >= BATCH - 3
    coords = lbl if forced else fg
    c = coords[np.random.randint(len(coords))]

    starts = [
        int(np.clip(c[a] - PATCH // 2, 0, max(img.shape[a] - PATCH, 0)))
        for a in range(3)
    ]
    sl = tuple(slice(s, s + PATCH) for s in starts)

    x = np.array(img[sl])
    y = np.array(msk[sl])

    pad = [(0, max(0, PATCH - n)) for n in x.shape]
    if any(b for _, b in pad):
        x = np.pad(x, pad, constant_values=-1000)
        y = np.pad(y, pad, constant_values=0)

    if forced and not np.isin(y, (1, 2)).any():
        raise RuntimeError("Forced foreground patch has no foreground label")

    L, W = 65.0, 169.0
    if np.random.uniform() < 0.163:
        L = random.uniform(12, 130)
    if np.random.uniform() < 0.163:
        W = random.uniform(129, 298)

    xs.append(x[None].copy())
    ys.append(y[None].copy())
    lowers.append(L - W / 2)
    uppers.append(L + W / 2)
    flips.append([np.random.random() < 0.5 for _ in range(3)])

x = torch.from_numpy(np.stack(xs))
y = torch.from_numpy(np.stack(ys))
lower = torch.tensor(lowers, dtype=torch.float32)
upper = torch.tensor(uppers, dtype=torch.float32)
flips = torch.tensor(flips, dtype=torch.bool)

print("Input:", x.shape, x.dtype, "| labels:", y.shape, y.dtype)
print("GPU:", torch.cuda.get_device_name(0))

x, y = gpu_prepare_batch(x, y, lower, upper, flips, "cuda")
torch.cuda.synchronize()

assert x.shape == (8, 1, 96, 96, 96)
assert y.shape == (8, 1, 96, 96, 96)
assert torch.isfinite(x).all()
assert x.min() >= 0 and x.max() <= 1
assert set(torch.unique(y).cpu().tolist()) <= {0.0, 1.0, 2.0}

print("Output:", x.shape, x.dtype)
print("Labels:", torch.unique(y).cpu().tolist())
print("Windowing range:", float(x.min()), float(x.max()))
print("GPU allocated:", round(torch.cuda.max_memory_allocated() / 2**20), "MiB")
print("GPU PREPROCESSING SMOKE TEST: PASSED")
