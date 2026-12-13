"""Shared pieces for the industrial benchmarks (ELPV, KolektorSDD2, MVTec AD 2).

- Data loaders for ELPV and KolektorSDD2, including the approximate-module fold rule of ELPV.
- The three-channel logarithmic input: L = ln(I + 2); channels L - median(L), L - G_16 * L, L - G_4 * L,
  scaled by a fixed robust scale (1.4826 x MAD, estimated once on training images) and clipped to +-3.
- Halley-iteration matrix square root used for covariance pooling (7 iterations, trace normalization).
- Common-exposure gains and the three spatial light fields (plus a saturating spot) used in the stress tests.
"""
import glob
import hashlib
import itertools
import os

import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)
EXPOSURE_GAINS = (0.5, 0.7, 1.4, 2.0)
LIGHT_FIELDS = ("gradient", "vignette", "shadow", "spot")


# ---------------------------------------------------------------- data
def elpv_root(data_dir):
    """Accept either the cloned elpv-dataset repository or its src/elpv_dataset/data folder."""
    for cand in (os.path.join(data_dir, "src", "elpv_dataset", "data"), data_dir):
        if os.path.exists(os.path.join(cand, "labels.csv")):
            return cand
    raise FileNotFoundError(f"labels.csv not found under {data_dir}")


def load_elpv(data_dir):
    """Returns gray images (N x 300 x 300, uint8), defect level 0..3 (probability x 3), cell type, and fold 0..4.

    Folds approximate modules: consecutive images of the same cell type are grouped into blocks of 60
    (one block ~ one module), and a block goes to fold md5(block index) mod 5.
    """
    import cv2
    root = elpv_root(data_dir)
    rows = [line.split() for line in open(os.path.join(root, "labels.csv"))]
    images = np.stack([cv2.imread(os.path.join(root, path), 0) for path, _, _ in rows])
    level = np.array([round(float(p) * 3) for _, p, _ in rows])
    cell_type = np.array([r[2] for r in rows])
    block, b = [], 0
    for _, group in itertools.groupby(range(len(rows)), key=lambda i: cell_type[i]):
        group = list(group)
        for j in range(0, len(group), 60):
            block += [b] * len(group[j:j + 60]); b += 1
    fold = np.array([int(hashlib.md5(str(v).encode()).hexdigest(), 16) % 5 for v in block])
    return images, level, cell_type, fold


def elpv_dev_half(n):
    """Development half of ELPV cells (used for epoch selection and calibration): md5(cell index) is even."""
    return np.array([int(hashlib.md5(str(i).encode()).hexdigest(), 16) % 2 == 0 for i in range(n)])


def load_ksdd2(data_dir):
    """KolektorSDD2 official train / test split; images resized to 232 x 640 (gray); label = mask is non-empty.
    Files without a *_GT.png mask (e.g. duplicated '(copy)' files in some archives) are skipped."""
    import cv2
    out = {}
    for split in ("train", "test"):
        files = sorted(f for f in glob.glob(os.path.join(data_dir, split, "*.png"))
                       if not f.endswith("_GT.png") and os.path.exists(f.replace(".png", "_GT.png")))
        if not files:
            raise FileNotFoundError(f"no images under {os.path.join(data_dir, split)}")
        images = np.stack([cv2.resize(cv2.imread(f, 0), (232, 640), interpolation=cv2.INTER_AREA) for f in files])
        labels = np.array([int(cv2.imread(f.replace(".png", "_GT.png"), 0).max() > 0) for f in files])
        out[split] = (images, labels)
    return out


# ---------------------------------------------------------------- inputs
def log3_unscaled(gray):
    """Three-channel log input before scaling. gray: float array in 0..255."""
    import cv2
    L = np.log(gray.astype(np.float32) + 2)
    return np.stack([L - np.median(L), L - cv2.GaussianBlur(L, (0, 0), 16), L - cv2.GaussianBlur(L, (0, 0), 4)], -1)


def robust_scale(images, step=53):
    """Per-channel robust scale 1.4826 x MAD of the unscaled log input, from a subsample of training images."""
    stride = max(1, len(images) // 200)
    S = np.concatenate([log3_unscaled(x).reshape(-1, 3)[::step] for x in images[::stride]])
    return 1.4826 * np.median(np.abs(S - np.median(S, 0)), 0) + 1e-6


def make_input(gray, mode, scale=None):
    """mode 'raw': gray / 255 replicated to three channels with ImageNet normalization;
    mode 'log': three-channel log input divided by the fixed scale and clipped to +-3;
    mode 'log_local': local-window-only log input with channel 0 (whole-image median) zeroed."""
    gray = gray.astype(np.float32)
    if mode == "raw":
        x = np.repeat((gray / 255)[..., None], 3, -1)
        return (x - IMAGENET_MEAN) / IMAGENET_STD
    if mode == "log":
        return np.clip(log3_unscaled(gray) / scale, -3, 3).astype(np.float32)
    if mode == "log_local":
        x = np.clip(log3_unscaled(gray) / scale, -3, 3).astype(np.float32)
        x[..., 0] = 0.0
        return x
    raise ValueError(mode)


# ---------------------------------------------------------------- light perturbations
def light_field(h, w, kind, seed=1601):
    """Multiplicative light field L(x, y). kinds 0-2 have L <= 1 (no new saturation); kind 3 is a saturating spot.
    0 gradient: horizontal 0.35 -> 1.0; 1 vignette: 1 - 0.65 (r / r_max)^2; 2 shadow: 1 - 0.6 exp(-d^2 / 2 s^2), s = short side / 3;
    3 spot: 0.6 + 1.0 exp(-d^2 / 2 s^2). Shadow / spot centres are drawn with a fixed seed."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rng = np.random.default_rng(seed); cx, cy = rng.uniform(0.3, 0.7) * w, rng.uniform(0.3, 0.7) * h
    if kind == 0:
        return (0.35 + 0.65 * xx / max(w - 1, 1)).astype(np.float32)
    if kind == 1:
        r2 = ((xx - (w - 1) / 2) ** 2 + (yy - (h - 1) / 2) ** 2) / (((w - 1) / 2) ** 2 + ((h - 1) / 2) ** 2)
        return (1 - 0.65 * r2).astype(np.float32)
    g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (min(h, w) / 3) ** 2)).astype(np.float32)
    return (1 - 0.6 * g) if kind == 2 else (0.6 + 1.0 * g)


# ---------------------------------------------------------------- Halley square root
def _solve(A, B):
    """torch.linalg.solve with a CPU fallback for backends without batched LU (e.g. Apple MPS)."""
    import torch
    if A.device.type == "mps":
        try:
            return torch.linalg.solve(A, B)
        except (RuntimeError, NotImplementedError):
            return torch.linalg.solve(A.cpu(), B.cpu()).to(A.device)
    return torch.linalg.solve(A, B)


def halley_sqrt(S, steps=7, reg=1e-4):
    """Matrix square root of a batch of SPD matrices by the coupled Halley iteration
    Y <- Y M, Z <- M Z, M = (I + 3 Z Y)^-1 (3 I + Z Y), started from Y = S / tr(S), Z = I; result rescaled by sqrt(tr(S)).
    A small trace-relative ridge keeps the iteration well conditioned."""
    import torch
    with torch.autocast(device_type=S.device.type, enabled=False):
        S = S.float(); B, d, _ = S.shape; I = torch.eye(d, device=S.device, dtype=S.dtype).expand(B, d, d)
        tr = S.diagonal(dim1=1, dim2=2).sum(1).clamp_min(1e-12); S = S + (reg * tr / d).view(B, 1, 1) * I
        t = S.diagonal(dim1=1, dim2=2).sum(1); Y = S / t.view(B, 1, 1); Z = I.clone()
        for _ in range(steps):
            P = Z @ Y; M = _solve(I + 3 * P, 3 * I + P); Y = Y @ M; Z = M @ Z
        return Y * t.sqrt().view(B, 1, 1)
