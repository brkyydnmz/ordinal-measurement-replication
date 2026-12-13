#!/usr/bin/env python3
"""Unsupervised baseline on MVTec AD 2: WideResNet50 PatchCore with raw RGB input and with the three-channel log input.

Features: torchvision wide_resnet50_2 (ImageNet), layer2 (stride 8) and layer3 (stride 16, upsampled to stride 8), each locally
averaged over 3 x 3 (PatchCore), concatenated to 1,536 dimensions. Images are resized so that the short side is --size pixels
(default 512) and both sides are multiples of 32.
Memory bank: train/good images (regular light) only; a fixed-seed random subsample of patches (--bank-patches, default 300,000),
reduced to 10% by greedy k-centre coreset selection in a fixed 128-d random projection. Patch score = nearest-neighbour
distance (full 1,536-d); image score = maximum patch score. Anomaly maps live on the stride-8 grid; masks are area-averaged to
that grid (>= 0.5 -> defect).
Metrics per lighting condition (test_public, good / bad): image AUROC, pixel AUROC, and AU-PRO up to a false-positive rate of
0.05 (per-component overlap, FPR on defect-free pixels, trapezoidal integration, normalized by 0.05; thresholds at 400 score
quantiles). Paired bootstrap (1,000 resamples of objects, the same resample for every lighting condition): log - raw.
Inputs: raw = RGB with ImageNet normalization; log = luminance Y, L = ln(Y + 2), channels L - median(L), L - G_16 * L, L - G_4 * L,
fixed robust scale (1.4826 x MAD from 40 training images), clipped to +-3.

Example:  python3 patchcore_mvtec_ad2.py --data-dir /data/mvtec_ad_2 --categories vial,wallplugs,can,sheet_metal --out-dir runs_patchcore
"""
import argparse
import glob
import os

import numpy as np

LIGHTS = ["regular", "overexposed", "underexposed", "shift_1", "shift_2", "shift_3"]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)
N_THRESHOLDS = 400


def read(path, size):
    import cv2
    im = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB); h, w = im.shape[:2]; s = size / min(h, w)
    H, W = int(round(h * s / 32)) * 32, int(round(w * s / 32)) * 32
    return cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)


def log3_luminance(im):
    import cv2
    L = np.log(im.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32) + 2)
    return np.stack([L - np.median(L), L - cv2.GaussianBlur(L, (0, 0), 16), L - cv2.GaussianBlur(L, (0, 0), 4)], -1)


class Extractor:
    def __init__(self, device, weights_file=None):
        import torch
        import torchvision
        if weights_file:
            m = torchvision.models.wide_resnet50_2(); m.load_state_dict(torch.load(weights_file, map_location="cpu"))
        else:
            m = torchvision.models.wide_resnet50_2(weights=torchvision.models.Wide_ResNet50_2_Weights.IMAGENET1K_V1)
        self.m, self.dev = m.to(device).eval(), device

    def __call__(self, x):
        import torch
        import torch.nn.functional as F
        m = self.m
        with torch.no_grad():
            t = torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1)[None].float().to(self.dev)
            t = m.maxpool(m.relu(m.bn1(m.conv1(t)))); t = m.layer1(t); a = m.layer2(t); b = m.layer3(a)
            a = F.avg_pool2d(a, 3, 1, 1); b = F.interpolate(F.avg_pool2d(b, 3, 1, 1), size=a.shape[-2:], mode="bilinear", align_corners=False)
            return torch.cat([a, b], 1)[0].permute(1, 2, 0)


def coreset(V, ratio=0.1, seed=1601):
    """Greedy k-centre coreset in a fixed 128-d random projection."""
    import torch
    g = torch.Generator(device="cpu").manual_seed(seed); P = (torch.randn(V.shape[1], 128, generator=g) / 128 ** 0.5).to(V.device)
    Z = V @ P; M = max(1, int(len(V) * ratio)); chosen = [int(torch.randint(len(V), (1,), generator=g))]; d = torch.cdist(Z, Z[chosen]).squeeze(1)
    for _ in range(M - 1):
        i = int(torch.argmax(d)); chosen.append(i); d = torch.minimum(d, torch.cdist(Z, Z[i:i + 1]).squeeze(1))
    return V[chosen]


def pro_counts(hm, gt, thresholds):
    """Per-image counts: false positives on defect-free pixels, number of such pixels, overlap of every connected defect component."""
    from scipy import ndimage
    neg = ~gt; fp = np.array([(hm[neg] >= e).sum() for e in thresholds]); lab, n = ndimage.label(gt)
    ov = np.array([[(hm[lab == k] >= e).mean() for e in thresholds] for k in range(1, n + 1)]).reshape(n, len(thresholds))
    return fp, neg.sum(), ov


def au_pro(fp, nneg, ov, limit=0.05):
    fpr = fp.sum(0) / max(1, nneg.sum()); pro = np.concatenate(ov, 0).mean(0) if sum(len(o) for o in ov) else np.zeros_like(fpr)
    o = np.argsort(fpr); fpr, pro = fpr[o], pro[o]; k = fpr <= limit
    if k.sum() < 2: return np.nan
    x = np.r_[fpr[k], limit]; y = np.r_[pro[k], np.interp(limit, fpr, pro)]
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return trapz(y, x) / limit


def run_category(args, ext, cat, mode):
    import cv2
    import torch
    root = os.path.join(args.data_dir, cat); rng = np.random.default_rng(1601)
    files = sorted(glob.glob(os.path.join(root, "train", "good", "*.png")))[:6 if args.smoke else None]
    scale = None
    if mode == "log":
        S = np.concatenate([log3_luminance(read(f, args.size)).reshape(-1, 3)[::97] for f in files[:40]]); scale = 1.4826 * np.median(np.abs(S - np.median(S, 0)), 0) + 1e-6
    to_input = (lambda im: (im.astype(np.float32) / 255 - IMAGENET_MEAN) / IMAGENET_STD) if mode == "raw" else (lambda im: np.clip(log3_luminance(im) / scale, -3, 3).astype(np.float32))
    V = []
    for f in files:
        v = ext(to_input(read(f, args.size))).reshape(-1, 1536); k = min(len(v), max(1, args.bank_patches // len(files)))
        V.append(v[torch.from_numpy(rng.choice(len(v), k, replace=False)).to(v.device)])
    bank = coreset(torch.cat(V)); out = {}
    for light in LIGHTS:
        ys, ss, hms, gts = [], [], [], []
        for label_dir, y in (("good", 0), ("bad", 1)):
            for f in sorted(glob.glob(os.path.join(root, "test_public", label_dir, f"*_{light}.png")))[:2 if args.smoke else None]:
                F_ = ext(to_input(read(f, args.size))); H, W = F_.shape[:2]; q = F_.reshape(-1, 1536)
                d = torch.cat([torch.cdist(q[i:i + 2048], bank).min(1).values for i in range(0, len(q), 2048)]).reshape(H, W).cpu().numpy()
                stem = os.path.splitext(os.path.basename(f))[0]
                g = cv2.imread(os.path.join(root, "test_public", "ground_truth", "bad", f"{stem}_mask.png"), 0) if y else None
                g = np.zeros((H, W), bool) if g is None else cv2.resize((g > 0).astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) >= 0.5
                ys.append(y); ss.append(d.max()); hms.append(d); gts.append(g)
        out[light] = dict(y=np.array(ys), s=np.array(ss), hm=hms, gt=gts)
    return out, len(bank)


def summarize(K, thresholds):
    out = {}
    for light, k in K.items():
        c = [pro_counts(h, g, thresholds) for h, g in zip(k["hm"], k["gt"])]
        out[light] = dict(y=k["y"], s=k["s"], fp=np.stack([x[0] for x in c]), nneg=np.array([x[1] for x in c]), ov=[x[2] for x in c],
                          px=(np.concatenate([h.ravel() for h in k["hm"]]), np.concatenate([g.ravel() for g in k["gt"]])))
    return out


def measure(o, ix):
    from sklearn.metrics import roc_auc_score
    y, s = o["y"][ix], o["s"][ix]; img = roc_auc_score(y, s) if len(set(y)) > 1 else np.nan
    return img, au_pro(o["fp"][ix], o["nneg"][ix], [o["ov"][i] for i in ix])


def main():
    ap = argparse.ArgumentParser(description="PatchCore on MVTec AD 2, raw vs three-channel log input.", formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--data-dir", required=True, help="MVTec AD 2 root (one folder per category with train/ and test_public/)")
    ap.add_argument("--categories", default="vial,wallplugs,can,sheet_metal")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--bank-patches", type=int, default=300000)
    ap.add_argument("--weights-file", default=None, help="optional local state dict of wide_resnet50_2 (default: torchvision IMAGENET1K_V1)")
    ap.add_argument("--out-dir", default="runs_patchcore")
    ap.add_argument("--smoke", action="store_true", help="a few images only (code path check)")
    args = ap.parse_args()
    import torch
    from sklearn.metrics import roc_auc_score
    dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    ext = Extractor(dev, args.weights_file); os.makedirs(args.out_dir, exist_ok=True); rng = np.random.default_rng(7)
    for cat in args.categories.split(","):
        R = {}
        for mode in ("raw", "log"):
            K, nb = run_category(args, ext, cat, mode)
            allv = np.concatenate([h.ravel() for k in K.values() for h in k["hm"]]); thr = np.quantile(allv, np.linspace(0, 1, N_THRESHOLDS))[::-1]
            R[mode] = summarize(K, thr); R[mode]["_bank"] = nb
        n = len(R["raw"]["regular"]["y"]); assert all(len(R[m][l]["y"]) == n for m in ("raw", "log") for l in LIGHTS)
        print(f"\n{cat} (memory bank {R['raw']['_bank']}; {n} test images per light)\n")
        print("| light | raw: AU-PRO / image AUROC / pixel AUROC | log: AU-PRO / image AUROC / pixel AUROC | AU-PRO difference [95%] | image AUROC difference [95%] |\n| --- | --- | --- | --- | --- |")
        D = np.zeros((200 if args.smoke else 1000, len(LIGHTS), 2))
        for b in range(len(D)):
            r = rng.integers(0, n, n)
            for j, light in enumerate(LIGHTS):
                (xa, wa), (xb, wb) = measure(R["raw"][light], r), measure(R["log"][light], r); D[b, j] = (wb - wa, xb - xa)
        point = []
        for j, light in enumerate(LIGHTS):
            a, b = R["raw"][light], R["log"][light]; ix = np.arange(n)
            pa = roc_auc_score(a["px"][1], a["px"][0]) if a["px"][1].any() else np.nan; pb = roc_auc_score(b["px"][1], b["px"][0]) if b["px"][1].any() else np.nan
            (ia, ua), (ib, ub) = measure(a, ix), measure(b, ix); point.append(ub - ua)
            q = lambda c: f"[{np.nanpercentile(D[:, j, c], 2.5):+.3f}; {np.nanpercentile(D[:, j, c], 97.5):+.3f}]"
            print(f"| {light} | {ua:.3f} / {ia:.3f} / {pa:.3f} | {ub:.3f} / {ib:.3f} / {pb:.3f} | {ub - ua:+.3f} {q(0)} | {ib - ia:+.3f} {q(1)} |", flush=True)
        m = np.nanmean(D[:, :, 0], 1)
        print(f"| mean of six lights | | | {np.nanmean(point):+.3f} [{np.nanpercentile(m, 2.5):+.3f}; {np.nanpercentile(m, 97.5):+.3f}] | |")
        np.savez(os.path.join(args.out_dir, f"{cat}_counts.npz"), **{f"{m_}_{l}_{k}": R[m_][l][k] for m_ in ("raw", "log") for l in LIGHTS for k in ("y", "s", "fp", "nneg")})


if __name__ == "__main__":
    main()
