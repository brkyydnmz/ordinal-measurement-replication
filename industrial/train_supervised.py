#!/usr/bin/env python3
"""Supervised industrial benchmarks: ELPV (4 ordinal defect levels, 5 approximate-module folds) and KolektorSDD2 (binary, official split).

Model: ConvNeXt V2-Nano (timm 'convnextv2_nano.fcmae_ft_in22k_in1k', ImageNet weights) with features at strides 8 / 16 / 32.
Pooling 'gap': global average of the three stages. Pooling 'halley': in addition, a covariance branch on the stride-8 and
stride-16 stages (1x1 conv to 32 channels, GroupNorm, ReLU; centred spatial covariance; Halley square root, 7 iterations;
upper triangle). Every pooled vector is LayerNorm-ed; head: dropout 0.5, linear 256, GELU, dropout 0.3, linear 1.
ELPV uses a cumulative-logit ordinal head (ordered thresholds); KolektorSDD2 uses BCE with positive-class weight.
Input 'raw', 'log', or 'log_local' (see common.make_input). Optimizer AdamW (backbone LR 3e-5, head LR 1e-4, weight decay 1e-4), one-cycle
schedule, gradient clipping 1.0, batch 16; training augmentation: random gain 0.8-1.25 and horizontal / vertical flips.

After every epoch the test images of the fold are scored (S: epochs x images; ELPV also stores the thresholds TH).
After the last epoch the test images are scored again
  - under common exposure gains I' = clip(g I, 0, 255), g in (0.5, 0.7, 1.4, 2.0)            -> SG
  - under spatial light fields I' = clip(L(x, y) I, 0, 255): gradient, vignette, shadow, spot -> SL
No weights are saved. Output: <out-dir>/<dataset>_<input>_<pooling>_s<seed>[_k<fold>].npz (read by evaluate_supervised.py).

Example:
  python3 train_supervised.py --dataset elpv  --data-dir /data/elpv-dataset --input log --pooling halley --seed 0 --out-dir runs
  python3 train_supervised.py --dataset ksdd2 --data-dir /data/KolektorSDD2  --input raw --pooling gap    --seed 1 --out-dir runs
"""
import argparse
import itertools
import os
import time

import numpy as np

from common import (EXPOSURE_GAINS, LIGHT_FIELDS, halley_sqrt, light_field, load_elpv, load_ksdd2, make_input,
                    robust_scale)


class ImageSet:
    """Module-level dataset (pickle-safe for macOS/Windows spawn multiprocessing)."""

    def __init__(self, images, labels, train, mode, scale, gain=1.0, field=None):
        self.I, self.y, self.train, self.mode, self.scale, self.gain, self.field = images, labels, train, mode, scale, gain, field

    def __len__(self):
        return len(self.I)

    def __getitem__(self, n):
        import torch
        I = self.I[n].astype(np.float32) * self.gain
        if self.field is not None:
            I = I * light_field(*I.shape, self.field)
        I = np.clip(I, 0, 255)
        if self.train:
            I = np.clip(I * np.random.uniform(0.8, 1.25), 0, 255)
            if np.random.rand() < 0.5:
                I = I[:, ::-1]
            if np.random.rand() < 0.5:
                I = I[::-1]
        x = make_input(np.ascontiguousarray(I), self.mode, self.scale)
        return torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1), torch.tensor(float(self.y[n])), n


def build(args):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class CovarianceBranch(nn.Module):
        def __init__(self, cin, d=32):
            super().__init__()
            self.reduce = nn.Sequential(nn.Conv2d(cin, d, 1, bias=False), nn.GroupNorm(8, d), nn.ReLU(inplace=True))
            self.register_buffer("tri", torch.triu(torch.ones(d, d)).flatten().nonzero().squeeze(1))
            self.out_dim = d * (d + 1) // 2

        def forward(self, f):
            x = self.reduce(f).float(); B, C, H, W = x.shape
            X = x.reshape(B, C, H * W); X = X - X.mean(2, keepdim=True); S = X @ X.transpose(1, 2) / (H * W)
            return halley_sqrt(S, 7).flatten(1)[:, self.tri]

    class Net(nn.Module):
        def __init__(self, n_out, pooling, cuda):
            super().__init__()
            import timm
            self.cuda_amp = cuda
            self.trunk = timm.create_model("convnextv2_nano.fcmae_ft_in22k_in1k", pretrained=True, features_only=True, out_indices=(1, 2, 3))
            ch = self.trunk.feature_info.channels()
            self.cov = nn.ModuleList([CovarianceBranch(ch[0]), CovarianceBranch(ch[1])]) if pooling == "halley" else None
            dims = list(ch) + ([c.out_dim for c in self.cov] if self.cov is not None else [])
            self.norm = nn.ModuleList([nn.LayerNorm(d) for d in dims])
            self.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(sum(dims), 256), nn.GELU(), nn.Dropout(0.3), nn.Linear(256, 1))
            self.n_out = n_out
            self.th0 = nn.Parameter(torch.tensor(-1.0)); self.dth = nn.Parameter(torch.zeros(max(n_out - 2, 0)))

        def thresholds(self):
            return self.th0 + torch.cat([torch.zeros(1, device=self.th0.device), torch.cumsum(F.softplus(self.dth) + 0.05, 0)])

        def forward(self, x):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.cuda_amp):
                fs = self.trunk(x)
            fs = [f.float() for f in fs]
            v = [f.mean((2, 3)) for f in fs] + ([c(f) for c, f in zip(self.cov, fs[:2])] if self.cov is not None else [])
            v = [n(t) for n, t in zip(self.norm, v)]
            return self.head(torch.cat(v, 1))[:, 0]

    def loss_fn(net, score, y, pos_weight):
        if net.n_out == 2:
            return F.binary_cross_entropy_with_logits(score, y, pos_weight=pos_weight)
        target = (y[:, None] > torch.arange(net.n_out - 1, device=y.device)[None]).float()
        return F.binary_cross_entropy_with_logits(score[:, None] - net.thresholds()[None], target)

    return ImageSet, Net, loss_fn


def train_one(args, Itr, ytr, Ite, yte, n_out):
    import torch
    from torch.utils.data import DataLoader
    ImageSet, Net, loss_fn = build(args)
    dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    cuda = dev.type == "cuda"
    if cuda:
        torch.backends.cuda.preferred_linalg_library("cusolver")
    scale = robust_scale(Itr) if args.input in ("log", "log_local") else None
    torch.manual_seed(1601 + args.seed); np.random.seed(1601 + args.seed)
    net = Net(n_out, args.pooling, cuda).to(dev)
    epochs = 1 if args.smoke else args.epochs
    pos_weight = torch.tensor(float((ytr == 0).sum() / max(1, (ytr > 0).sum())), device=dev)
    head = [p for n, p in net.named_parameters() if not n.startswith("trunk")]
    opt = torch.optim.AdamW([{"params": net.trunk.parameters(), "lr": args.backbone_lr}, {"params": head, "lr": args.head_lr}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [args.backbone_lr, args.head_lr], total_steps=epochs * (len(Itr) // 16), pct_start=0.15)
    kw = dict(num_workers=args.workers, pin_memory=cuda)
    train_loader = DataLoader(ImageSet(Itr, ytr, True, args.input, scale), batch_size=16, shuffle=True, drop_last=True,
                              persistent_workers=args.workers > 0, **kw)
    S = np.zeros((epochs, len(Ite)), np.float32); TH = np.zeros((epochs, max(n_out - 1, 1)), np.float32)

    def score(dataset):
        out = np.zeros(len(Ite), np.float32)
        with torch.no_grad():
            for x, _, n in DataLoader(dataset, batch_size=32, **kw):
                out[n.numpy()] = net(x.to(dev)).float().cpu().numpy()
        return out

    for ep in range(epochs):
        net.train(); t0 = time.time()
        for x, y, _ in train_loader:
            loss = loss_fn(net, net(x.to(dev)), y.to(dev), pos_weight)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        net.eval(); S[ep] = score(ImageSet(Ite, yte, False, args.input, scale))
        if n_out > 2:
            TH[ep] = net.thresholds().detach().cpu().numpy()
        print(f"epoch {ep}: loss {loss.item():.3f}, test score sd {S[ep].std():.3f}, {time.time() - t0:.0f} s", flush=True)
    SG = np.stack([score(ImageSet(Ite, yte, False, args.input, scale, gain=g)) for g in EXPOSURE_GAINS])
    SL = np.stack([score(ImageSet(Ite, yte, False, args.input, scale, field=k)) for k in range(len(LIGHT_FIELDS))])
    return S, SG, SL, (TH if n_out > 2 else None)


def main():
    ap = argparse.ArgumentParser(description="Train / score one configuration of the supervised industrial benchmarks.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--dataset", choices=["elpv", "ksdd2"], required=True)
    ap.add_argument("--data-dir", required=True, help="ELPV: cloned elpv-dataset repository; KolektorSDD2: folder with train/ and test/")
    ap.add_argument("--input", choices=["raw", "log", "log_local"], default="raw")
    ap.add_argument("--pooling", choices=["gap", "halley"], default="gap")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", default="0,1,2,3,4", help="ELPV folds to run (comma separated)")
    ap.add_argument("--epochs", type=int, default=None, help="default: 15 (ELPV), 20 (KolektorSDD2)")
    ap.add_argument("--backbone-lr", type=float, default=3e-5)
    ap.add_argument("--head-lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--smoke", action="store_true", help="one epoch on a few images (code path check only)")
    args = ap.parse_args()
    args.epochs = args.epochs or (15 if args.dataset == "elpv" else 20)
    os.makedirs(args.out_dir, exist_ok=True)
    tag = f"{args.dataset}_{args.input}_{args.pooling}_s{args.seed}" + ("_smoke" if args.smoke else "")
    if args.dataset == "elpv":
        I, y, cell_type, fold = load_elpv(args.data_dir); idx = np.arange(len(I))
        for k in [int(a) for a in args.folds.split(",")]:
            tr, te = idx[fold != k], idx[fold == k]
            if args.smoke:
                tr, te = tr[:64], te[:32]
            S, SG, SL, TH = train_one(args, I[tr], y[tr], I[te], y[te], 4)
            np.savez(os.path.join(args.out_dir, f"{tag}_k{k}.npz"), idx=te, S=S, SG=SG, SL=SL, TH=TH, y=y[te], cell_type=cell_type[te])
            print(f"{tag} fold {k} done", flush=True)
    else:
        D = load_ksdd2(args.data_dir); (Itr, ytr), (Ite, yte) = D["train"], D["test"]
        if args.smoke:
            Itr, ytr, Ite, yte = Itr[:64], ytr[:64], Ite[:32], yte[:32]
        S, SG, SL, _ = train_one(args, Itr, ytr, Ite, yte, 2)
        np.savez(os.path.join(args.out_dir, f"{tag}.npz"), S=S, SG=SG, SL=SL, y=yte)
        print(f"{tag} done", flush=True)


if __name__ == "__main__":
    main()
