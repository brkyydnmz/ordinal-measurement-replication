#!/usr/bin/env python3
"""Evaluate the supervised industrial runs written by train_supervised.py (three seeds per configuration).

ELPV (test half = cells whose md5(index) is odd; development half used for epoch selection and calibration):
  per seed and fold, the epoch with the best quadratic-weighted kappa on the development cells is selected; class probabilities
  P(y > k) = sigmoid(s - theta_k); folds are combined out of fold; the three seeds are averaged (ensemble).
  Metrics on the test half: quadratic-weighted kappa of the most probable class, accuracy, AUC of (y > 0) against 1 - P(level 0),
  and the RPS conformal set at 90% (calibrated on the development half).
KolektorSDD2 (official test split, last epoch): average precision and AUROC of the three-seed mean of sigmoid scores.
Paired comparisons: 1,000 paired bootstrap resamples of test items (ensemble), plus the sign of the difference in each seed.
Common exposure (seed mean, last epoch): metric under gain g minus metric without gain.
Spatial light (seed mean, last epoch): drop = metric under the light field minus the clean metric, and
Delta = drop(input_a) - drop(input_b) per pooling (log vs. raw, log_local vs. raw, and log_local vs. log),
with a 1,000-resample unclustered paired bootstrap of the three-field mean over test items.

Usage:  python3 evaluate_supervised.py --runs-dir runs
"""
import argparse
import glob
import hashlib
import os

import numpy as np
from sklearn.metrics import average_precision_score, cohen_kappa_score, roc_auc_score

CONFIGS = ["raw_gap", "log_gap", "log_local_gap", "raw_halley", "log_halley", "log_local_halley"]
PAIRS = [("log_gap", "raw_gap"), ("log_halley", "raw_halley"), ("raw_halley", "raw_gap"), ("log_halley", "log_gap")]
GAINS = (0.5, 0.7, 1.4, 2.0)
FIELDS = ("gradient", "vignette", "shadow", "spot")
N_ELPV = 2624


def sig(x): return 1 / (1 + np.exp(-x))


def probs(s, th):
    c = sig(s[:, None] - th[None]); P = np.c_[1 - c[:, 0], c[:, :-1] - c[:, 1:], c[:, -1]]; return np.clip(P, 0, 1)


def qwk(y, p): return cohen_kappa_score(y, p, weights="quadratic", labels=[0, 1, 2, 3])


def rps(P, y): F = np.cumsum(P, 1)[:, :3]; return ((F - (y[:, None] <= np.arange(3)[None])) ** 2).sum(1)


def rps_cp(Pc, yc, Pt, yt, a=0.1):
    s = rps(Pc, yc); q = np.sort(s)[min(len(s) - 1, int(np.ceil((len(s) + 1) * (1 - a))) - 1)]
    A = np.stack([rps(Pt, np.full(len(Pt), g)) for g in range(4)], 1) <= q; lo = A.argmax(1); hi = 3 - A[:, ::-1].argmax(1)
    return np.mean((yt >= lo) & (yt <= hi)), np.mean(hi - lo + 1)


DEV = np.array([int(hashlib.md5(str(i).encode()).hexdigest(), 16) % 2 == 0 for i in range(N_ELPV)])
TE, DV = np.flatnonzero(~DEV), np.flatnonzero(DEV)


def m3(P, y, ix): return np.array([qwk(y[ix], P[ix].argmax(1)), np.mean(P[ix].argmax(1) == y[ix]), roc_auc_score(y[ix] > 0, 1 - P[ix, 0])])


def elpv_seed(runs, cfg, seed):
    files = sorted(glob.glob(os.path.join(runs, f"elpv_{cfg}_s{seed}_k*.npz")))
    if len(files) < 5:
        return None
    P = np.full((N_ELPV, 4), np.nan); PL = P.copy(); PG = np.full((len(GAINS), N_ELPV, 4), np.nan); PF = np.full((len(FIELDS), N_ELPV, 4), np.nan)
    y = np.zeros(N_ELPV, int)
    for f in files:
        z = np.load(f, allow_pickle=True); ix = z["idx"]; y[ix] = z["y"]; d = DEV[ix]
        sc = [qwk(z["y"][d], probs(z["S"][e][d], z["TH"][e]).argmax(1)) for e in range(len(z["S"]))]; e = int(np.argmax(sc))
        P[ix] = probs(z["S"][e], z["TH"][e]); PL[ix] = probs(z["S"][-1], z["TH"][-1])
        for a in range(len(GAINS)): PG[a, ix] = probs(z["SG"][a], z["TH"][-1])
        for a in range(len(FIELDS)): PF[a, ix] = probs(z["SL"][a], z["TH"][-1])
    return dict(P=P, PL=PL, PG=PG, PF=PF, y=y)


def ci(v): return f"[{np.percentile(v, 2.5):+.3f}; {np.percentile(v, 97.5):+.3f}]"


def rule(per_seed, lo, hi):
    if all(v > 0 for v in per_seed) and lo > 0: return "consistent (+)"
    if all(v < 0 for v in per_seed) and hi < 0: return "consistent (-)"
    return "not consistent"


def elpv_report(runs, rng):
    R = {c: [elpv_seed(runs, c, s) for s in range(3)] for c in CONFIGS}; R = {c: v for c, v in R.items() if all(x is not None for x in v)}
    if not R:
        print("ELPV: no complete runs found"); return
    print("ELPV (test half; three-seed ensemble)\n")
    print("| configuration | kappa per seed | kappa seed mean | ensemble kappa | accuracy | AUC (y > 0) | RPS-CP 90% coverage / width | exposure kappa change x0.5 / x0.7 / x1.4 / x2 |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    E = {}
    for c, runs_ in R.items():
        y = runs_[0]["y"]; ks = [m3(r["P"], y, TE)[0] for r in runs_]; P = sum(r["P"] for r in runs_) / 3; E[c] = (P, y, runs_)
        m = m3(P, y, TE); cov, wid = rps_cp(P[DV], y[DV], P[TE], y[TE])
        ex = np.mean([[qwk(y[TE], r["PG"][g][TE].argmax(1)) - qwk(y[TE], r["PL"][TE].argmax(1)) for g in range(len(GAINS))] for r in runs_], 0)
        print(f"| {c} | " + " / ".join(f"{k:.3f}" for k in ks) + f" | {np.mean(ks):.3f} | {m[0]:.3f} | {m[1]:.3f} | {m[2]:.3f} | {cov:.3f} / {wid:.2f} | " + " / ".join(f"{v:+.3f}" for v in ex) + " |")
    print("\n| comparison (ensemble) | kappa difference [95%] | AUC difference [95%] | kappa difference per seed | direction |\n| --- | --- | --- | --- | --- |")
    for b, a in PAIRS:
        if a not in E or b not in E: continue
        (Pa, y, Ra), (Pb, _, Rb) = E[a], E[b]; d0 = m3(Pb, y, TE) - m3(Pa, y, TE); ds = []
        for _ in range(1000):
            r = TE[rng.integers(0, len(TE), len(TE))]; ds.append(m3(Pb, y, r) - m3(Pa, y, r))
        ds = np.array(ds); per = [m3(rb["P"], y, TE)[0] - m3(ra["P"], y, TE)[0] for ra, rb in zip(Ra, Rb)]
        print(f"| {b} - {a} | {d0[0]:+.3f} {ci(ds[:, 0])} | {d0[2]:+.3f} {ci(ds[:, 2])} | " + ", ".join(f"{v:+.3f}" for v in per)
              + f" | {rule(per, np.percentile(ds[:, 0], 2.5), np.percentile(ds[:, 0], 97.5))} |")
    spatial(E, "elpv", rng)


def ksdd2_report(runs, rng):
    K = {}
    print("\nKolektorSDD2 (official test split, last epoch)\n")
    print("| configuration | AP per seed | AP seed mean | ensemble AP | ensemble AUROC | exposure AP change x0.5 / x0.7 / x1.4 / x2 |\n| --- | --- | --- | --- | --- | --- |")
    for c in CONFIGS:
        files = [os.path.join(runs, f"ksdd2_{c}_s{s}.npz") for s in range(3)]
        if not all(os.path.exists(f) for f in files): continue
        Z = [np.load(f) for f in files]; y = Z[0]["y"]; ap = [average_precision_score(y, z["S"][-1]) for z in Z]
        s = sum(sig(z["S"][-1]) for z in Z) / 3
        ex = np.mean([[average_precision_score(y, z["SG"][g]) - average_precision_score(y, z["S"][-1]) for g in range(len(GAINS))] for z in Z], 0)
        K[c] = (s, y, ap, Z)
        print(f"| {c} | " + " / ".join(f"{v:.3f}" for v in ap) + f" | {np.mean(ap):.3f} | {average_precision_score(y, s):.3f} | {roc_auc_score(y, s):.3f} | " + " / ".join(f"{v:+.3f}" for v in ex) + " |")
    if not K:
        print("KolektorSDD2: no complete runs found"); return
    print("\n| comparison (ensemble) | AP difference [95%] | AP difference per seed | direction |\n| --- | --- | --- | --- |")
    for b, a in PAIRS:
        if a not in K or b not in K: continue
        (sa, y, apa, _), (sb, _, apb, _) = K[a], K[b]; ds = []
        for _ in range(1000):
            r = rng.integers(0, len(y), len(y))
            if y[r].sum() == 0: continue
            ds.append(average_precision_score(y[r], sb[r]) - average_precision_score(y[r], sa[r]))
        d0 = average_precision_score(y, sb) - average_precision_score(y, sa); per = [q - p for p, q in zip(apa, apb)]
        print(f"| {b} - {a} | {d0:+.3f} {ci(ds)} | " + ", ".join(f"{v:+.3f}" for v in per) + f" | {rule(per, np.percentile(ds, 2.5), np.percentile(ds, 97.5))} |")
    spatial({c: v for c, v in K.items()}, "ksdd2", rng)


def spatial(E, ds_name, rng):
    """Spatial light fields: drop under each field (seed mean) and Delta = drop(log) - drop(raw)."""
    if ds_name == "elpv":
        def drops(run, ix):
            k0 = qwk(run["y"][ix], run["PL"][ix].argmax(1)); return np.array([qwk(run["y"][ix], run["PF"][a][ix].argmax(1)) - k0 for a in range(4)])
        runs_of = {c: v[2] for c, v in E.items()}; base_ix = TE
    else:
        def drops(z, ix):
            a0 = average_precision_score(z["y"][ix], z["S"][-1][ix]); return np.array([average_precision_score(z["y"][ix], z["SL"][a][ix]) - a0 for a in range(4)])
        runs_of = {c: v[3] for c, v in E.items()}; base_ix = np.arange(len(next(iter(E.values()))[1]))
    print(f"\nSpatial light fields ({ds_name}; last epoch; seed mean): metric change under each field\n")
    print("| configuration | gradient | vignette | shadow | mean of three | spot (saturating) |\n| --- | --- | --- | --- | --- | --- |")
    for c, runs_ in runs_of.items():
        D = np.mean([drops(r, base_ix) for r in runs_], 0)
        print(f"| {c} | {D[0]:+.3f} | {D[1]:+.3f} | {D[2]:+.3f} | {D[:3].mean():+.3f} | {D[3]:+.3f} |")
    print("\n| pooling / pair | Delta = drop(B) - drop(A), mean of three fields [95%] | Delta per seed |\n| --- | --- | --- |")
    for pool in ("gap", "halley"):
        for b_in, a_in in (("log", "raw"), ("log_local", "raw"), ("log_local", "log")):
            a, b = f"{a_in}_{pool}", f"{b_in}_{pool}"
            if a not in runs_of or b not in runs_of: continue
            f = lambda ix: np.mean([drops(r, ix) for r in runs_of[b]], 0) - np.mean([drops(r, ix) for r in runs_of[a]], 0)
            d0 = f(base_ix); B = []
            for _ in range(1000):
                r = base_ix[rng.integers(0, len(base_ix), len(base_ix))]
                if ds_name == "ksdd2" and runs_of[a][0]["y"][r].sum() == 0: continue
                B.append(f(r)[:3].mean())
            per = [drops(rb, base_ix)[:3].mean() - drops(ra, base_ix)[:3].mean() for ra, rb in zip(runs_of[a], runs_of[b])]
            print(f"| {pool}: {b_in} - {a_in} | {d0[:3].mean():+.3f} {ci(B)} | " + ", ".join(f"{v:+.3f}" for v in per) + " |")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--runs-dir", default="runs", help="folder with the .npz files of train_supervised.py")
    ap.add_argument("--seed", type=int, default=11, help="bootstrap random seed")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    elpv_report(args.runs_dir, rng); ksdd2_report(args.runs_dir, rng)


if __name__ == "__main__":
    main()
