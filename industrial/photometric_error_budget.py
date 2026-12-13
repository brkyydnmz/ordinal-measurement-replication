#!/usr/bin/env python3
"""Photometric error budget of the input transforms on MVTec AD 2 (no model, no labels; masks are not read).

For pairs of images of the same object under the regular light (X_a) and another condition (X_b: overexposed, underexposed,
shift_1..3; test_public, matched by file name), each transform phi is applied to the gray image I (unweighted mean of the
three colour channels, 0..255, resized to --height pixels) and the relative residual of the high-pass component is measured:

    r = RMS(phi_s(X_b) - phi_s(X_a)) / RMS(phi_s(X_a)),    phi_s(X) = X - G_s * X   (Gaussian blur, reflected border), s in {4, 16}.

Transforms: raw I / 255 (not invariant; baseline), ln(I + eps) for eps in {2, 8, 32}, scaled inverse hyperbolic sine
asinh(I / (0.1 median(I))), and the gain-normalized linear baseline I / median(I) (the last two cancel a common gain exactly).
Reference: channel 0 of the log input, ln(I + 2) - median, compared directly (not high-passed).
Pure-gain prediction: g = median(I_b / I_a) over mid tones; the same residual computed for phi(g I_a) is what would remain if the
light change were a pure gain. Regions (on the regular frame, pixels >= 250 in either frame excluded): interior (distance to
the image border >= 2s), border band (< 2s), and dark (darkest 25% of the regular frame).
Summary per condition: median over pairs within a category, then median of category medians, separately for the development
categories (can, sheet_metal, vial, wallplugs) and the held-out categories (fabric, fruit_jelly, rice, walnuts).
Rules written in advance (printed from the summaries):
  K1  interior residual of ln(I + 2) < raw at both s, under over- and under-exposure;
  K2  under-exposure, dark 25%, s = 4: ratio asinh / ln(I + 2) <= 0.9 (asinh better), >= 1.1 (worse), otherwise no difference;
  K3  ln(I + 2), s = 16: border / interior ratio > 1.5 means the border term dominates.

Usage:
  python3 photometric_error_budget.py --smoke                                  (synthetic pairs, < 10 s, reads no files)
  python3 photometric_error_budget.py --data-dir /data/mvtec_ad_2 --out budget.json
"""
import argparse
import glob
import json
import os

import numpy as np

ALL = ["can", "fabric", "fruit_jelly", "rice", "sheet_metal", "vial", "wallplugs", "walnuts"]
DEVELOPMENT = ["can", "sheet_metal", "vial", "wallplugs"]
HELD_OUT = ["fabric", "fruit_jelly", "rice", "walnuts"]
CONDITIONS = ["overexposed", "underexposed", "shift_1", "shift_2", "shift_3"]
SIGMAS = (4, 16)
REGIONS = ("interior", "border", "dark")
ALPHA = 0.1


def transforms(I):
    d = {"raw": I / 255.0}
    for e in (2, 8, 32):
        d[f"log eps={e}"] = np.log(I + e)
    m = max(float(np.median(I)), 1e-3)
    d["scaled asinh"] = np.arcsinh(I / (ALPHA * m))
    d["I/median(I)"] = I / m
    return d


def highpass(X, s):
    import cv2
    return X - cv2.GaussianBlur(X, (0, 0), s)


def rms(v): return float(np.sqrt(np.mean(v ** 2))) if v.size else float("nan")


def measure_pair(a, b):
    """a = regular frame, b = other condition (float32, same shape). Returns {(transform, s, region): (measured, pure-gain)} and g."""
    h, w = a.shape; yy, xx = np.mgrid[:h, :w]; dist = np.minimum(np.minimum(yy, h - 1 - yy), np.minimum(xx, w - 1 - xx))
    valid = (a < 250) & (b < 250); mid = (a > 30) & (a < 220) & (b > 5) & (b < 250)
    g = float(np.median(b[mid] / a[mid])) if mid.sum() > 100 else float("nan")
    dark = valid & (a <= np.quantile(a[valid], 0.25)) if valid.any() else valid
    Ta, Tb, Tg = transforms(a), transforms(b), transforms(g * a if np.isfinite(g) else a); R = {}
    for s in SIGMAS:
        masks = {"interior": valid & (dist >= 2 * s), "border": valid & (dist < 2 * s), "dark": dark}
        for name in Ta:
            fa, fb, fg = highpass(Ta[name], s), highpass(Tb[name], s), highpass(Tg[name], s)
            for reg, mk in masks.items():
                p = rms(fa[mk]); R[(name, s, reg)] = (rms((fb - fa)[mk]) / p, rms((fg - fa)[mk]) / p) if p > 0 else (float("nan"), float("nan"))
    ch0 = lambda I: np.log(I + 2) - np.median(np.log(I + 2)); fa, fb, fg = ch0(a), ch0(b), ch0(g * a if np.isfinite(g) else a)
    for reg, mk in {"interior": valid & (dist >= 32), "border": valid & (dist < 32), "dark": dark}.items():
        p = rms(fa[mk]); R[("channel 0 (reference)", 0, reg)] = (rms((fb - fa)[mk]) / p, rms((fg - fa)[mk]) / p) if p > 0 else (float("nan"), float("nan"))
    return R, g


def summarize(K, groups):
    """K: [(category, condition, R, g)] -> per category medians and, per group, the median of category medians."""
    O = {}
    for cat, cond, R, _ in K:
        for k, v in R.items():
            O.setdefault(cat, {}).setdefault(cond, {}).setdefault(k, []).append(v)
    S = {cat: {cond: {k: (float(np.nanmedian([x[0] for x in v])), float(np.nanmedian([x[1] for x in v])), len(v)) for k, v in d.items()} for cond, d in di.items()} for cat, di in O.items()}
    for gname, cats in groups.items():
        cats = [c for c in cats if c in S]
        if not cats: continue
        S[gname] = {}
        for cond in sorted({c for k in cats for c in S[k]}):
            ks = [S[k][cond] for k in cats if cond in S[k]]
            S[gname][cond] = {key: (float(np.nanmedian([d[key][0] for d in ks if key in d])), float(np.nanmedian([d[key][1] for d in ks if key in d])), sum(d[key][2] for d in ks if key in d)) for key in ks[0]}
    return S


def table(S, key):
    order = [("raw", s) for s in SIGMAS] + [(f"log eps={e}", s) for e in (2, 8, 32) for s in SIGMAS] + [("scaled asinh", s) for s in SIGMAS] + [("I/median(I)", s) for s in SIGMAS] + [("channel 0 (reference)", 0)]
    L = []
    for cond, d in S[key].items():
        n = next(iter(d.values()))[2]
        L += [f"\n{key} / {cond} ({n} pairs)\n", "| transform | sigma | " + " | ".join(f"{r}: measured / pure gain" for r in REGIONS) + " |", "| --- | --- |" + " --- |" * len(REGIONS)]
        for name, s in order:
            if (name, s, "interior") in d:
                L.append(f"| {name} | {s or '-'} | " + " | ".join(f"{d[(name, s, r)][0]:.3f} / {d[(name, s, r)][1]:.3f}" for r in REGIONS) + " |")
    return L


def rules(S, key):
    h = S[key]; L = [f"\nRules written in advance ({key})"]
    for cond in ("overexposed", "underexposed"):
        if cond not in h: continue
        d = h[cond]; ok = [d[("log eps=2", s, "interior")][0] < d[("raw", s, "interior")][0] for s in SIGMAS]
        L.append(f"- K1 ({cond}, interior): ln(I+2) vs raw at s=4: {d[('log eps=2', 4, 'interior')][0]:.3f} vs {d[('raw', 4, 'interior')][0]:.3f}; "
                 f"s=16: {d[('log eps=2', 16, 'interior')][0]:.3f} vs {d[('raw', 16, 'interior')][0]:.3f} -> {'met' if all(ok) else 'not met'}; "
                 f"I/median(I): {d[('I/median(I)', 4, 'interior')][0]:.3f} / {d[('I/median(I)', 16, 'interior')][0]:.3f}")
        o = d[("log eps=2", 16, "border")][0] / d[("log eps=2", 16, "interior")][0]
        L.append(f"- K3 ({cond}, ln(I+2), s=16): border / interior = {o:.2f} -> {'border term dominates' if o > 1.5 else 'border term does not dominate'}")
    if "underexposed" in h:
        d = h["underexposed"]; e = {x: d[(x, 4, "dark")][0] for x in ("log eps=2", "log eps=8", "log eps=32", "scaled asinh")}; r = e["scaled asinh"] / e["log eps=2"]
        L.append("- K2 (underexposed, dark 25%, s=4): " + "; ".join(f"{k} {v:.3f}" for k, v in e.items()) + f" -> asinh / ln(I+2) = {r:.2f}: "
                 + ("asinh better" if r <= 0.9 else "asinh worse" if r >= 1.1 else "no difference (+-10%)"))
    return L


def read_gray(path, height):
    import cv2
    im = cv2.imread(path, cv2.IMREAD_COLOR); W = int(round(im.shape[1] * height / im.shape[0] / 2)) * 2
    return cv2.resize(im, (W, height), interpolation=cv2.INTER_AREA).astype(np.float32).mean(-1)


def real_pairs(args):
    cats = [c for c in args.categories.split(",") if os.path.isdir(os.path.join(args.data_dir, c, "test_public"))]
    print("categories found:", ", ".join(cats) or "none"); K = []
    for cat in cats:
        for cond in CONDITIONS:
            for f in sorted(glob.glob(os.path.join(args.data_dir, cat, "test_public", "*", f"*_{cond}.png")))[:args.pairs]:
                r = f.replace(f"_{cond}.png", "_regular.png")
                if not os.path.exists(r): continue
                a, b = read_gray(r, args.height), read_gray(f, args.height)
                if a.shape == b.shape:
                    R, g = measure_pair(a, b); K.append((cat, cond, R, g))
    return K


def smoke_pairs():
    """Synthetic pairs: checks the code path and the exact invariances; reads no files."""
    import cv2
    g = np.random.default_rng(3); K = []; yy, xx = np.mgrid[:256, :320].astype(np.float32)
    for _ in range(4):
        tex = cv2.GaussianBlur(g.normal(0, 1, (256, 320)).astype(np.float32), (0, 0), 12) * 6 + cv2.GaussianBlur(g.normal(0, 1, (256, 320)).astype(np.float32), (0, 0), 1.5) * 0.4
        a = np.clip(90 * np.exp(tex * 0.35) * (0.4 + 0.6 * xx / 320), 1, 240)
        for cond, gain, field in (("overexposed", 1.6, 1.0), ("underexposed", 0.35, 1.0), ("shift_1", 1.0, 0.5 + 0.5 * yy / 256)):
            b = np.clip(np.rint(gain * field * a + g.normal(0, 1.2, a.shape)), 0, 255).astype(np.float32); R, gg = measure_pair(np.rint(a).astype(np.float32), b); K.append(("synthetic", cond, R, gg))
    return K


def main():
    ap = argparse.ArgumentParser(description="Photometric error budget of the input transforms on MVTec AD 2.", formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--data-dir", help="MVTec AD 2 root (one folder per category)")
    ap.add_argument("--categories", default=",".join(ALL))
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--pairs", type=int, default=40, help="maximum pairs per category and condition")
    ap.add_argument("--out", default=None, help="optional JSON file for the summaries (not overwritten if it exists)")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.out and os.path.exists(args.out):
        raise SystemExit(f"{args.out} exists; choose another name")
    if args.smoke:
        K = smoke_pairs(); S = summarize(K, {"synthetic (all)": ["synthetic"]}); keys = ["synthetic (all)"]
    else:
        if not args.data_dir: raise SystemExit("--data-dir is required (or use --smoke)")
        K = real_pairs(args); S = summarize(K, {"development (median of 4)": DEVELOPMENT, "held-out (median of 4)": HELD_OUT}); keys = [k for k in ("development (median of 4)", "held-out (median of 4)") if k in S]
    if not K: raise SystemExit("no matched pairs found")
    for k in keys:
        print("\n".join(table(S, k) + rules(S, k)))
    if args.smoke:
        d = S["synthetic (all)"]["underexposed"]
        assert d[("scaled asinh", 4, "interior")][1] < 1e-4 and d[("I/median(I)", 4, "interior")][1] < 1e-4, "gain-normalized transforms must be exactly gain invariant"
        a0 = np.clip(60 + 40 * np.sin(np.mgrid[:128, :160][1] / 7.0), 1, 240).astype(np.float32); R0, g0 = measure_pair(a0, 0.5 * a0)
        assert abs(g0 - 0.5) < 1e-6 and all(abs(v[0] - v[1]) < 1e-5 for v in R0.values()), "noise-free pure gain: measured must equal predicted"
        print("\nsmoke test passed")
    if args.out:
        with open(args.out, "w") as f:
            json.dump({k: {c: {f"{t} | s {s} | {r}": v for (t, s, r), v in d.items()} for c, d in di.items()} for k, di in S.items()}, f, indent=1)
        print("written:", args.out)


if __name__ == "__main__":
    main()
