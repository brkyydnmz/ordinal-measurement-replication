#!/usr/bin/env python3
"""Recompute the scan-side numbers of the paper from psa_open_scans_oof.csv alone.

Input: psa_open_scans_oof.csv (same folder; 11,380 PSA scans of the open Hugging Face set
jyesr/pokemon-tcg-grading). Columns:
  certificate_number, psa_grade (1-10), release_year (catalog-matched), release_era (0-6),
  batch_fold (0-4, submission-batch folds), is_dev_half (1 = development half),
  p1..p10 (10-grade out-of-fold probability vector of the base scan ensemble:
           ConvNeXt V2-Nano + Halley pooling, three seeds averaged).

What is checked (each line prints the recomputed value, the paper value and PASS/FAIL):
  0. Data integrity: 11,380 rows, 5,707 / 5,673 halves, probabilities sum to 1,
     the certificate-hash split rule reproduces is_dev_half for every card, and every
     submission batch (recomputed from certificate numbers) lies inside one fold.
  1. Table 3A, scan columns: image-free baselines (Always 9, Median grade, Year-only GBM,
     Year + certificate GBM on the development half and out of fold with batch folds)
     and the main model.
  2. Table 5A, row 1 (scan, base model): +-1, exact, MAE, within-era kappa, with a
     1,000-resample submission-batch cluster bootstrap 95% interval (descriptive), and the
     within-era AUC for grades 9-10 against 8 and below (score p9 + p10), plus Table 5D
     (per-era breakdown across all seven eras and within-era kappa excluding 2023-2026).
  3. Table 6A / 6B, scan columns: RPS-CP and shortest-contiguous conformal sets at 80/85/90%
     (calibrated on the development half, measured on the test half), class-conditional hull
     RPS-CP, image-free conformal widths (grade distribution only; year + certificate batch folds),
     the 5-fold batch-disjoint cross-conformal check on all 11,380 scans, and the false grade-10
     rule with eta = 2% (development -> test, and batch-disjoint).
  4. Supplementary Section S2.2 / S4 diagnostics (gap sensitivity, forward 80/20 certificate block,
     second-stage combined regressor, decision rule, top-class and p10 ECE) and the 200-card PSA
     certificate registry audit (psa_cert_audit_200.csv).

Dependencies: numpy and scikit-learn (the GBM baselines only). No other files are read.
Usage:  python3 verify_scan_tables.py [--csv path/to/psa_open_scans_oof.csv]
"""
import argparse, csv, hashlib, os, sys
import numpy as np

TOTAL = {"pass": 0, "fail": 0}


def check(name, value, target, tol):
    ok = abs(value - target) <= tol
    TOTAL["pass" if ok else "fail"] += 1
    print(f"  {'PASS' if ok else 'FAIL'}  {name:<58s} {value:10.4f}   paper {target:<8g} (tol {tol:g})")
    return ok


def info(name, text):
    print(f"  info  {name:<58s} {text}")


# ---------------------------------------------------------------- data
def load(path):
    with open(path, newline="") as f:
        R = list(csv.DictReader(f))
    cols = ["certificate_number", "psa_grade", "release_year", "release_era", "batch_fold", "is_dev_half"] + [f"p{g}" for g in range(1, 11)]
    assert list(R[0].keys()) == cols, f"unexpected columns: {list(R[0].keys())}"
    D = dict(cert=[r["certificate_number"] for r in R],
             y=np.array([int(r["psa_grade"]) - 1 for r in R]),            # 0..9
             year=np.array([float(r["release_year"]) for r in R]),
             era=np.array([int(r["release_era"]) for r in R]),
             fold=np.array([int(r["batch_fold"]) for r in R]),
             dev=np.array([r["is_dev_half"] == "1" for r in R]),
             P=np.array([[float(r[f"p{g}"]) for g in range(1, 11)] for r in R]))
    return D


def hash_dev_half(cert):
    """Development half if the MD5 digest of the certificate-number string is even."""
    return int(hashlib.md5(cert.encode()).hexdigest(), 16) % 2 == 0


def batches(cert):
    """Submission batch: block of sorted certificate numbers separated by a gap larger than 1,000."""
    c = np.array([int(x) for x in cert]); o = np.argsort(c); b = np.zeros(len(c), int)
    b[o] = np.cumsum(np.r_[0, np.diff(c[o]) > 1000]); return b


# ---------------------------------------------------------------- metrics
def qwk(t, p, w=None, K=10):
    """Quadratic weighted kappa (optionally with case weights)."""
    w = np.ones(len(t)) if w is None else w
    O = np.zeros((K, K)); np.add.at(O, (t, p), w); E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    W = (np.subtract.outer(np.arange(K), np.arange(K)) ** 2) / (K - 1) ** 2
    d = (W * E).sum(); return 1.0 - (W * O).sum() / d if d > 0 else 0.0


def within_era_kappa(y, p, era, min_cards=30):
    """Mean of per-era quadratic kappas, weighted by era size (eras with >= min_cards cards and >= 2 grades)."""
    v, w = [], []
    for e in np.unique(era):
        m = era == e
        if e >= 0 and m.sum() >= min_cards and len(set(y[m])) > 1:
            v.append(qwk(y[m], p[m])); w.append(m.sum())
    return float(np.average(v, weights=w)) if v else float("nan")


def grade_metrics(y, p, era):
    """exact, +-1, MAE, pooled kappa, within-era kappa (p: predicted grade index 0..9)."""
    return [np.mean(p == y), np.mean(np.abs(p - y) <= 1), np.mean(np.abs(p - y)), qwk(y, p), within_era_kappa(y, p, era)]


def expected_grade(P): return (P * np.arange(10.0)).sum(1) / P.sum(1)
def predicted_grade(P): return np.clip(np.rint(expected_grade(P)), 0, 9).astype(int)


def auc(t, s):
    """Mann-Whitney AUC with average ranks for ties."""
    order = np.argsort(s, kind="mergesort"); r = np.empty(len(s)); ss = s[order]; i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]: j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    n1 = t.sum(); n0 = len(t) - n1
    return (r[t].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def within_era_auc(t, s, era):
    """Era-size-weighted mean of per-era AUCs (eras with at least 5 positives and 5 negatives)."""
    v, w = [], []
    for e in np.unique(era):
        m = era == e
        if e >= 0 and 5 <= t[m].sum() <= m.sum() - 5: v.append(auc(t[m], s[m])); w.append(m.sum())
    return float(np.average(v, weights=w))


# ---------------------------------------------------------------- conformal
def q_level(s, a):
    n = len(s); return np.sort(s)[min(n - 1, int(np.ceil((n + 1) * (1 - a))) - 1)]


def rps(P, y):
    F = np.cumsum(P, 1)[:, :9]; return ((F - (y[:, None] <= np.arange(9)[None])) ** 2).sum(1)


def rps_scores(P): return np.stack([rps(P, np.full(len(P), g)) for g in range(10)], 1)


def shortest_scores(P):
    """s[i, y] = min{ M_{L-1} : y in W_L }, W_L the length-L window of largest mass (leftmost on ties), M_0 = 0."""
    P = P / P.sum(1, keepdims=True); n = len(P); C = np.concatenate([np.zeros((n, 1)), np.cumsum(P, 1)], 1)
    s = np.full((n, 10), np.inf); prev = np.zeros(n)
    for L in range(1, 11):
        mass = C[:, L:] - C[:, :-L]; start = mass.argmax(1); M = mass[np.arange(n), start]
        inside = (np.arange(10)[None] >= start[:, None]) & (np.arange(10)[None] < (start + L)[:, None])
        s = np.where(inside, np.minimum(s, prev[:, None]), s); prev = M
    return s


def conformal(score_fn, Pc, yc, Pt, yt, a):
    """Split conformal; the reported set is the contiguous hull [lo, hi] of {y : s(x, y) <= q}."""
    q = q_level(score_fn(Pc)[np.arange(len(yc)), yc], a); S = score_fn(Pt) <= q
    lo = np.where(S.any(1), S.argmax(1), 0); hi = np.where(S.any(1), 9 - S[:, ::-1].argmax(1), 9)
    return (yt >= lo) & (yt <= hi), hi - lo + 1


def false10(Pc, yc, Pt, eta=0.02):
    """Threshold = ceil((n0 + 1)(1 - eta))-th order statistic of p10 over calibration cards whose reference grade is not 10."""
    p = np.sort(Pc[yc != 9, 9] / Pc[yc != 9].sum(1)); t = p[int(np.ceil((len(p) + 1) * (1 - eta))) - 1]
    return t, Pt[:, 9] / Pt.sum(1) > t


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--csv", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "psa_open_scans_oof.csv"))
    ap.add_argument("--bootstrap", type=int, default=1000, help="cluster bootstrap resamples (default 1000)")
    A = ap.parse_args()
    D = load(A.csv); y, era, fold, dev, P, year = D["y"], D["era"], D["fold"], D["dev"], D["P"], D["year"]
    te, dv = np.flatnonzero(~dev), np.flatnonzero(dev); cert_num = np.array([float(c) for c in D["cert"]])

    print("0. Data integrity")
    check("rows", len(y), 11380, 0); check("development half", len(dv), 5707, 0); check("test half", len(te), 5673, 0)
    check("max |sum(p1..p10) - 1|", float(np.abs(P.sum(1) - 1).max()), 0.0, 1e-6)
    match = sum(hash_dev_half(c) == d for c, d in zip(D["cert"], dev))
    check("hash rule == is_dev_half (cards)", match, 11380, 0)
    b = batches(D["cert"]); split = sum(len(set(fold[b == k])) > 1 for k in np.unique(b))
    info("submission batches (gap > 1,000)", f"{len(np.unique(b))} batches; batches split across folds: {split}")
    check("batches split across folds", split, 0, 0)

    print("\n1. Table 3A, scan columns (test half)")
    from sklearn.ensemble import HistGradientBoostingRegressor
    def gbm(Xd, yd, Xt): return np.clip(np.rint(HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, random_state=0).fit(Xd, yd).predict(Xt)), 0, 9).astype(int)
    X1, X2 = year[:, None], np.c_[year, cert_num]
    def oof(X):
        p = np.zeros(len(y), int)
        for k in range(5): tr, ts = np.flatnonzero(fold != k), np.flatnonzero(fold == k); p[ts] = gbm(X[tr], y[tr], X[ts])
        return p[te]
    rows = {"Always 9": np.full(len(te), 8), "Median grade": np.full(len(te), int(np.median(y[dv]))),
            "Year only (GBM)": gbm(X1[dv], y[dv], X1[te]), "Year + certificate number (GBM)": gbm(X2[dv], y[dv], X2[te]),
            "Year only (GBM, batch folds)": oof(X1), "Year + certificate number (GBM, batch folds)": oof(X2),
            "Main model (base scan ensemble)": predicted_grade(P[te])}
    target = {"Always 9": (0.706, 0.315, 1.343, 0.000, 0.000), "Median grade": (0.706, 0.315, 1.343, 0.000, 0.000),
              "Year only (GBM)": (0.809, 0.352, 0.972, 0.582, 0.038), "Year + certificate number (GBM)": (0.889, 0.412, 0.760, 0.779, 0.461),
              "Year only (GBM, batch folds)": (0.802, 0.349, 0.989, 0.572, 0.022), "Year + certificate number (GBM, batch folds)": (0.847, 0.365, 0.900, 0.674, 0.313),
              "Main model (base scan ensemble)": (0.936, 0.524, 0.566, 0.876, 0.653)}
    for name, p in rows.items():
        m = grade_metrics(y[te], p, era[te]); t = target[name]; print(f"  {name}")
        for lab, val, tv in zip(("+-1", "exact", "MAE", "pooled kappa", "within-era kappa"), (m[1], m[0], m[2], m[3], m[4]), t):
            check(f"    {lab}", val, tv, 0.0015)

    print("\n2. Table 5A, row 1 (scan, base model, test half)")
    p = predicted_grade(P[te]); m = grade_metrics(y[te], p, era[te])
    for lab, val, tv in (("+-1", m[1], 0.936), ("exact", m[0], 0.524), ("MAE", m[2], 0.566), ("within-era kappa", m[4], 0.653)): check(lab, val, tv, 0.0015)
    rng = np.random.default_rng(1601); bt = b[te]; ub = np.unique(bt); idx = {k: np.flatnonzero(bt == k) for k in ub}; BS = []
    for _ in range(A.bootstrap):
        r = np.concatenate([idx[k] for k in rng.choice(ub, len(ub))]); mm = grade_metrics(y[te][r], p[r], era[te][r]); BS.append((mm[1], mm[0], mm[2], mm[4]))
    lo, hi = np.percentile(BS, 2.5, 0), np.percentile(BS, 97.5, 0)
    for j, lab in enumerate(("+-1", "exact", "MAE", "within-era kappa")):
        info(f"{lab}: batch-cluster bootstrap 95% ({A.bootstrap}, {len(ub)} batches)", f"[{lo[j]:.3f}; {hi[j]:.3f}]")
    s = P[te, 8] + P[te, 9]; check("within-era AUC, grades 9-10 vs <=8 (score p9 + p10)", within_era_auc(y[te] >= 8, s, era[te]), 0.865, 0.0015)
    info("note", "0.862 in Table 5C is the photo-fine-tuned scan row (not in this archive); 0.865 is the base model (Section 6.1)")

    print("\n2b. Table 5D, per-era breakdown on open scans (base model, test half)")
    era_tgt = [
        ("1996-2000", 1231, 0.141, 0.861, 0.902, 0.813),
        ("2001-2004",  476, 0.248, 0.840, 0.908, 0.788),
        ("2005-2010",  321, 0.209, 0.866, 0.931, 0.907),
        ("2011-2015",  135, 0.178, 0.804, 0.896, 0.697),
        ("2016-2019",  435, 0.621, 0.721, 0.924, 0.639),
        ("2020-2022",  923, 0.800, 0.632, 0.932, 0.735),
        ("2023-2026", 2152, 0.878, 0.446, 0.970, 0.749),
    ]
    for e_idx, (elab, en, esh, ekap, epm1, eauc) in enumerate(era_tgt):
        me = era[te] == e_idx
        yt_e, pt_e, P_e = y[te][me], p[me], P[te][me]
        m910 = yt_e >= 8
        check(f"  {elab}: n", int(me.sum()), en, 0)
        check(f"  {elab}: 9-10 share", float(np.mean(m910)), esh, 0.0015)
        check(f"  {elab}: quadratic kappa", float(qwk(yt_e, pt_e)), ekap, 0.0015)
        check(f"  {elab}: +-1 accuracy", float(np.mean(np.abs(pt_e - yt_e) <= 1)), epm1, 0.0015)
        check(f"  {elab}: 10 vs 9 AUC (p10 - p9)", float(auc(yt_e[m910] == 9, P_e[m910, 9] - P_e[m910, 8])), eauc, 0.0015)
    m_pre = era[te] < 6
    check("excluding 2023-2026: within-era kappa (n=3,521)", within_era_kappa(y[te][m_pre], p[m_pre], era[te][m_pre]), 0.779, 0.0015)

    print("\n3. Table 6A / 6B, scan columns")
    tgt = {0.10: ((0.905, 2.37), (0.904, 3.07), (0.900, 2.35)), 0.15: ((0.857, 2.08), (0.854, 2.64), (0.850, 2.05)), 0.20: ((0.805, 1.83), (0.809, 2.39), (0.800, 1.82))}
    for a in (0.10, 0.15, 0.20):
        for nm, fn, (tc, tw) in (("RPS-CP", rps_scores, tgt[a][0]), ("shortest contiguous", shortest_scores, tgt[a][1])):
            cov, wid = conformal(fn, P[dv], y[dv], P[te], y[te], a)
            check(f"{1 - a:.2f} {nm}: coverage (dev -> test)", cov.mean(), tc, 0.0015); check(f"{1 - a:.2f} {nm}: mean width", wid.mean(), tw, 0.006)
        C, W, per = [], [], []
        for k in range(5):
            cal, tst = np.flatnonzero(fold != k), np.flatnonzero(fold == k); c, w = conformal(rps_scores, P[cal], y[cal], P[tst], y[tst], a); C.append(c); W.append(w); per.append(c.mean())
        C, W = np.concatenate(C), np.concatenate(W)
        check(f"{1 - a:.2f} RPS-CP batch-disjoint 5-fold cross-conformal: cov", C.mean(), tgt[a][2][0], 0.0015)
        check(f"{1 - a:.2f} RPS-CP batch-disjoint 5-fold cross-conformal: width", W.mean(), tgt[a][2][1], 0.006)
        if a == 0.10:
            check("0.90 fold-wise coverage: min", min(per), 0.885, 0.0015); check("0.90 fold-wise coverage: max", max(per), 0.919, 0.0015)
    # Class-conditional hull RPS-CP at 0.90 (dev -> test and 5-fold batch-disjoint cross-conformal)
    S_dv_rps, S_te_rps = rps_scores(P[dv]), rps_scores(P[te])
    q_cc = np.array([q_level(S_dv_rps[y[dv] == g, g], 0.10) for g in range(10)])
    M_cc = S_te_rps <= q_cc[None, :]
    nc_cc = sum(1 for row in M_cc if row.any() and (np.flatnonzero(row)[-1] - np.flatnonzero(row)[0] + 1 != row.sum()))
    lo_cc = np.where(M_cc.any(1), M_cc.argmax(1), 0); hi_cc = np.where(M_cc.any(1), 9 - M_cc[:, ::-1].argmax(1), 9)
    cov_cc_hull = (y[te] >= lo_cc) & (y[te] <= hi_cc)
    check("0.90 class-cond. hull: coverage (dev -> test)", float(cov_cc_hull.mean()), 0.903, 0.0015)
    check("0.90 class-cond. hull: mean width", float((hi_cc - lo_cc + 1).mean()), 3.15, 0.006)
    check("0.90 class-cond.: non-contiguous test scans", nc_cc, 223, 0)
    for gnm, glo, ghi, gcov in (("1-4", 0, 3, 0.936), ("5-8", 4, 7, 0.903), ("9", 8, 8, 0.900), ("10", 9, 9, 0.901)):
        gm = (y[te] >= glo) & (y[te] <= ghi)
        check(f"0.90 class-cond. hull: group {gnm} coverage", float(cov_cc_hull[gm].mean()), gcov, 0.0015)
    C_cc5, W_cc5, nc5 = [], [], 0
    for k in range(5):
        cal, tst = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        Sc, St = rps_scores(P[cal]), rps_scores(P[tst])
        qc5 = np.array([q_level(Sc[y[cal] == g, g], 0.10) for g in range(10)])
        M5 = St <= qc5[None, :]
        nc5 += sum(1 for row in M5 if row.any() and (np.flatnonzero(row)[-1] - np.flatnonzero(row)[0] + 1 != row.sum()))
        l5 = np.where(M5.any(1), M5.argmax(1), 0); h5 = np.where(M5.any(1), 9 - M5[:, ::-1].argmax(1), 9)
        C_cc5.append((y[tst] >= l5) & (y[tst] <= h5)); W_cc5.append(h5 - l5 + 1)
    check("0.90 class-cond. hull 5-fold cross-conformal: coverage", float(np.concatenate(C_cc5).mean()), 0.900, 0.0015)
    check("0.90 class-cond. hull 5-fold cross-conformal: width", float(np.concatenate(W_cc5).mean()), 2.96, 0.006)
    check("0.90 class-cond. 5-fold: non-contiguous share", nc5 / len(y), 0.020, 0.0015)
    # Image-free conformal intervals at 0.90
    prior = np.bincount(y[dv], minlength=10) / len(dv)
    cov_pr, wid_pr = conformal(rps_scores, np.tile(prior, (len(dv), 1)), y[dv], np.tile(prior, (len(te), 1)), y[te], 0.10)
    check("0.90 grade dist. only (no image): coverage", float(cov_pr.mean()), 0.906, 0.0015)
    check("0.90 grade dist. only (no image): width", float(wid_pr.mean()), 5.00, 0.006)
    from sklearn.ensemble import HistGradientBoostingClassifier
    P_meta = np.zeros((len(y), 10))
    for k in range(5):
        tr, ts = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        P_meta[ts] = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0).fit(X2[tr], y[tr]).predict_proba(X2[ts])
    cov_mt, wid_mt = conformal(rps_scores, P_meta[dv], y[dv], P_meta[te], y[te], 0.10)
    check("0.90 year + cert (batch folds, no image): coverage", float(cov_mt.mean()), 0.905, 0.0015)
    check("0.90 year + cert (batch folds, no image): width", float(wid_mt.mean()), 3.56, 0.01)
    # half-wise batch-disjoint check: calibrate on development cards of four folds, test on test cards of the fifth
    for a, tc in ((0.10, 0.906), (0.15, 0.857), (0.20, 0.804)):
        C = [conformal(rps_scores, P[(fold != k) & dev], y[(fold != k) & dev], P[(fold == k) & ~dev], y[(fold == k) & ~dev], a)[0] for k in range(5)]
        check(f"{1 - a:.2f} RPS-CP batch-disjoint dev -> test: coverage", np.concatenate(C).mean(), tc, 0.0015)
    t, flag = false10(P[dv], y[dv], P[te]); yt = y[te]
    print("  false grade-10 rule, eta = 2% (development -> test)")
    check("    threshold P(10)", t, 0.877, 0.0015); check("    false-10 rate", flag[yt != 9].mean(), 0.020, 0.0015)
    check("    share of true 10s caught", flag[yt == 9].mean(), 0.174, 0.0015); check("    precision", (yt[flag] == 9).mean(), 0.759, 0.0015)
    check("    flagged", flag.sum(), 344, 0); check("    true 10s", (yt == 9).sum(), 1496, 0)
    print("  false grade-10 rule, batch-disjoint (calibrate on four folds, flag the fifth; 11,380)")
    fp = n0 = f9 = n9 = tp = n10 = 0; th, rates = [], []
    for k in range(5):
        cal, tst = np.flatnonzero(fold != k), np.flatnonzero(fold == k); t, f = false10(P[cal], y[cal], P[tst]); yk = y[tst]; th.append(t)
        fp += f[yk != 9].sum(); n0 += (yk != 9).sum(); f9 += f[yk == 8].sum(); n9 += (yk == 8).sum(); tp += f[yk == 9].sum(); n10 += (yk == 9).sum(); rates.append(f[yk != 9].mean())
    check("    threshold min", min(th), 0.870, 0.0015); check("    threshold max", max(th), 0.881, 0.0015)
    check("    false-10 rate", fp / n0, 0.0210, 0.00015); check("    false-10 rate among grade-9 cards", f9 / n9, 0.0440, 0.00015)
    check("    recall of true 10s", tp / n10, 0.170, 0.0015)
    check("    fold-wise false-10 rate: min", min(rates), 0.0102, 0.00015); check("    fold-wise false-10 rate: max", max(rates), 0.0353, 0.00015)
    C = [false10(P[(fold != k) & dev], y[(fold != k) & dev], P[(fold == k) & ~dev]) for k in range(5)]
    yy = np.concatenate([y[(fold == k) & ~dev] for k in range(5)]); ff = np.concatenate([c[1] for c in C])
    print("  false grade-10 rule, batch-disjoint dev -> test")
    check("    false-10 rate", ff[yy != 9].mean(), 0.021, 0.0015); check("    share of true 10s caught", ff[yy == 9].mean(), 0.172, 0.0015)

    print("\n4. Supplementary diagnostics & 200-card PSA registry audit")
    p_med = np.argmax(np.cumsum(P[te], 1) >= 0.5, 1); p_mode = np.argmax(P[te], 1)
    check("decision rule: exact acc (median)", float(np.mean(p_med == yt)), 0.515, 0.0015)
    check("decision rule: exact acc (argmax)", float(np.mean(p_mode == yt)), 0.435, 0.0015)
    bins = np.linspace(0, 1, 11)
    def ece_10(conf, hit):
        tot = 0.0
        for lo_b, hi_b in zip(bins[:-1], bins[1:]):
            m = (conf > lo_b) & (conf <= hi_b)
            if m.any():
                tot += m.mean() * abs(hit[m].mean() - conf[m].mean())
        return float(tot)
    check("top-class ECE (scans test half)", ece_10(P[te].max(1), (p_mode == yt).astype(float)), 0.201, 0.002)
    check("binary p10 ECE (scans test half)", ece_10(P[te, 9], (yt == 9).astype(float)), 0.158, 0.002)
    order_c = np.argsort(cert_num); cut = int(0.8 * len(cert_num)); tr_f, te_f = order_c[:cut], order_c[cut:]
    pf = gbm(X2[tr_f], y[tr_f], X2[te_f])
    check("forward 80/20 cert block: meta within-era kappa", within_era_kappa(y[te_f], pf, era[te_f]), 0.037, 0.002)
    check("forward 80/20 cert block: meta +-1", float(np.mean(np.abs(pf - y[te_f]) <= 1)), 0.815, 0.002)
    check("forward 80/20 cert block: always-9 +-1", float(np.mean(np.abs(8 - y[te_f]) <= 1)), 0.880, 0.002)
    check("2nd-stage combined (probs + meta): within-era kappa", within_era_kappa(yt, oof(np.c_[P, X2]), era[te]), 0.627, 0.003)
    check("2nd-stage image probs only: within-era kappa", within_era_kappa(yt, oof(P), era[te]), 0.617, 0.003)
    audit_path = os.path.join(os.path.dirname(os.path.abspath(A.csv)), "psa_cert_audit_200.csv")
    if os.path.exists(audit_path):
        with open(audit_path, newline="", encoding="utf-8") as f:
            aud = list(csv.DictReader(f))
        rng200 = np.random.default_rng(1601)
        idx200 = rng200.choice(len(D["cert"]), size=200, replace=False)
        exp_certs = [D["cert"][int(i)] for i in idx200]
        check("PSA audit: rows", len(aud), 200, 0)
        check("PSA audit: exact seed-1601 sample match", int([r["certificate_number"] for r in aud] == exp_certs), 1, 0)
        check("PSA audit: active OK records", sum(r["status"] == "OK" for r in aud), 200, 0)
        check("PSA audit: exact grade matches", sum(r["grade_match"] == "1" and r["psa_grade_num"] == r["dataset_grade"] for r in aud), 200, 0)
        check("PSA audit: exact card-year matches", sum(r["psa_year"] == r["release_year"] for r in aud), 200, 0)
        check("PSA audit: 95% Clopper-Pearson lower bound", 0.025 ** (1.0 / 200.0), 0.9817, 0.0005)
    else:
        info("PSA audit", "psa_cert_audit_200.csv not found next to CSV (skipped)")

    print(f"\n{TOTAL['pass']} checks passed, {TOTAL['fail']} failed.")
    sys.exit(1 if TOTAL["fail"] else 0)


if __name__ == "__main__":
    main()
