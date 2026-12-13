# Replication archive: ordinal condition grades from images

This archive accompanies the paper on image-based measurement of ordinal condition grades. It contains exactly the
material promised in the paper's Data availability statement:

1. `industrial/`: the complete scripts for the three public industrial benchmarks (ELPV, KolektorSDD2, MVTec AD 2).
2. `scan_verification/`: the out-of-fold predictions of the base scan ensemble for the open card scan set, the
   200-card PSA certificate registry audit table (`psa_cert_audit_200.csv`), and the script that recomputes the
   scan-side baselines, per-era metrics, conformal results, and diagnostics of the paper from them.

**Not included, by design.** Third-party images (Labs A–E and marketplace listings), trained weights, and the
card-domain training and inference code are not released. Scan rows that rest on auxiliary columns (photo-fine-tuned
scan rows, photograph-matched reweighting, transferred centering fusion, card-design prior) and image-level experiments
(split-protocol inflation, synthetic centering shifts, simulated re-captures) are outside this archive. The archive
allows the reported scan results to be verified from the predictions; it does not allow retraining from raw scans.

## Public data sets

| Data set | Official source |
| --- | --- |
| ELPV (solar-cell electroluminescence) | https://github.com/zae-bayern/elpv-dataset |
| KolektorSDD2 (metal surface defects) | https://www.vicos.si/resources/kolektorsdd2/ |
| MVTec AD 2 (same scenes under several lighting conditions) | https://www.mvtec.com/company/research/datasets/mvtec-ad-2 |
| Open card scans (Hugging Face set; 200/200 audited against PSA registry) | https://huggingface.co/datasets/jyesr/pokemon-tcg-grading |

Each data set is subject to its own license; download it from the official source.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## 1. Scan verification (no images, no GPU)

`scan_verification/psa_open_scans_oof.csv` has one row per scan (11,380 rows: 5,707 development, 5,673 test) and the
columns

```
certificate_number,psa_grade,release_year,release_era,batch_fold,is_dev_half,p1,p2,p3,p4,p5,p6,p7,p8,p9,p10
```

- `release_year`: catalog-matched release year; `release_era`: 0–6 for 1996–2000, 2001–2004, 2005–2010, 2011–2015,
  2016–2019, 2020–2022, 2023–2026.
- `batch_fold`: submission-batch fold (0–4). A submission batch is a block of sorted certificate numbers separated from
  the next by a gap larger than 1,000; folds keep every batch whole.
- `is_dev_half`: 1 if the MD5 digest of the certificate-number string is even (development half), else 0 (test half):
  `int(hashlib.md5(cert.encode()).hexdigest(), 16) % 2 == 0`.
- `p1..p10`: 10-grade out-of-fold probability vector of the base scan ensemble (ConvNeXt V2-Nano with Halley covariance
  pooling, three seeds averaged); every prediction comes from the fold model that did not see the card's batch.

```bash
python3 scan_verification/verify_scan_tables.py
```

The script reads only the CSVs and prints every recomputed value next to the value in the paper (PASS / FAIL):
data integrity (row counts, probability sums, the hash rule for all 11,380 cards, batches nested in folds); the
image-free baselines and the main model of the leakage table (block A, scan columns); the base-model row of the main
results table with batch-cluster bootstrap intervals, the within-era AUC for grades 9–10 against 8 and below, and the
per-era breakdown (Table 5D, including within-era kappa excluding 2023–2026); the conformal sets (ranked-probability,
shortest contiguous, class-conditional hull, and image-free baselines) at 80/85/90%, the 5-fold batch-disjoint
cross-conformal check, and the false grade-10 rule with η = 2%; the Supplementary diagnostics (decision rules,
calibration ECE, forward 80/20 certificate block, second-stage combined regressor); and the 200-card PSA certificate
registry audit (`psa_cert_audit_200.csv`). Runtime about one minute on a laptop.

## 2. Industrial benchmarks

All scripts take the data location as `--data-dir` and print their options with `--help`.

| Script | What it does |
| --- | --- |
| `industrial/common.py` | Data loaders (ELPV approximate-module folds, KolektorSDD2), three-channel log input `ln(I+2)` (minus global median, minus Gaussian blurs σ = 16 and 4, robust scale, clipped to ±3) plus `log_local` (channel 0 zeroed, isolating Proposition 1(iii)), Halley matrix square root, exposure gains and spatial light fields. |
| `industrial/train_supervised.py` | ConvNeXt V2-Nano with GAP or Halley covariance pooling, `raw`, `log`, or `log_local` input; scores the test images after every epoch, under common exposure gains (×0.5, ×0.7, ×1.4, ×2) and under spatial light fields (gradient, vignette, shadow, saturating spot). |
| `industrial/evaluate_supervised.py` | ELPV quadratic-weighted kappa, accuracy, AUC and RPS conformal coverage; KolektorSDD2 AP and AUROC; paired bootstrap comparisons; exposure and spatial-light changes. |
| `industrial/patchcore_mvtec_ad2.py` | WideResNet50 PatchCore on MVTec AD 2 with raw RGB and log-luminance inputs; image AUROC, pixel AUROC, AU-PRO at FPR 0.05 for six lighting conditions; paired bootstrap. |
| `industrial/photometric_error_budget.py` | Relative high-pass residual between real lighting pairs of MVTec AD 2 for raw intensity, `ln(I+ε)`, scaled asinh and `I/median(I)`, with the pure-gain prediction and the rules K1–K3. |

Supervised runs (six configurations × three seeds per data set, including `log_local` with channel 0 zeroed):

```bash
cd industrial
for ds in elpv ksdd2; do
  dir=/path/to/$ds    # ELPV: cloned elpv-dataset repository; KolektorSDD2: folder with train/ and test/
  for input in raw log log_local; do for pool in gap halley; do for seed in 0 1 2; do
    python3 train_supervised.py --dataset $ds --data-dir $dir --input $input --pooling $pool --seed $seed --out-dir runs
  done; done; done
done
python3 evaluate_supervised.py --runs-dir runs
```

PatchCore and the error budget:

```bash
python3 patchcore_mvtec_ad2.py --data-dir /path/to/mvtec_ad_2 --categories vial,wallplugs,can,sheet_metal
python3 photometric_error_budget.py --smoke                      # synthetic self-test, reads no files
python3 photometric_error_budget.py --data-dir /path/to/mvtec_ad_2 --out budget.json
```

GPU training of one supervised configuration takes minutes per fold on a recent GPU; PatchCore and the error budget run
on a CPU or a laptop GPU.

## License

Code: MIT (see `LICENSE`). The CSV contains model outputs and metadata derived from the public PSA scan set; the scans
themselves are not redistributed.
