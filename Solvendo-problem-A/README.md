# Problem A — The Reconciler

Matches company records across `register_a.csv` and `register_b.csv` (~50,000 rows each) using deterministic normalization, multi-pass candidate blocking, a 43-feature LightGBM classifier, and symmetric soft 1-to-1 decoding.

For offline Linux setup and copy-paste run commands, see [SETUP.md](SETUP.md).

## Quick Start
```bash
./run.sh register_a.csv register_b.csv matches.csv
```
Verified offline on Ubuntu 24.04 (`x86_64`, Python 3.12, single CPU core via `taskset -c 0`):
- Cold-start runtime: `20.53s` (`guard_triggered: null`, well under the `70s` guard)
- Output: `30,501` unique matched pairs (passes `solvendo-problem-a/check_format.py`)

## Evaluation Summary (`claims.json` / `artifacts/model_meta.json`)
Measured via 5-fold connected-component nested cross-validation across all `2,500` labeled A records (`1,649` truth pairs in `sample_key.csv`, counting all `97` blocking misses as misses) with zero label leakage across folds:
- **Precision:** `0.9916` (`1541 / 1554`, `13` false positives)
- **Recall:** `0.9345` (`11` model misses, `97` blocking misses)
- **F1:** `0.9622` (fold range `0.9596`–`0.9685`; `ROC AUC = 0.99997`, `PR AUC = 0.99883`)
- **Expected F1 on unseen files:** `0.95`–`0.96`
- **Model:** `193`-tree LightGBM (`lr = 0.07`), interior grid thresholds `t = 0.25`, `c = 0.6`, `g = 0.2`

## Pipeline Overview
1. **Normalize (`src/normalize.py`):** Data-driven corpus learners (`VocabularyLearner`, `JoinedSuffixLearner`) and field normalizers for company names, legal suffixes, addresses, cities, dates, and jurisdictions.
2. **Block (`src/blocking.py`):** Exact normalized keys, character 3-gram TF-IDF top-`20`, and address blocks merged by `CandidateMerger` with per-record caps (`max_cand_per_a = 45`, `max_cand_per_b = 60`).
3. **Features (`src/features.py`):** Builds 43 pairwise, token-IDF, typo-aware token similarity, field compatibility, blocking-meta, and 50k context ranking features via `PairFeatureBuilder` and `RecordFeatureCache`.
4. **Score & Decode (`src/pipeline.py`, `src/decode.py`):** Scores candidates with `artifacts/reconciler_lgb.txt` on 1 thread, applies `SoftOneToOneDecoder` (primary `t = 0.25`, secondary `c = 0.6`, margin `g = 0.2`, blank-name `addr_and_date`, date-conflict `dc_exact_name_p = 0.95`), and enforces a `70s` exact-fallback guard.

## Process

<img width="1376" height="768" alt="reconciler_pipeline_flowchart_1796560350648" src="https://github.com/user-attachments/assets/228de4a9-48ae-4b0f-b432-1bb8d620615f" />


## Repository Layout
```text
.
├── matches.csv                 # Output predictions (no header: a_record_id,b_record_id)
├── run.sh                      # 1-core offline entrypoint
├── SETUP.md                    # Offline Linux install & run guide
├── README.md                   # This file
├── requirements.txt            # Pinned runtime dependencies
├── claims.json                 # Expected metrics and validation method
├── wheels/                     # Offline Linux x86_64 cp312 wheels (12 packages)
├── artifacts/
│   ├── reconciler_lgb.txt      # Trained 193-tree LightGBM booster
│   └── model_meta.json         # Thresholds, feature order, CV & calibration metrics
└── src/
    ├── config.py               # Configs, bitmasks, SingleCoreGuard, root & CSV helpers
    ├── normalize.py            # Corpus learners and record normalizers
    ├── blocking.py             # Multi-pass candidate blocking
    ├── features.py             # 43-feature builder
    ├── decode.py               # Symmetric soft 1-to-1 decoder
    ├── pipeline.py             # End-to-end ReconcilerPipeline
    ├── predict.py              # CLI inference script called by run.sh
    ├── train.py                # Reproducible 5-fold nested-CV training script
    ├── build_modules.ipynb     # Notebook that generates & verifies src/*.py
    └── ml-prob.ipynb           # Reference exploration notebook
```
