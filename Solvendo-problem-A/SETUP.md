# Setup Guide — Problem A (The Reconciler)

## Requirements
- **OS:** Linux `x86_64` (offline; `wheels/` is already bundled)
- **Python:** `3.12` (wheels in `wheels/` target `cp312`; tested on `3.12.7`)
- **System library:** OpenMP (`libgomp.so.1`) required by LightGBM

## 1. Install System Dependencies (Only if Missing)
Ubuntu / Debian:
```bash
sudo apt-get update && sudo apt-get install -y libgomp1 python3.12-venv
```

RHEL / CentOS / Fedora:
```bash
sudo dnf install -y libgomp
```

## 2. Offline Install (Run from Project Root)
```bash
python3.12 -m venv .venv
./.venv/bin/pip install --no-index --find-links wheels -r requirements.txt
chmod +x run.sh
```
*(If `python3 --version` is already `3.12.x`, `python3 -m venv .venv` works as well. `run.sh` automatically picks `.venv/bin/python`.)*

## 3. Run Inference
Run on any `register_a.csv` and `register_b.csv` (works from the project root or any working directory):
```bash
./run.sh register_a.csv register_b.csv matches.csv
```

Or test using the bundled files and verify the output format:
```bash
./run.sh solvendo-problem-a/register_a.csv solvendo-problem-a/register_b.csv matches.csv
./.venv/bin/python solvendo-problem-a/check_format.py matches.csv
```

## 4. Runtime Behavior
- Locks execution to 1 CPU core (`taskset -c 0` when available) and sets `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `POLARS_MAX_THREADS=1`.
- Uses only saved artifacts (`artifacts/reconciler_lgb.txt` and `artifacts/model_meta.json`) — no network calls, no `pip`, no `sample_key.csv`, and no training during inference.
- Prints a JSON summary on completion; check `"guard_triggered": null` to confirm full ML scoring ran without hitting the `70s` time guard.

## 5. Optional: Retrain or Rebuild `wheels/`
Retrain using the bundled `solvendo-problem-a/` data (offline):
```bash
./.venv/bin/python src/train.py
```

Rebuild `wheels/` on an online machine if `requirements.txt` changes:
```bash
pip download -r requirements.txt -d wheels/ --only-binary=:all: --platform manylinux2014_x86_64 --platform manylinux_2_27_x86_64 --platform manylinux_2_28_x86_64 --python-version 3.12
```
