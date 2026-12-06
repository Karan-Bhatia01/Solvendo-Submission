from __future__ import annotations

import sys
import time
from pathlib import Path

_T_PROC_START = time.perf_counter()
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import SingleCoreGuard, read_register_csv, resolve_project_root

SingleCoreGuard.apply()

import json
import lightgbm as lgb
import polars as pl
from src.pipeline import ReconcilerPipeline

assert pl.thread_pool_size() == 1, f"Polars threads={pl.thread_pool_size()}"


def run_predict(
    a_csv: Path,
    b_csv: Path,
    out_csv: Path,
    artifacts_dir: Path | None = None,
    time_limit_s: float = 70.0,
) -> dict:
    root = resolve_project_root()
    art = artifacts_dir or (root / "artifacts")
    meta = json.loads((art / "model_meta.json").read_text(encoding="utf-8"))
    booster = lgb.Booster(model_file=str(art / "reconciler_lgb.txt"))
    df_a = read_register_csv(a_csv)
    df_b = read_register_csv(b_csv)

    pipe = ReconcilerPipeline(
        enable_os_fix=bool(meta.get("enable_os_fix", True)),
        enable_joined_suffix=bool(meta.get("enable_joined_suffix", True)),
        rules=meta.get("rules"),
    )
    res = pipe.infer(df_a, df_b, booster, meta, time_limit_s=time_limit_s, t_start=_T_PROC_START)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    res["matches"].write_csv(out_csv, include_header=False)
    n_valid = ReconcilerPipeline.validate_csv_format(out_csv)
    wall_s = time.perf_counter() - _T_PROC_START
    return {
        "n_matches": int(n_valid),
        "guard_triggered": res["guard_triggered"],
        "timings": {k: round(v, 3) for k, v in res["timings"].items()},
        "cold_total_s": round(wall_s, 3),
    }


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 3:
        print("Usage: python -m src.predict <register_a.csv> <register_b.csv> <matches.csv>")
        return 2
    summary = run_predict(Path(args[0]), Path(args[1]), Path(args[2]))
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
