from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import polars as pl

BIT_EXACT_CORE = 1
BIT_EXACT_NOSPACE = 2
BIT_EXACT_SORTED = 4
BIT_NGRAM = 8
BIT_RARE_TOKEN = 16
BIT_PREFIX5 = 32
BIT_ADDR_BLANK = 64
BIT_ADDR_ALL = 128
BIT_EXACT_ALL = BIT_EXACT_CORE | BIT_EXACT_NOSPACE | BIT_EXACT_SORTED

THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "POLARS_MAX_THREADS",
)


class SingleCoreGuard:
    """Pins single-thread env vars and CPU core 0 affinity before heavy imports."""

    @staticmethod
    def apply() -> str:
        for key in THREAD_ENV_VARS:
            os.environ[key] = "1"
        if os.name == "nt":
            try:
                handle = ctypes.windll.kernel32.GetCurrentProcess()
                ctypes.windll.kernel32.SetProcessAffinityMask(handle, 1)
                return "windows_core0_single_thread"
            except Exception:
                return "windows_env_single_thread"
        if hasattr(os, "sched_setaffinity"):
            try:
                os.sched_setaffinity(0, {0})
                return "linux_core0_single_thread"
            except Exception:
                return "linux_env_single_thread"
        return "env_single_thread"


@dataclass
class CleanConfig:
    """Configuration for text, city, date, and jurisdiction normalization."""

    missing_tokens: tuple[str, ...] = ("", "nan", "null", "n/a", "none", "-")
    min_year: int = 1800
    max_year: int = 2026
    min_city_freq: int = 3
    street_noise_words: frozenset[str] = frozenset({
        "road", "rd", "street", "st", "avenue", "ave", "lane", "ln",
        "estate", "park", "centre", "center", "tower", "chambers",
        "house", "compound", "phase", "zone", "industrial", "trade",
        "commerce", "business", "export", "promotion",
    })


@dataclass
class BlockingConfig:
    """Data-driven blocking configuration (caps scale with register size)."""

    exact_max_df_share: float = 0.0005
    exact_min_df_floor: int = 5
    ngram_range: tuple[int, int] = (3, 3)
    ngram_k_values: tuple[int, ...] = (10, 20, 40)
    ngram_default_k: int = 20
    ngram_max_df: float = 1.0
    ngram_min_score: float = 0.15
    ngram_chunk_size: int = 1024
    rare_token_max_share: float = 0.008
    rare_min_df_floor: int = 20
    rare_top_k: int = 15
    prefix_len: int = 5
    prefix_max_df_share: float = 0.001
    prefix_min_df_floor: int = 20
    addr_max_df_share: float = 0.0005
    addr_min_df_floor: int = 10
    addr_min_renamed_hits: int = 3
    addr_max_extra_cands_per_a: float = 4.0
    target_avg_cands_per_a: float = 30.0
    max_cand_per_a: int = 45
    max_cand_per_b: int = 60
    renamed_fuzz_cutoff: float = 55.0

    @staticmethod
    def share_cap(share: float, n_rows: int, floor: int) -> int:
        return max(floor, int(round(share * n_rows)))


@dataclass
class TrainConfig:
    """LightGBM training, connected-group CV, and decoding grid configuration."""

    seed: int = 42
    n_splits: int = 5
    inner_val_frac: float = 0.15
    lgb_rounds: int = 1500
    lgb_early_stop: int = 50
    lgb_lr: float = 0.07
    lgb_leaves: int = 23
    lgb_min_child: int = 20
    lgb_subsample: float = 0.8
    lgb_colsample: float = 0.8
    lgb_l2: float = 2.0
    t_grid: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40)
    c_grid: tuple[float, ...] = (0.45, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95)
    g_grid: tuple[float, ...] = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60)


def resolve_project_root(start: Path | None = None) -> Path:
    if start is not None:
        base = start.resolve()
        for candidate in (base, base.parent):
            if (candidate / "solvendo-problem-a").exists() or (candidate / "artifacts").exists():
                return candidate
        return base
    pkg_root = Path(__file__).resolve().parent.parent
    if (pkg_root / "artifacts").exists() or (pkg_root / "solvendo-problem-a").exists():
        return pkg_root
    base = Path.cwd().resolve()
    for candidate in (base, base.parent):
        if (candidate / "solvendo-problem-a").exists() or (candidate / "artifacts").exists():
            return candidate
    return base


def read_register_csv(path: Path) -> "pl.DataFrame":
    import polars as pl

    df = pl.read_csv(path, infer_schema_length=0, encoding="utf8-lossy")
    return df.with_columns(pl.all().fill_null("").str.strip_chars())
