from __future__ import annotations

from typing import TYPE_CHECKING
import numpy as np
import polars as pl

from src.config import BIT_EXACT_ALL

if TYPE_CHECKING:
    from src.train import EndToEndEvaluator


class SoftOneToOneDecoder:
    """Symmetric soft 1-to-1 decoding with blank-name, date-conflict, and exact fallback rules."""

    @staticmethod
    def _side_keep_mask(group_ids: np.ndarray, probs: np.ndarray, t: float, c: float, g: float) -> np.ndarray:
        if group_ids.size == 0:
            return np.zeros(0, dtype=bool)
        order = np.lexsort((-probs, group_ids))
        gs = group_ids[order]
        ps = probs[order]
        is_top = np.empty(gs.size, dtype=bool)
        is_top[0] = True
        is_top[1:] = gs[1:] != gs[:-1]
        starts = np.flatnonzero(is_top)
        p_best = ps[starts][np.searchsorted(starts, np.arange(gs.size), side="right") - 1]
        keep_s = (is_top & (ps >= t)) | ((~is_top) & (ps >= c) & ((p_best - ps) <= g))
        keep = np.zeros(gs.size, dtype=bool)
        keep[order] = keep_s
        return keep

    @classmethod
    def decode_mask(
        cls,
        a_idx: np.ndarray,
        b_idx: np.ndarray,
        probs: np.ndarray,
        t: float,
        c: float,
        g: float,
    ) -> np.ndarray:
        keep_a = cls._side_keep_mask(a_idx, probs, t, c, g)
        idx_a = np.flatnonzero(keep_a)
        if idx_a.size == 0:
            return keep_a
        keep_b = cls._side_keep_mask(b_idx[idx_a], probs[idx_a], t, c, g)
        out = np.zeros(probs.size, dtype=bool)
        out[idx_a[keep_b]] = True
        return out

    @classmethod
    def decode_with_rules(
        cls,
        feat_df: pl.DataFrame,
        probs: np.ndarray,
        t: float,
        c: float,
        g: float,
        rules: dict | None = None,
    ) -> np.ndarray:
        rules = rules or {}
        mask = cls.decode_mask(
            feat_df["a_idx"].to_numpy(),
            feat_df["b_idx"].to_numpy(),
            probs,
            t,
            c,
            g,
        )
        nr = feat_df["name_ratio"].to_numpy()
        is_blank = np.isnan(nr)

        blank_mode = rules.get("blank_mode", "addr_and_date")
        if blank_mode == "addr_and_date":
            ok_blank = (feat_df["addr_exact_eq"].to_numpy() == 1.0) & (feat_df["date_state"].to_numpy() >= 1.0)
            mask &= (~is_blank) | ok_blank
        elif blank_mode == "flat_0.90":
            compat = (feat_df["city_state"].to_numpy() >= 1.0) | (feat_df["date_state"].to_numpy() >= 1.0)
            mask &= (~is_blank) | (compat & (probs >= 0.90))

        if rules.get("reject_date_conflict", True):
            is_dc = feat_df["date_state"].to_numpy() == 0.0
            exact_nm = feat_df["exact_name_core_eq"].to_numpy() == 1.0
            dc_p = float(rules.get("dc_exact_name_p", 0.95))
            mask &= (~is_dc) | (exact_nm & (probs >= dc_p))

        return mask

    @classmethod
    def exact_fallback_matches(cls, df: pl.DataFrame) -> pl.DataFrame:
        sub = df.filter((pl.col("block_mask") & BIT_EXACT_ALL) > 0)
        if sub.height == 0:
            return pl.DataFrame(schema={"a_record_id": pl.Utf8, "b_record_id": pl.Utf8})
        scores = sub["block_score"].to_numpy().astype(np.float32) if "block_score" in sub.columns else np.full(sub.height, 10.0, dtype=np.float32)
        keep = cls.decode_mask(sub["a_idx"].to_numpy(), sub["b_idx"].to_numpy(), scores, t=10.0, c=10.0, g=0.20)
        return sub.filter(pl.Series(keep)).select("a_record_id", "b_record_id").unique().sort("a_record_id", "b_record_id")

    @classmethod
    def search_best_center(
        cls,
        feat_df: pl.DataFrame,
        probs: np.ndarray,
        ev_e2e: "EndToEndEvaluator",
        n_truth: int,
        t_grid: tuple[float, ...],
        c_grid: tuple[float, ...],
        g_grid: tuple[float, ...],
        rules: dict | None = None,
    ) -> dict:
        a_idx = feat_df["a_idx"].to_numpy()
        b_idx = feat_df["b_idx"].to_numpy()
        best_f1 = -1.0
        tied = []
        for t in t_grid:
            for c in c_grid:
                if c < t:
                    continue
                for g in g_grid:
                    mask = cls.decode_with_rules(feat_df, probs, t, c, g, rules=rules)
                    m = ev_e2e.score_mask(a_idx, b_idx, mask, n_truth)
                    if m["f1"] > best_f1 + 1e-12:
                        best_f1 = m["f1"]
                        tied = [{"t": t, "c": c, "g": g, **m}]
                    elif abs(m["f1"] - best_f1) <= 1e-12:
                        tied.append({"t": t, "c": c, "g": g, **m})
        tied_t = sorted({r["t"] for r in tied})
        tied_c = sorted({r["c"] for r in tied})
        tied_g = sorted({r["g"] for r in tied})
        med_t = float(np.median(tied_t))
        med_c = float(np.median(tied_c))
        med_g = float(np.median(tied_g))
        mid = min(
            tied,
            key=lambda r: (round(abs(r["t"] - med_t) + abs(r["c"] - med_c) + abs(r["g"] - med_g), 9), -r["c"], -r["t"], r["g"]),
        )
        mid["tied_t"] = tied_t
        mid["tied_c"] = tied_c
        mid["tied_g"] = tied_g
        return mid
