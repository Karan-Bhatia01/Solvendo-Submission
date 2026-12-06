from __future__ import annotations

import re
import time
from pathlib import Path
import lightgbm as lgb
import numpy as np
import polars as pl

from src.blocking import (
    AddressBlock,
    CandidateMerger,
    CharNgramTFIDFBlock,
    ExactKeysBlock,
)
from src.config import BlockingConfig, CleanConfig
from src.decode import SoftOneToOneDecoder
from src.features import RecordFeatureCache, build_features
from src.normalize import JoinedSuffixLearner, RecordNormalizer, VocabularyLearner

_A_ID_RE = re.compile(r"^A\d{6}$")
_B_ID_RE = re.compile(r"^B\d{6}$")


class ReconcilerPipeline:
    """End-to-end OOP pipeline for sorting, normalization, blocking, features, scoring, and decoding."""

    def __init__(
        self,
        clean_cfg: CleanConfig | None = None,
        blk_cfg: BlockingConfig | None = None,
        enable_os_fix: bool = True,
        enable_joined_suffix: bool = True,
        rules: dict | None = None,
    ) -> None:
        self.clean_cfg = clean_cfg or CleanConfig()
        self.blk_cfg = blk_cfg or BlockingConfig()
        self.enable_os_fix = enable_os_fix
        self.enable_joined_suffix = enable_joined_suffix
        self.rules = rules or {"blank_mode": "addr_and_date", "reject_date_conflict": True, "dc_exact_name_p": 0.95}

    @staticmethod
    def validate_csv_format(csv_path: Path) -> int:
        seen: set[tuple[str, str]] = set()
        with csv_path.open("r", encoding="utf-8") as f:
            for line in f:
                raw = line.rstrip("\r\n")
                if not raw:
                    continue
                parts = raw.split(",")
                assert len(parts) == 2, f"Expected 2 columns, got {parts}"
                aid, bid = parts
                assert _A_ID_RE.match(aid) and _B_ID_RE.match(bid), f"Invalid IDs: {(aid, bid)}"
                assert (aid, bid) not in seen, f"Duplicate pair: {(aid, bid)}"
                seen.add((aid, bid))
        return len(seen)

    def normalize_and_block(
        self,
        df_a_raw: pl.DataFrame,
        df_b_raw: pl.DataFrame,
        use_addr_all: bool = True,
        time_limit_s: float = 70.0,
        t_start: float | None = None,
    ) -> dict:
        t0_wall = t_start if t_start is not None else time.perf_counter()

        t0 = time.perf_counter()
        df_a_s = df_a_raw.sort("record_id")
        df_b_s = df_b_raw.sort("record_id")
        vocab = VocabularyLearner(self.clean_cfg).fit(df_a_s, df_b_s)
        jmap = JoinedSuffixLearner.fit(df_a_s, df_b_s) if self.enable_joined_suffix else {}
        normer = RecordNormalizer(
            self.clean_cfg,
            vocab,
            enable_os_fix=self.enable_os_fix,
            joined_suffix_map=jmap,
        )
        df_an, _ = normer.transform(df_a_s, slash_convention=vocab.slash_conv_a)
        df_bn, _ = normer.transform(df_b_s, slash_convention=vocab.slash_conv_b)
        t_norm = time.perf_counter() - t0

        t0 = time.perf_counter()
        batches = [
            ExactKeysBlock(self.blk_cfg).run(df_an, df_bn),
            CharNgramTFIDFBlock(self.blk_cfg).run_top_k(df_an, df_bn, k=self.blk_cfg.ngram_default_k),
            AddressBlock(self.blk_cfg).run(df_an, df_bn, blank_only=True),
        ]
        if use_addr_all and (time.perf_counter() - t0_wall) <= time_limit_s:
            batches.append(AddressBlock(self.blk_cfg).run(df_an, df_bn, blank_only=False))
        _, cand_df = CandidateMerger(self.blk_cfg).build_candidates(batches, df_an, df_bn)
        cand_df = cand_df.with_columns(
            df_an["record_id"].gather(cand_df["a_idx"]).alias("a_record_id"),
            df_bn["record_id"].gather(cand_df["b_idx"]).alias("b_record_id"),
        )
        t_blk = time.perf_counter() - t0
        return {
            "df_a_norm": df_an,
            "df_b_norm": df_bn,
            "candidates": cand_df,
            "vocab": vocab,
            "joined_map": jmap,
            "os_fixes": normer.name_norm.os_fix_count,
            "joined_splits": normer.name_norm.joined_split_count,
            "t_norm": t_norm,
            "t_blk": t_blk,
        }

    def infer(
        self,
        df_a_raw: pl.DataFrame,
        df_b_raw: pl.DataFrame,
        booster: lgb.Booster,
        meta: dict,
        time_limit_s: float = 70.0,
        t_start: float | None = None,
        chunk_size: int = 200_000,
    ) -> dict:
        t0_wall = t_start if t_start is not None else time.perf_counter()
        prep = self.normalize_and_block(df_a_raw, df_b_raw, time_limit_s=time_limit_s, t_start=t0_wall)
        df_an, df_bn, cand_df = prep["df_a_norm"], prep["df_b_norm"], prep["candidates"]
        t_norm, t_blk = prep["t_norm"], prep["t_blk"]

        if (time.perf_counter() - t0_wall) > time_limit_s:
            matches = SoftOneToOneDecoder.exact_fallback_matches(cand_df)
            return {
                "df_a_norm": df_an, "df_b_norm": df_bn, "candidates": cand_df,
                "features": None, "probs": np.zeros(0, dtype=np.float32),
                "dec_mask": np.zeros(0, dtype=bool), "matches": matches,
                "guard_triggered": "pre_features_exact_only",
                "timings": {"normalize": t_norm, "blocking": t_blk, "features": 0.0, "scoring": 0.0, "decoding": 0.0, "total": t_norm + t_blk},
            }

        t0 = time.perf_counter()
        cache = RecordFeatureCache(df_an, df_bn)
        fdf, fbuilder = build_features(cand_df, df_an, df_bn, include_reg_ref=False, cache=cache)
        t_feat = time.perf_counter() - t0

        if (time.perf_counter() - t0_wall) > time_limit_s:
            matches = SoftOneToOneDecoder.exact_fallback_matches(cand_df)
            return {
                "df_a_norm": df_an, "df_b_norm": df_bn, "candidates": cand_df,
                "features": fdf, "probs": np.zeros(0, dtype=np.float32),
                "dec_mask": np.zeros(0, dtype=bool), "matches": matches,
                "guard_triggered": "pre_scoring_exact_only",
                "timings": {"normalize": t_norm, "blocking": t_blk, "features": t_feat, "scoring": 0.0, "decoding": 0.0, "total": t_norm + t_blk + t_feat},
            }

        t0 = time.perf_counter()
        feat_order = meta["feature_order"]
        X = fdf.select([pl.col(c).cast(pl.Float32) for c in feat_order]).to_numpy()
        n_rows = X.shape[0]
        probs = np.empty(n_rows, dtype=np.float32)
        scored_rows = 0
        guard_tag = None
        for start in range(0, n_rows, chunk_size):
            end = min(n_rows, start + chunk_size)
            probs[start:end] = booster.predict(X[start:end], num_iteration=meta["n_trees"], num_threads=1).astype(np.float32)
            scored_rows = end
            if end < n_rows and (time.perf_counter() - t0_wall) > time_limit_s:
                guard_tag = "mid_scoring_partial_plus_exact"
                break
        t_score = time.perf_counter() - t0

        t0 = time.perf_counter()
        rules = meta.get("rules", self.rules)
        if guard_tag is None:
            dec_mask = SoftOneToOneDecoder.decode_with_rules(fdf, probs, meta["t"], meta["c"], meta["g"], rules=rules)
            matches = fdf.filter(pl.Series(dec_mask)).select("a_record_id", "b_record_id").sort("a_record_id", "b_record_id")
        else:
            fdf_sc = fdf.head(scored_rows)
            dec_sc = SoftOneToOneDecoder.decode_with_rules(fdf_sc, probs[:scored_rows], meta["t"], meta["c"], meta["g"], rules=rules)
            m_sc = fdf_sc.filter(pl.Series(dec_sc)).select("a_record_id", "b_record_id")
            m_tail = SoftOneToOneDecoder.exact_fallback_matches(cand_df.slice(scored_rows, n_rows - scored_rows))
            matches = pl.concat([m_sc, m_tail]).unique().sort("a_record_id", "b_record_id")
            dec_mask = np.zeros(n_rows, dtype=bool)
            dec_mask[:scored_rows] = dec_sc
            probs = probs[:scored_rows]
        t_dec = time.perf_counter() - t0

        timings = {"normalize": t_norm, "blocking": t_blk, "features": t_feat, "scoring": t_score, "decoding": t_dec}
        timings["total"] = sum(timings.values())
        return {
            "df_a_norm": df_an, "df_b_norm": df_bn, "candidates": cand_df,
            "features": fdf, "feat_names": fbuilder.feature_names, "probs": probs,
            "dec_mask": dec_mask, "matches": matches, "guard_triggered": guard_tag,
            "timings": timings, "feat_subtimings": fbuilder.last_timings,
        }
