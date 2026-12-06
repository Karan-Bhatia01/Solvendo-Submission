from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
import numpy as np
import polars as pl
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import (
    BIT_ADDR_ALL,
    BIT_ADDR_BLANK,
    BIT_EXACT_ALL,
    BIT_EXACT_CORE,
    BIT_EXACT_NOSPACE,
    BIT_EXACT_SORTED,
    BIT_NGRAM,
    BIT_PREFIX5,
    BIT_RARE_TOKEN,
    BlockingConfig,
)


@dataclass
class PairBatch:
    """Compact NumPy storage for candidate pairs emitted by a blocker."""

    a_idx: np.ndarray
    b_idx: np.ndarray
    mask: np.ndarray
    ngram_sim: np.ndarray
    rare_idf: np.ndarray

    @classmethod
    def empty(cls) -> "PairBatch":
        return cls(
            a_idx=np.zeros(0, dtype=np.int32),
            b_idx=np.zeros(0, dtype=np.int32),
            mask=np.zeros(0, dtype=np.int32),
            ngram_sim=np.zeros(0, dtype=np.float32),
            rare_idf=np.zeros(0, dtype=np.float32),
        )


def jur_compatible(ja: str | None, jb: str | None) -> bool:
    return ja is None or jb is None or ja == jb


class ExactKeysBlock:
    """Exact joins on name_core, name_nospace_norm, and name_sorted_norm."""

    KEY_SPECS = (
        ("name_core", BIT_EXACT_CORE),
        ("name_nospace_norm", BIT_EXACT_NOSPACE),
        ("name_sorted_norm", BIT_EXACT_SORTED),
    )

    def __init__(self, cfg: BlockingConfig) -> None:
        self.cfg = cfg

    def run(self, df_a: pl.DataFrame, df_b: pl.DataFrame) -> PairBatch:
        max_df_a = self.cfg.share_cap(self.cfg.exact_max_df_share, df_a.height, self.cfg.exact_min_df_floor)
        max_df_b = self.cfg.share_cap(self.cfg.exact_max_df_share, df_b.height, self.cfg.exact_min_df_floor)
        jur_a = df_a["jurisdiction_norm"].to_list()
        jur_b = df_b["jurisdiction_norm"].to_list()
        core_a = df_a["name_core"].to_list()
        core_b = df_b["name_core"].to_list()

        a_out, b_out, m_out = [], [], []
        for col, bit in self.KEY_SPECS:
            vals_a = df_a[col].to_list()
            vals_b = df_b[col].to_list()
            idx_a: dict[str, list[int]] = defaultdict(list)
            idx_b: dict[str, list[int]] = defaultdict(list)
            for i, (c, k) in enumerate(zip(core_a, vals_a)):
                if c is not None and k:
                    idx_a[k].append(i)
            for j, (c, k) in enumerate(zip(core_b, vals_b)):
                if c is not None and k:
                    idx_b[k].append(j)

            for k, al in idx_a.items():
                bl = idx_b.get(k)
                if not bl or len(al) > max_df_a or len(bl) > max_df_b:
                    continue
                for ai in al:
                    ja = jur_a[ai]
                    for bi in bl:
                        if jur_compatible(ja, jur_b[bi]):
                            a_out.append(ai)
                            b_out.append(bi)
                            m_out.append(bit)

        n = len(a_out)
        return PairBatch(
            a_idx=np.asarray(a_out, dtype=np.int32),
            b_idx=np.asarray(b_out, dtype=np.int32),
            mask=np.asarray(m_out, dtype=np.int32),
            ngram_sim=np.zeros(n, dtype=np.float32),
            rare_idf=np.zeros(n, dtype=np.float32),
        )


class RareTokenBlock:
    """Optional inverted index over rare name tokens (used in blocking ablations)."""

    def __init__(self, cfg: BlockingConfig) -> None:
        self.cfg = cfg

    def run(self, df_a: pl.DataFrame, df_b: pl.DataFrame) -> PairBatch:
        toks_a = df_a["name_tokens_norm"].to_list()
        toks_b = df_b["name_tokens_norm"].to_list()
        jur_a = df_a["jurisdiction_norm"].to_list()
        jur_b = df_b["jurisdiction_norm"].to_list()

        df_ta: dict[str, int] = defaultdict(int)
        df_tb: dict[str, int] = defaultdict(int)
        for tl in toks_a:
            if tl:
                for t in tl:
                    df_ta[t] += 1
        for tl in toks_b:
            if tl:
                for t in tl:
                    df_tb[t] += 1

        max_df_a = self.cfg.share_cap(self.cfg.rare_token_max_share, df_a.height, self.cfg.rare_min_df_floor)
        max_df_b = self.cfg.share_cap(self.cfg.rare_token_max_share, df_b.height, self.cfg.rare_min_df_floor)
        total_docs = df_a.height + df_b.height
        idf = {
            t: math.log((total_docs + 1.0) / (df_ta.get(t, 0) + cb + 1.0)) + 1.0
            for t, cb in df_tb.items()
            if len(t) >= 2 and 1 <= df_ta.get(t, 0) <= max_df_a and 1 <= cb <= max_df_b
        }
        inv_b: dict[str, list[int]] = defaultdict(list)
        for bi, tl in enumerate(toks_b):
            if tl:
                for t in tl:
                    if t in idf:
                        inv_b[t].append(bi)

        a_out, b_out, s_out = [], [], []
        top_k = self.cfg.rare_top_k
        for ai, tl in enumerate(toks_a):
            if not tl:
                continue
            scores: dict[int, float] = {}
            ja = jur_a[ai]
            for t in tl:
                w = idf.get(t)
                if w is None:
                    continue
                for bi in inv_b[t]:
                    if jur_compatible(ja, jur_b[bi]):
                        scores[bi] = scores.get(bi, 0.0) + w
            if not scores:
                continue
            best = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k] if len(scores) > top_k else list(scores.items())
            for bi, sc in best:
                a_out.append(ai)
                b_out.append(bi)
                s_out.append(sc)

        n = len(a_out)
        return PairBatch(
            a_idx=np.asarray(a_out, dtype=np.int32),
            b_idx=np.asarray(b_out, dtype=np.int32),
            mask=np.full(n, BIT_RARE_TOKEN, dtype=np.int32),
            ngram_sim=np.zeros(n, dtype=np.float32),
            rare_idf=np.asarray(s_out, dtype=np.float32),
        )


class PrefixBlock:
    """Optional prefix blocker (kept for ablation parity)."""

    def __init__(self, cfg: BlockingConfig) -> None:
        self.cfg = cfg

    def run(self, df_a: pl.DataFrame, df_b: pl.DataFrame) -> PairBatch:
        plen = self.cfg.prefix_len
        max_df_a = self.cfg.share_cap(self.cfg.prefix_max_df_share, df_a.height, self.cfg.prefix_min_df_floor)
        max_df_b = self.cfg.share_cap(self.cfg.prefix_max_df_share, df_b.height, self.cfg.prefix_min_df_floor)
        ns_a, ns_b = df_a["name_nospace_norm"].to_list(), df_b["name_nospace_norm"].to_list()
        jur_a, jur_b = df_a["jurisdiction_norm"].to_list(), df_b["jurisdiction_norm"].to_list()
        idx_a: dict[str, list[int]] = defaultdict(list)
        idx_b: dict[str, list[int]] = defaultdict(list)
        for i, s in enumerate(ns_a):
            if s and len(s) >= plen:
                idx_a[s[:plen]].append(i)
        for j, s in enumerate(ns_b):
            if s and len(s) >= plen:
                idx_b[s[:plen]].append(j)
        a_out, b_out = [], []
        for p, al in idx_a.items():
            bl = idx_b.get(p)
            if not bl or len(al) > max_df_a or len(bl) > max_df_b:
                continue
            for ai in al:
                ja = jur_a[ai]
                for bi in bl:
                    if jur_compatible(ja, jur_b[bi]):
                        a_out.append(ai)
                        b_out.append(bi)
        n = len(a_out)
        return PairBatch(
            a_idx=np.asarray(a_out, dtype=np.int32),
            b_idx=np.asarray(b_out, dtype=np.int32),
            mask=np.full(n, BIT_PREFIX5, dtype=np.int32),
            ngram_sim=np.zeros(n, dtype=np.float32),
            rare_idf=np.zeros(n, dtype=np.float32),
        )


class AddressBlock:
    """Address + city/year block (blank-name rescue and full renamed-company rescue)."""

    def __init__(self, cfg: BlockingConfig) -> None:
        self.cfg = cfg

    @staticmethod
    def _build_keys(addr_toks: list[str] | None, city: str | None, year: int | None) -> list[tuple]:
        if not addr_toks:
            return []
        addr_sig = " ".join(addr_toks)
        keys = []
        if city is not None:
            keys.append(("C", city, addr_sig))
        if year is not None:
            keys.append(("Y", year, addr_sig))
        return keys

    def run(self, df_a: pl.DataFrame, df_b: pl.DataFrame, blank_only: bool = True) -> PairBatch:
        max_df_a = self.cfg.share_cap(self.cfg.addr_max_df_share, df_a.height, self.cfg.addr_min_df_floor)
        max_df_b = self.cfg.share_cap(self.cfg.addr_max_df_share, df_b.height, self.cfg.addr_min_df_floor)
        ca, cb = df_a["name_core"].to_list(), df_b["name_core"].to_list()
        ja, jb = df_a["jurisdiction_norm"].to_list(), df_b["jurisdiction_norm"].to_list()
        ata, atb = df_a["address_tokens_norm"].to_list(), df_b["address_tokens_norm"].to_list()
        cia, cib = df_a["city_norm"].to_list(), df_b["city_norm"].to_list()
        yra, yrb = df_a["incorporated_year_norm"].to_list(), df_b["incorporated_year_norm"].to_list()

        idx_a: dict[tuple, list[int]] = defaultdict(list)
        idx_b: dict[tuple, list[int]] = defaultdict(list)
        keys_a = [self._build_keys(ata[i], cia[i], yra[i]) for i in range(df_a.height)]
        keys_b = [self._build_keys(atb[j], cib[j], yrb[j]) for j in range(df_b.height)]
        for i, kl in enumerate(keys_a):
            for k in kl:
                idx_a[k].append(i)
        for j, kl in enumerate(keys_b):
            for k in kl:
                idx_b[k].append(j)

        pairs: set[tuple[int, int]] = set()
        if blank_only:
            for i, kl in enumerate(keys_a):
                if ca[i] is not None:
                    continue
                for k in kl:
                    bl = idx_b.get(k, [])
                    if 0 < len(bl) <= max_df_b:
                        for j in bl:
                            if jur_compatible(ja[i], jb[j]):
                                pairs.add((i, j))
            for j, kl in enumerate(keys_b):
                if cb[j] is not None:
                    continue
                for k in kl:
                    al = idx_a.get(k, [])
                    if 0 < len(al) <= max_df_a:
                        for i in al:
                            if jur_compatible(ja[i], jb[j]):
                                pairs.add((i, j))
            bit = BIT_ADDR_BLANK
        else:
            for k, al in idx_a.items():
                bl = idx_b.get(k)
                if not bl or len(al) > max_df_a or len(bl) > max_df_b:
                    continue
                for i in al:
                    for j in bl:
                        if jur_compatible(ja[i], jb[j]):
                            pairs.add((i, j))
            bit = BIT_ADDR_ALL

        if not pairs:
            return PairBatch.empty()
        arr = np.asarray(sorted(pairs), dtype=np.int32)
        n = arr.shape[0]
        return PairBatch(
            a_idx=arr[:, 0],
            b_idx=arr[:, 1],
            mask=np.full(n, bit, dtype=np.int32),
            ngram_sim=np.zeros(n, dtype=np.float32),
            rare_idf=np.zeros(n, dtype=np.float32),
        )


class CharNgramTFIDFBlock:
    """Character 3-gram TF-IDF cosine blocker grouped by compatible jurisdiction."""

    def __init__(self, cfg: BlockingConfig) -> None:
        self.cfg = cfg
        self.vocab_size: int = 0

    def run_for_ks(
        self,
        df_a: pl.DataFrame,
        df_b: pl.DataFrame,
        k_values: tuple[int, ...],
        max_df_override: float | None = None,
    ) -> dict[int, PairBatch]:
        max_df = self.cfg.ngram_max_df if max_df_override is None else max_df_override
        k_max = max(k_values)
        names_a = [s or "" for s in df_a["name_core"].to_list()]
        names_b = [s or "" for s in df_b["name_core"].to_list()]
        valid_a = np.asarray([bool(s) for s in names_a], dtype=bool)
        valid_b = np.asarray([bool(s) for s in names_b], dtype=bool)

        vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=self.cfg.ngram_range,
            sublinear_tf=True,
            norm="l2",
            max_df=max_df,
            dtype=np.float32,
        )
        vec.fit([s for s in names_a if s] + [s for s in names_b if s])
        self.vocab_size = len(vec.vocabulary_)
        Xa = vec.transform(names_a)
        Xb = vec.transform(names_b)

        jur_a = np.asarray([j or "" for j in df_a["jurisdiction_norm"].to_list()])
        jur_b = np.asarray([j or "" for j in df_b["jurisdiction_norm"].to_list()])
        b_empty_idx = np.flatnonzero(valid_b & (jur_b == ""))
        b_all_idx = np.flatnonzero(valid_b)

        unique_jurs = sorted(set(jur_a.tolist()))
        a_top_b = np.full((df_a.height, k_max), -1, dtype=np.int32)
        a_top_s = np.zeros((df_a.height, k_max), dtype=np.float32)

        for j in unique_jurs:
            a_rows = np.flatnonzero(valid_a & (jur_a == j))
            if a_rows.size == 0:
                continue
            b_cols = b_all_idx if j == "" else np.concatenate([np.flatnonzero(valid_b & (jur_b == j)), b_empty_idx])
            if b_cols.size == 0:
                continue
            Xb_sub_T = Xb[b_cols].T.tocsr()
            k_eff = min(k_max, b_cols.size)

            for start in range(0, a_rows.size, self.cfg.ngram_chunk_size):
                chunk_a = a_rows[start:start + self.cfg.ngram_chunk_size]
                sim = (Xa[chunk_a] @ Xb_sub_T).toarray()
                top_local = np.argpartition(sim, -k_eff, axis=1)[:, -k_eff:]
                top_scores = np.take_along_axis(sim, top_local, axis=1)
                order = np.argsort(-top_scores, axis=1)
                top_local = np.take_along_axis(top_local, order, axis=1)
                top_scores = np.take_along_axis(top_scores, order, axis=1)
                a_top_b[chunk_a, :k_eff] = b_cols[top_local]
                a_top_s[chunk_a, :k_eff] = top_scores

        out: dict[int, PairBatch] = {}
        for k in sorted(k_values):
            sub_b = a_top_b[:, :k]
            sub_s = a_top_s[:, :k]
            keep = (sub_b >= 0) & (sub_s >= self.cfg.ngram_min_score)
            ar, kr = np.nonzero(keep)
            out[k] = PairBatch(
                a_idx=ar.astype(np.int32),
                b_idx=sub_b[ar, kr].astype(np.int32),
                mask=np.full(ar.size, BIT_NGRAM, dtype=np.int32),
                ngram_sim=sub_s[ar, kr].astype(np.float32),
                rare_idf=np.zeros(ar.size, dtype=np.float32),
            )
        return out

    def run_top_k(self, df_a: pl.DataFrame, df_b: pl.DataFrame, k: int | None = None) -> PairBatch:
        k_use = self.cfg.ngram_default_k if k is None else k
        return self.run_for_ks(df_a, df_b, (k_use,))[k_use]

    def run_with_curve(self, df_a: pl.DataFrame, df_b: pl.DataFrame, max_df_override: float | None = None) -> dict[int, PairBatch]:
        return self.run_for_ks(df_a, df_b, self.cfg.ngram_k_values, max_df_override=max_df_override)


class CandidateMerger:
    """Unions blocker batches, filters jurisdiction conflicts, and applies A/B candidate caps."""

    def __init__(self, cfg: BlockingConfig) -> None:
        self.cfg = cfg

    @staticmethod
    def union_batches(batches: list[PairBatch]) -> PairBatch:
        non_empty = [b for b in batches if b.a_idx.size > 0]
        if not non_empty:
            return PairBatch.empty()
        a = np.concatenate([b.a_idx for b in non_empty])
        b = np.concatenate([b.b_idx for b in non_empty])
        m = np.concatenate([b.mask for b in non_empty])
        ng = np.concatenate([b.ngram_sim for b in non_empty])
        rf = np.concatenate([b.rare_idf for b in non_empty])

        keys = (a.astype(np.int64) << 32) | b.astype(np.int64)
        order = np.argsort(keys, kind="mergesort")
        keys_s = keys[order]
        diff = np.empty(keys_s.size, dtype=bool)
        diff[0] = True
        diff[1:] = keys_s[1:] != keys_s[:-1]
        starts = np.flatnonzero(diff)
        u_keys = keys_s[starts]
        return PairBatch(
            a_idx=(u_keys >> 32).astype(np.int32),
            b_idx=(u_keys & 0xFFFFFFFF).astype(np.int32),
            mask=np.bitwise_or.reduceat(m[order], starts),
            ngram_sim=np.maximum.reduceat(ng[order], starts),
            rare_idf=np.maximum.reduceat(rf[order], starts),
        )

    def build_candidates(
        self,
        batches: list[PairBatch],
        df_a: pl.DataFrame,
        df_b: pl.DataFrame,
    ) -> tuple[pl.DataFrame, pl.DataFrame]:
        merged = self.union_batches(batches)
        if merged.a_idx.size == 0:
            empty = pl.DataFrame(schema={"a_idx": pl.Int32, "b_idx": pl.Int32})
            return empty, empty

        has_exact = ((merged.mask & BIT_EXACT_ALL) > 0).astype(np.float32)
        has_pref = ((merged.mask & BIT_PREFIX5) > 0).astype(np.float32)
        has_addr = ((merged.mask & (BIT_ADDR_BLANK | BIT_ADDR_ALL)) > 0).astype(np.float32)
        score = (
            10.0 * has_exact
            + 2.0 * merged.ngram_sim
            + 0.1 * np.minimum(merged.rare_idf, 10.0)
            + 0.5 * has_pref
            + 1.0 * has_addr
        ).astype(np.float32)

        uncapped = pl.DataFrame({
            "a_idx": merged.a_idx,
            "b_idx": merged.b_idx,
            "block_mask": merged.mask,
            "ngram_sim": merged.ngram_sim,
            "rare_idf": merged.rare_idf,
            "block_score": score,
        })

        ja_col = df_a["jurisdiction_norm"].gather(uncapped["a_idx"])
        jb_col = df_b["jurisdiction_norm"].gather(uncapped["b_idx"])
        uncapped = uncapped.filter(ja_col.is_null() | jb_col.is_null() | (ja_col == jb_col))

        capped = (
            uncapped
            .with_columns(pl.col("block_score").rank("ordinal", descending=True).over("a_idx").alias("_ra"))
            .filter(pl.col("_ra") <= self.cfg.max_cand_per_a)
            .with_columns(pl.col("block_score").rank("ordinal", descending=True).over("b_idx").alias("_rb"))
            .filter(pl.col("_rb") <= self.cfg.max_cand_per_b)
            .drop("_ra", "_rb")
        )
        return uncapped, capped
