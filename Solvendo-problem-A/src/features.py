from __future__ import annotations

import math
import re
import time
from collections import defaultdict
import numpy as np
import polars as pl
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler
from rapidfuzz.process import cpdist

from src.config import BIT_ADDR_ALL, BIT_ADDR_BLANK, BIT_EXACT_ALL, BIT_NGRAM

_DIGIT_RE = re.compile(r"\d+")


def extract_ref_digits(raw: str | None) -> str | None:
    if not raw:
        return None
    digits = "".join(_DIGIT_RE.findall(raw))
    return digits or None


class RecordFeatureCache:
    """Precomputes per-record structures, integer field IDs, and A+B IDF statistics."""

    def __init__(self, df_a: pl.DataFrame, df_b: pl.DataFrame, rare_token_share: float = 0.008) -> None:
        self.n_a = df_a.height
        self.n_b = df_b.height

        toks_a = df_a["name_tokens_norm"].to_list()
        toks_b = df_b["name_tokens_norm"].to_list()
        df_counts: dict[str, int] = defaultdict(int)
        for tl in toks_a:
            if tl:
                for t in tl:
                    df_counts[t] += 1
        for tl in toks_b:
            if tl:
                for t in tl:
                    df_counts[t] += 1

        total_docs = self.n_a + self.n_b
        self.idf: dict[str, float] = {
            t: math.log((total_docs + 1.0) / (cnt + 1.0)) + 1.0
            for t, cnt in df_counts.items()
        }
        rare_cap = max(20, int(round(rare_token_share * total_docs)))
        self.rare_tokens: frozenset[str] = frozenset(
            t for t, cnt in df_counts.items() if len(t) >= 2 and cnt <= rare_cap
        )

        self._str_maps: dict[str, dict[str, int]] = defaultdict(dict)
        self.a = self._encode_side(df_a)
        self.b = self._encode_side(df_b)

    def _id_array(self, bucket: str, vals: list[str | None]) -> np.ndarray:
        mp = self._str_maps[bucket]
        out = np.full(len(vals), -1, dtype=np.int32)
        for i, v in enumerate(vals):
            if v is not None:
                idx = mp.get(v)
                if idx is None:
                    idx = len(mp)
                    mp[v] = idx
                out[i] = idx
        return out

    def _encode_side(self, df: pl.DataFrame) -> dict:
        cores = df["name_core"].to_list()
        nosp = df["name_nospace_norm"].to_list()
        toks = df["name_tokens_norm"].to_list()
        suffs = df["legal_suffix_norm"].to_list()
        jurs = df["jurisdiction_norm"].to_list()
        cities = df["city_norm"].to_list()
        addrs = df["address_norm"].to_list()
        atoks = df["address_tokens_norm"].to_list()
        yrs = df["incorporated_year_norm"].to_list()
        mds = df["incorporated_md_norm"].to_list()
        precs = df["incorporated_precision_norm"].to_list()
        refs = df["registry_ref_norm"].to_list()

        pop_map: dict[str, int] = defaultdict(int)
        for c in cores:
            if c is not None:
                pop_map[c] += 1

        core_s, nosp_s, tok_sets, tot_idf, pop, has_rare = [], [], [], [], [], []
        pooled_addr, has_pa, city_pre3, city_is3, md_sets, mon_sets, has_md, ref_dig = [], [], [], [], [], [], [], []
        idf_map = self.idf
        rare_set = self.rare_tokens

        for i in range(df.height):
            c = cores[i]
            core_s.append(c or "")
            nosp_s.append(nosp[i] or "")
            tset = frozenset(toks[i]) if toks[i] else frozenset()
            tok_sets.append(tset)
            tot_idf.append(sum(idf_map[t] for t in tset) if tset else 0.0)
            pop.append(pop_map[c] if c is not None else 0)
            has_rare.append(bool(tset & rare_set) if tset else False)

            ci = cities[i]
            city_pre3.append(ci[:3] if ci is not None else None)
            city_is3.append(ci is not None and len(ci) == 3)
            pool = set(atoks[i]) if atoks[i] else set()
            if ci is not None:
                pool.update(ci.split())
            pset = frozenset(pool)
            pooled_addr.append(pset)
            has_pa.append(bool(pset))

            md = mds[i]
            if md:
                md_sets.append(frozenset(md))
                mon_sets.append(frozenset(int(x[:2]) for x in md))
                has_md.append(True)
            else:
                md_sets.append(frozenset())
                mon_sets.append(frozenset())
                has_md.append(False)
            ref_dig.append(extract_ref_digits(refs[i]))

        return {
            "core": core_s,
            "nospace": nosp_s,
            "tok_sets": tok_sets,
            "tot_idf": np.asarray(tot_idf, dtype=np.float32),
            "tok_cnt": np.asarray([len(t) for t in tok_sets], dtype=np.float32),
            "core_len": np.asarray([len(s) for s in core_s], dtype=np.float32),
            "pop": np.asarray(pop, dtype=np.float32),
            "has_rare": np.asarray(has_rare, dtype=bool),
            "suff_id": self._id_array("suffix", suffs),
            "jur_id": self._id_array("jur", jurs),
            "city_id": self._id_array("city", cities),
            "city_pre3_id": self._id_array("city_pre3", city_pre3),
            "city_is3": np.asarray(city_is3, dtype=bool),
            "addr_id": self._id_array("addr", addrs),
            "pooled_addr": pooled_addr,
            "has_pa": np.asarray(has_pa, dtype=bool),
            "year": np.asarray([-1 if y is None else y for y in yrs], dtype=np.int32),
            "md_sets": md_sets,
            "mon_sets": mon_sets,
            "has_md": np.asarray(has_md, dtype=bool),
            "ref_dig": ref_dig,
        }


class PairFeatureBuilder:
    """Builds exact 43-feature table used identically by training and predict.py."""

    FEATURE_ORDER: tuple[str, ...] = (
        "name_tset", "name_tsort", "name_partial", "name_ratio", "name_jw", "name_nospace_ratio",
        "ngram_sim", "name_prefix_flag", "name_len_diff", "name_tok_cnt_a", "name_tok_cnt_b",
        "exact_name_core_eq", "exact_name_nospace_eq",
        "tok_idf_overlap", "tok_shared_cnt", "tok_a_only_cnt", "tok_b_only_cnt",
        "unmatched_tok_sim_mean", "unmatched_tok_sim_min", "rare_tok_shared_flag",
        "suffix_state", "jur_state", "city_state", "addr_state", "addr_jaccard", "addr_exact_eq",
        "date_state", "year_diff", "comparable_fields",
        "blk_exact_hit", "blk_ngram_hit", "blk_addr_only", "blk_hit_count", "blk_rank_in_a",
        "a_gap_to_best", "a_margin_top", "a_near_best_cnt", "b_gap_to_best", "b_near_best_cnt",
        "a_score_rank", "b_score_rank", "name_pop_a", "name_pop_b",
    )

    def __init__(self, include_reg_ref: bool = False) -> None:
        self.include_reg_ref = include_reg_ref
        self.last_timings: dict[str, float] = {}

    @property
    def feature_names(self) -> list[str]:
        names = list(self.FEATURE_ORDER)
        if self.include_reg_ref:
            names.append("reg_ref_state")
        return names

    def build(self, pairs: pl.DataFrame, df_a: pl.DataFrame, df_b: pl.DataFrame, cache: RecordFeatureCache | None = None) -> pl.DataFrame:
        t_all = time.perf_counter()
        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        if cache is None:
            cache = RecordFeatureCache(df_a, df_b)
        timings["0_precompute"] = time.perf_counter() - t0

        ai_list = pairs["a_idx"].to_list()
        bi_list = pairs["b_idx"].to_list()
        ai_arr = pairs["a_idx"].to_numpy()
        bi_arr = pairs["b_idx"].to_numpy()
        n = pairs.height
        A, B = cache.a, cache.b

        ca_raw = [A["core"][i] for i in ai_list]
        cb_raw = [B["core"][j] for j in bi_list]
        na_raw = [A["nospace"][i] for i in ai_list]
        nb_raw = [B["nospace"][j] for j in bi_list]
        valid_nm = np.asarray([bool(x) and bool(y) for x, y in zip(ca_raw, cb_raw)], dtype=bool)
        valid_idx = np.flatnonzero(valid_nm).tolist()

        # 1. RapidFuzz name features (workers=1)
        t0 = time.perf_counter()
        feats: dict[str, np.ndarray] = {}
        for col, scorer, sa, sb, scale in (
            ("name_tset", fuzz.token_set_ratio, ca_raw, cb_raw, 1.0),
            ("name_tsort", fuzz.token_sort_ratio, ca_raw, cb_raw, 1.0),
            ("name_partial", fuzz.partial_ratio, ca_raw, cb_raw, 1.0),
            ("name_ratio", fuzz.ratio, ca_raw, cb_raw, 1.0),
            ("name_jw", JaroWinkler.normalized_similarity, ca_raw, cb_raw, 100.0),
            ("name_nospace_ratio", fuzz.ratio, na_raw, nb_raw, 1.0),
        ):
            v = np.asarray(cpdist(sa, sb, scorer=scorer, workers=1), dtype=np.float32) * np.float32(scale)
            v[~valid_nm] = np.nan
            feats[col] = v

        feats["ngram_sim"] = pairs["ngram_sim"].to_numpy().astype(np.float32)
        pref = np.full(n, -1.0, dtype=np.float32)
        ex_core = np.full(n, -1.0, dtype=np.float32)
        ex_nosp = np.full(n, -1.0, dtype=np.float32)
        for idx in valid_idx:
            sa, sb = ca_raw[idx], cb_raw[idx]
            nsa, nsb = na_raw[idx], nb_raw[idx]
            if sa == sb:
                ex_core[idx] = 1.0
                ex_nosp[idx] = 1.0
                pref[idx] = 1.0 if len(sa) >= 4 or len(nsa) >= 4 else 0.0
            else:
                ex_core[idx] = 0.0
                ex_nosp[idx] = 1.0 if nsa == nsb else 0.0
                pref[idx] = 1.0 if (
                    (len(sa) >= 4 and len(sb) >= 4 and (sa.startswith(sb) or sb.startswith(sa)))
                    or (len(nsa) >= 4 and len(nsb) >= 4 and (nsa.startswith(nsb) or nsb.startswith(nsa)))
                ) else 0.0
        feats["name_prefix_flag"] = pref
        feats["exact_name_core_eq"] = ex_core
        feats["exact_name_nospace_eq"] = ex_nosp

        len_diff = np.abs(A["core_len"][ai_arr] - B["core_len"][bi_arr]).astype(np.float32)
        len_diff[~valid_nm] = np.nan
        feats["name_len_diff"] = len_diff
        feats["name_tok_cnt_a"] = A["tok_cnt"][ai_arr]
        feats["name_tok_cnt_b"] = B["tok_cnt"][bi_arr]
        timings["1_name_rapidfuzz"] = time.perf_counter() - t0

        # 2. Token evidence: integer-packed set-pair cache + 2-level symmetric token-sim cache
        t0 = time.perf_counter()
        idf_get = cache.idf.get
        rare_set = cache.rare_tokens
        a_tsets, b_tsets = A["tok_sets"], B["tok_sets"]
        a_tidf, b_tidf = A["tot_idf"], B["tot_idf"]
        a_hrare = A["has_rare"]
        a_tcnt = A["tok_cnt"]

        idf_ov = np.full(n, np.nan, dtype=np.float32)
        sh_cnt = np.full(n, np.nan, dtype=np.float32)
        ao_cnt = np.full(n, np.nan, dtype=np.float32)
        bo_cnt = np.full(n, np.nan, dtype=np.float32)
        unm_mean = np.full(n, np.nan, dtype=np.float32)
        unm_min = np.full(n, np.nan, dtype=np.float32)
        rare_flag = np.full(n, np.nan, dtype=np.float32)

        a_tsmap: dict[frozenset[str], int] = {}
        a_tsid = [a_tsmap.setdefault(ts, len(a_tsmap)) for ts in a_tsets]
        b_tsid = [a_tsmap.setdefault(ts, len(a_tsmap)) for ts in b_tsets]
        sim2: dict[str, dict[str, float]] = {}
        fratio = fuzz.ratio
        pair_cache: dict[int, tuple[float, float, float, float, float, float, float]] = {}

        for idx in valid_idx:
            ai, bi = ai_list[idx], bi_list[idx]
            tid_a, tid_b = a_tsid[ai], b_tsid[bi]
            if tid_a == tid_b:
                sh_cnt[idx] = a_tcnt[ai]
                ao_cnt[idx] = 0.0
                bo_cnt[idx] = 0.0
                rare_flag[idx] = 1.0 if a_hrare[ai] else 0.0
                idf_ov[idx] = 1.0 if a_tidf[ai] > 0.0 else 0.0
                unm_mean[idx] = 100.0
                unm_min[idx] = 100.0
                continue
            pkey = (tid_a << 20) | tid_b
            cached = pair_cache.get(pkey)
            if cached is not None:
                c_iov, c_sh, c_ao, c_bo, c_um, c_umi, c_rf = cached
                idf_ov[idx] = c_iov
                sh_cnt[idx] = c_sh
                ao_cnt[idx] = c_ao
                bo_cnt[idx] = c_bo
                unm_mean[idx] = c_um
                unm_min[idx] = c_umi
                rare_flag[idx] = c_rf
                continue
            ta, tb = a_tsets[ai], b_tsets[bi]
            inter = ta & tb
            n_inter = len(inter)
            c_sh = float(n_inter)
            c_ao = float(len(ta) - n_inter)
            c_bo = float(len(tb) - n_inter)
            c_rf = 1.0 if (inter & rare_set) else 0.0
            if n_inter > 0:
                w_inter = sum(idf_get(t, 1.0) for t in inter)
                w_union = float(a_tidf[ai] + b_tidf[bi]) - w_inter
                c_iov = (w_inter / w_union) if w_union > 0.0 else 0.0
            else:
                c_iov = 0.0
            tot_s = 0.0
            min_s = 101.0
            cnt_s = 0
            for u in ta - tb:
                row_u = sim2.get(u)
                if row_u is None:
                    row_u = {}
                    sim2[u] = row_u
                best = -1.0
                for v in tb:
                    val = row_u.get(v)
                    if val is None:
                        val = fratio(u, v)
                        row_u[v] = val
                        row_v = sim2.get(v)
                        if row_v is None:
                            sim2[v] = {u: val}
                        else:
                            row_v[u] = val
                    if val > best:
                        best = val
                tot_s += best
                if best < min_s:
                    min_s = best
                cnt_s += 1
            for v in tb - ta:
                row_v = sim2.get(v)
                if row_v is None:
                    row_v = {}
                    sim2[v] = row_v
                best = -1.0
                for u in ta:
                    val = row_v.get(u)
                    if val is None:
                        val = fratio(v, u)
                        row_v[u] = val
                        row_u = sim2.get(u)
                        if row_u is None:
                            sim2[u] = {v: val}
                        else:
                            row_u[v] = val
                    if val > best:
                        best = val
                tot_s += best
                if best < min_s:
                    min_s = best
                cnt_s += 1
            c_um = tot_s / cnt_s
            c_umi = min_s
            idf_ov[idx], sh_cnt[idx], ao_cnt[idx], bo_cnt[idx], unm_mean[idx], unm_min[idx], rare_flag[idx] = c_iov, c_sh, c_ao, c_bo, c_um, c_umi, c_rf
            pair_cache[pkey] = (c_iov, c_sh, c_ao, c_bo, c_um, c_umi, c_rf)

        feats["tok_idf_overlap"] = idf_ov
        feats["tok_shared_cnt"] = sh_cnt
        feats["tok_a_only_cnt"] = ao_cnt
        feats["tok_b_only_cnt"] = bo_cnt
        feats["unmatched_tok_sim_mean"] = unm_mean
        feats["unmatched_tok_sim_min"] = unm_min
        feats["rare_tok_shared_flag"] = rare_flag
        timings["2_tokens"] = time.perf_counter() - t0

        # 3 & 4. Vectorized legal suffix + three-state field features
        t0 = time.perf_counter()
        sa_id, sb_id = A["suff_id"][ai_arr], B["suff_id"][bi_arr]
        feats["suffix_state"] = np.where((sa_id >= 0) & (sb_id >= 0), np.where(sa_id == sb_id, 1.0, 0.0), -1.0).astype(np.float32)

        ja_id, jb_id = A["jur_id"][ai_arr], B["jur_id"][bi_arr]
        both_j = (ja_id >= 0) & (jb_id >= 0)
        feats["jur_state"] = np.where(both_j, np.where(ja_id == jb_id, 1.0, 0.0), -1.0).astype(np.float32)

        ca_id, cb_id = A["city_id"][ai_arr], B["city_id"][bi_arr]
        cpa_id, cpb_id = A["city_pre3_id"][ai_arr], B["city_pre3_id"][bi_arr]
        c3_any = A["city_is3"][ai_arr] | B["city_is3"][bi_arr]
        both_c = (ca_id >= 0) & (cb_id >= 0)
        feats["city_state"] = np.where(
            both_c,
            np.where(ca_id == cb_id, 2.0, np.where(c3_any & (cpa_id == cpb_id), 1.0, 0.0)),
            -1.0,
        ).astype(np.float32)

        aa_id, ab_id = A["addr_id"][ai_arr], B["addr_id"][bi_arr]
        feats["addr_exact_eq"] = np.where((aa_id >= 0) & (ab_id >= 0), np.where(aa_id == ab_id, 1.0, 0.0), -1.0).astype(np.float32)

        both_p = A["has_pa"][ai_arr] & B["has_pa"][bi_arr]
        addr_st = np.full(n, -1.0, dtype=np.float32)
        addr_jac = np.full(n, np.nan, dtype=np.float32)
        pa_l, pb_l = A["pooled_addr"], B["pooled_addr"]
        for idx in np.flatnonzero(both_p).tolist():
            pa, pb = pa_l[ai_list[idx]], pb_l[bi_list[idx]]
            inter_a = len(pa & pb)
            addr_st[idx] = 1.0 if inter_a > 0 else 0.0
            addr_jac[idx] = inter_a / (len(pa) + len(pb) - inter_a)
        feats["addr_state"] = addr_st
        feats["addr_jaccard"] = addr_jac

        ya, yb = A["year"][ai_arr], B["year"][bi_arr]
        both_y = (ya >= 0) & (yb >= 0)
        feats["year_diff"] = np.where(both_y, np.abs(ya - yb).astype(np.float32), np.nan).astype(np.float32)
        date_st = np.full(n, -1.0, dtype=np.float32)
        date_st[both_y & (ya != yb)] = 0.0
        same_y = both_y & (ya == yb)
        both_md = same_y & A["has_md"][ai_arr] & B["has_md"][bi_arr]
        date_st[same_y & (~both_md)] = 1.0
        mda_l, mdb_l = A["md_sets"], B["md_sets"]
        moa_l, mob_l = A["mon_sets"], B["mon_sets"]
        for idx in np.flatnonzero(both_md).tolist():
            ai, bi = ai_list[idx], bi_list[idx]
            if mda_l[ai] & mdb_l[bi]:
                date_st[idx] = 3.0
            elif moa_l[ai] & mob_l[bi]:
                date_st[idx] = 2.0
            else:
                date_st[idx] = 0.0
        feats["date_state"] = date_st
        feats["comparable_fields"] = (both_j.astype(np.float32) + both_c.astype(np.float32) + both_p.astype(np.float32) + both_y.astype(np.float32)).astype(np.float32)

        if self.include_reg_ref:
            reg_st = np.full(n, -1.0, dtype=np.float32)
            ra_l, rb_l = A["ref_dig"], B["ref_dig"]
            for idx in range(n):
                ra, rb = ra_l[ai_list[idx]], rb_l[bi_list[idx]]
                if ra is not None and rb is not None:
                    reg_st[idx] = 1.0 if ra == rb else 0.0
            feats["reg_ref_state"] = reg_st
        timings["3_fields"] = time.perf_counter() - t0

        # 5. Blocking metadata
        t0 = time.perf_counter()
        bmask = pairs["block_mask"].to_numpy()
        addr_bits = BIT_ADDR_BLANK | BIT_ADDR_ALL
        feats["blk_exact_hit"] = ((bmask & BIT_EXACT_ALL) > 0).astype(np.float32)
        feats["blk_ngram_hit"] = ((bmask & BIT_NGRAM) > 0).astype(np.float32)
        feats["blk_addr_only"] = (((bmask & addr_bits) > 0) & ((bmask & ~addr_bits) == 0)).astype(np.float32)
        hits_cnt = np.zeros(n, dtype=np.float32)
        for bit_shift in range(8):
            hits_cnt += ((bmask & (1 << bit_shift)) > 0).astype(np.float32)
        feats["blk_hit_count"] = hits_cnt
        feats["name_pop_a"] = A["pop"][ai_arr]
        feats["name_pop_b"] = B["pop"][bi_arr]
        timings["4_blocking_meta"] = time.perf_counter() - t0

        # 6. Full-universe A & B context features
        t0 = time.perf_counter()
        nr_clean = np.nan_to_num(feats["name_ratio"], nan=0.0)
        nt_clean = np.nan_to_num(feats["name_tset"], nan=0.0)
        pns = (0.4 * nr_clean + 0.4 * nt_clean + 20.0 * feats["ngram_sim"]).astype(np.float32)

        ctx = pl.DataFrame({
            "a_idx": pairs["a_idx"],
            "b_idx": pairs["b_idx"],
            "block_score": pairs["block_score"],
            "_pns": pns,
        }).with_columns(
            pl.col("block_score").rank("ordinal", descending=True).over("a_idx").cast(pl.Float32).alias("blk_rank_in_a"),
            pl.col("_pns").max().over("a_idx").alias("_a_best"),
            pl.col("_pns").max().over("b_idx").alias("_b_best"),
            pl.col("_pns").rank("min", descending=True).over("a_idx").cast(pl.Float32).alias("a_score_rank"),
            pl.col("_pns").rank("min", descending=True).over("b_idx").cast(pl.Float32).alias("b_score_rank"),
        )
        sec_a = ctx.group_by("a_idx").agg(pl.col("_pns").sort(descending=True).slice(1, 1).first().alias("_a_sec"))
        ctx = ctx.join(sec_a, on="a_idx", how="left").with_columns(
            (pl.col("_pns") - pl.col("_a_best")).cast(pl.Float32).alias("a_gap_to_best"),
            pl.when(pl.col("a_score_rank") == 1.0)
              .then(pl.col("_pns") - pl.col("_a_sec").fill_null(0.0))
              .otherwise(pl.col("_pns") - pl.col("_a_best"))
              .cast(pl.Float32).alias("a_margin_top"),
            ((pl.col("_a_best") - pl.col("_pns")) <= 5.0).cast(pl.Float32).sum().over("a_idx").alias("a_near_best_cnt"),
            (pl.col("_pns") - pl.col("_b_best")).cast(pl.Float32).alias("b_gap_to_best"),
            ((pl.col("_b_best") - pl.col("_pns")) <= 5.0).cast(pl.Float32).sum().over("b_idx").alias("b_near_best_cnt"),
        )
        for c in ("blk_rank_in_a", "a_gap_to_best", "a_margin_top", "a_near_best_cnt", "b_gap_to_best", "b_near_best_cnt", "a_score_rank", "b_score_rank"):
            feats[c] = ctx[c].to_numpy().astype(np.float32)
        timings["5_context"] = time.perf_counter() - t0
        timings["TOTAL"] = time.perf_counter() - t_all
        self.last_timings = timings

        ordered_cols = [
            pairs["a_record_id"],
            pairs["b_record_id"],
            pairs["a_idx"],
            pairs["b_idx"],
            pairs["block_mask"],
        ] + [pl.Series(name, feats[name], dtype=pl.Float32) for name in self.feature_names]
        return pl.DataFrame(ordered_cols)


def build_features(
    pairs: pl.DataFrame,
    df_a: pl.DataFrame,
    df_b: pl.DataFrame,
    include_reg_ref: bool = False,
    cache: RecordFeatureCache | None = None,
) -> tuple[pl.DataFrame, PairFeatureBuilder]:
    """Unified entry point called identically by train.py and predict.py."""
    builder = PairFeatureBuilder(include_reg_ref=include_reg_ref)
    return builder.build(pairs, df_a, df_b, cache=cache), builder
