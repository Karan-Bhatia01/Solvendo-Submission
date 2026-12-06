from __future__ import annotations

import re
import time
import unicodedata
from collections import Counter
from datetime import date
import polars as pl
from unidecode import unidecode

from src.config import CleanConfig


class MissingValueCleaner:
    """Converts missing placeholder strings to nulls without mutating originals."""

    def __init__(self, cfg: CleanConfig) -> None:
        self.tokens = list(cfg.missing_tokens)

    def sanitize_series(self, s: pl.Series | pl.Expr) -> pl.Expr:
        trimmed = s.str.strip_chars()
        is_miss = s.is_null() | trimmed.str.to_lowercase().is_in(self.tokens)
        return pl.when(is_miss).then(None).otherwise(trimmed)


class VocabularyLearner:
    """Learns city vocabulary, unique 3-letter city codes, and slash-date convention."""

    _PUNCT_RE = re.compile(r"[^a-z0-9\s]")
    _SLASH_RE = re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{4})$")

    def __init__(self, cfg: CleanConfig) -> None:
        self.cfg = cfg
        self.city_vocab: set[str] = set()
        self.city_code_map: dict[str, str] = {}
        self.ambiguous_city_codes: dict[str, list[str]] = {}
        self.slash_conv_a: str = "MIXED"
        self.slash_conv_b: str = "MIXED"

    @classmethod
    def basic_ascii(cls, text: str) -> str:
        s = unidecode(unicodedata.normalize("NFKC", text)).lower()
        s = cls._PUNCT_RE.sub(" ", s)
        return " ".join(s.split())

    def fit(self, df_a: pl.DataFrame, df_b: pl.DataFrame) -> "VocabularyLearner":
        cleaner = MissingValueCleaner(self.cfg)
        city_raw_counts: Counter[str] = Counter()
        for df in (df_a, df_b):
            vals = df.select(cleaner.sanitize_series(pl.col("city")).alias("c"))["c"].drop_nulls().to_list()
            city_raw_counts.update(vals)

        counts: Counter[str] = Counter()
        for raw_city, cnt in city_raw_counts.items():
            counts[self.basic_ascii(raw_city)] += cnt

        self.city_vocab = {
            c for c, cnt in counts.items()
            if len(c) > 3
            and cnt >= self.cfg.min_city_freq
            and not any(ch.isdigit() for ch in c)
            and not (set(c.split()) & self.cfg.street_noise_words)
        }

        codes = {c for c in counts if len(c) == 3 and c.isalpha()}
        for code in sorted(codes):
            hits = sorted(city for city in self.city_vocab if city.startswith(code))
            if len(hits) == 1:
                self.city_code_map[code] = hits[0]
            elif len(hits) > 1:
                self.ambiguous_city_codes[code] = hits

        self.slash_conv_a = self._detect_slash_convention(df_a["incorporated"].to_list())
        self.slash_conv_b = self._detect_slash_convention(df_b["incorporated"].to_list())
        return self

    @classmethod
    def _detect_slash_convention(cls, vals: list[str]) -> str:
        dmy = mdy = 0
        for v in vals:
            m = cls._SLASH_RE.match(v or "")
            if not m:
                continue
            a, b = int(m.group(1)), int(m.group(2))
            if a > 12 and b <= 12:
                dmy += 1
            elif b > 12 and a <= 12:
                mdy += 1
        tot = dmy + mdy
        if tot >= 50:
            if dmy / tot >= 0.99:
                return "DMY"
            if mdy / tot >= 0.99:
                return "MDY"
        return "MIXED"


class JoinedSuffixLearner:
    """Learns joined 2-word trailing legal suffixes (e.g. pteltd, pvtltd) from corpus frequencies."""

    _SPACED_RE = re.compile(
        r"\b(?:"
        r"s\s*\.\s*a\s*\.\s*r\s*\.\s*l|"
        r"p\s*\.\s*l\s*\.\s*c|l\s*\.\s*l\s*\.\s*c|l\s*\.\s*l\s*\.\s*p|f\s*\.\s*z\s*\.\s*e|"
        r"k\s*\.\s*k|s\s*\.\s*a|b\s*\.\s*v|n\s*\.\s*v|a\s*\.\s*g"
        r")\b\.?"
    )
    _DOT_RE = re.compile(r"\b(?:[a-z]\.)+[a-z]?\.?")
    _PUNCT_RE = re.compile(r"[^a-z0-9\s]")

    @classmethod
    def fit(
        cls,
        df_a: pl.DataFrame,
        df_b: pl.DataFrame,
        min_tail1_share: float = 0.002,
        min_tail2_share: float = 0.003,
    ) -> dict[str, tuple[str, str]]:
        raw_counts: Counter[str] = Counter()
        for df in (df_a, df_b):
            for s in df["name"].to_list():
                if s and s.strip():
                    raw_counts[s] += 1

        n_docs = max(1, sum(raw_counts.values()))
        c1: Counter[str] = Counter()
        c2: Counter[tuple[str, str]] = Counter()
        for raw, freq in raw_counts.items():
            s = unidecode(unicodedata.normalize("NFKC", raw)).lower().replace("&", " and ")
            s = cls._SPACED_RE.sub(lambda m: re.sub(r"[\s.]", "", m.group(0)), s)
            s = cls._DOT_RE.sub(lambda m: m.group(0).replace(".", ""), s)
            toks = cls._PUNCT_RE.sub(" ", s).split()
            if toks:
                c1[toks[-1]] += freq
            if len(toks) >= 2:
                c2[(toks[-2], toks[-1])] += freq

        min1 = max(50, int(round(min_tail1_share * n_docs)))
        min2 = max(50, int(round(min_tail2_share * n_docs)))
        valid_tail1 = {w for w, cnt in c1.items() if cnt >= min1 and len(w) >= 2}

        joined_map: dict[str, tuple[str, str]] = {}
        for (w1, w2), cnt in c2.items():
            if cnt >= min2 and len(w1) >= 2 and w2 in valid_tail1:
                joined = w1 + w2
                if joined not in valid_tail1:
                    joined_map[joined] = (w1, w2)
        return joined_map


class NameNormalizer:
    """Ordered Unicode, O/S, joined-suffix, punctuation, abbreviation, and legal-suffix normalizer."""

    _OS_RE = re.compile(r"\bo\s*/\s*s\b")
    _SPACED_LEGAL_RE = JoinedSuffixLearner._SPACED_RE
    _DOT_INITIAL_RE = JoinedSuffixLearner._DOT_RE
    _PUNCT_RE = JoinedSuffixLearner._PUNCT_RE

    ABBREV_MAP = {
        "pvt": "private", "prvt": "private", "pte": "private",
        "ltd": "limited", "ltda": "limited", "lmtd": "limited",
        "intl": "international", "inds": "industries", "ind": "industries",
        "corp": "corporation", "corpn": "corporation",
        "bros": "brothers", "incorp": "incorporated",
        "svcs": "services", "svc": "services",
        "mfg": "manufacturing", "mgmt": "management",
        "natl": "national", "grp": "group",
        "tech": "technologies", "sols": "solutions",
        "eng": "engineering", "engg": "engineering",
        "assoc": "associates", "ent": "enterprises",
        "hldgs": "holdings", "hldg": "holding",
        "infra": "infrastructure", "elec": "electronics",
        "pharma": "pharmaceuticals", "chem": "chemicals",
        "aktiengesellschaft": "ag",
    }

    MULTI_SUFFIXES = (
        ("private", "limited"),
        ("company", "limited"),
        ("public", "limited", "company"),
        ("limited", "liability", "company"),
        ("limited", "liability", "partnership"),
        ("pty", "limited"),
        ("kabushiki", "kaisha"),
    )
    SINGLE_SUFFIXES = frozenset({
        "limited", "incorporated", "inc", "llc", "gmbh", "sarl", "sa", "sas",
        "bv", "nv", "ag", "plc", "kk", "kaisha", "fze", "llp", "lp",
        "srl", "spa", "sl", "corporation", "company", "co",
    })
    _ALL_SUFFIX_PHRASES = frozenset(MULTI_SUFFIXES) | frozenset((s,) for s in SINGLE_SUFFIXES)
    _CO_AFTER = frozenset({"and"})
    _CO_BEFORE = frozenset({"limited", "ltd", "incorporated", "inc", "llc", "plc", "bv", "ag"})
    _MISSING_RAW = frozenset({"", "nan", "null", "n/a", "none", "-"})

    def __init__(
        self,
        enable_os_fix: bool = True,
        joined_suffix_map: dict[str, tuple[str, str]] | None = None,
    ) -> None:
        self.enable_os_fix = enable_os_fix
        self.joined_suffix_map = joined_suffix_map or {}
        self.os_fix_count = 0
        self.joined_split_count = 0
        self.abbrev_counter: Counter[str] = Counter()
        self.suffix_counter: Counter[str] = Counter()

    def _expand_tokens(self, toks: list[str]) -> list[str]:
        out = []
        n = len(toks)
        for i, t in enumerate(toks):
            prev_t = toks[i - 1] if i > 0 else ""
            next_t = toks[i + 1] if i + 1 < n else ""
            if t == "co":
                if i == n - 1 or prev_t in self._CO_AFTER or next_t in self._CO_BEFORE:
                    self.abbrev_counter["co->company"] += 1
                    out.append("company")
                else:
                    out.append("co")
            elif t == "p" and next_t in {"ltd", "limited"}:
                self.abbrev_counter["p->private"] += 1
                out.append("private")
            elif t in self.ABBREV_MAP:
                rep = self.ABBREV_MAP[t]
                self.abbrev_counter[f"{t}->{rep}"] += 1
                out.append(rep)
            else:
                out.append(t)
        return out

    def _split_suffix(self, toks: list[str]) -> tuple[list[str], str | None]:
        core = list(toks)
        stripped = []
        while core:
            if tuple(core) in self._ALL_SUFFIX_PHRASES:
                break
            matched = False
            for phrase in self.MULTI_SUFFIXES:
                k = len(phrase)
                if len(core) > k and tuple(core[-k:]) == phrase:
                    stripped.append(" ".join(phrase))
                    core = core[:-k]
                    matched = True
                    break
            if matched:
                continue
            if len(core) > 1 and core[-1] in self.SINGLE_SUFFIXES:
                stripped.append(core[-1])
                core.pop()
                continue
            break

        if not stripped:
            return core, None
        suffix_str = " ".join(reversed(stripped))
        self.suffix_counter[suffix_str] += 1
        return core, suffix_str

    def clean_one(self, raw: str | None) -> tuple:
        if raw is None or raw.strip().lower() in self._MISSING_RAW:
            return (None, None, None, None, None, None)
        s = unidecode(unicodedata.normalize("NFKC", raw)).lower()
        if self.enable_os_fix:
            s, n_sub = self._OS_RE.subn(" overseas ", s)
            self.os_fix_count += n_sub
        s = s.replace("&", " and ")
        s = self._SPACED_LEGAL_RE.sub(lambda m: re.sub(r"[\s.]", "", m.group(0)), s)
        s = self._DOT_INITIAL_RE.sub(lambda m: m.group(0).replace(".", ""), s)
        s = " ".join(self._PUNCT_RE.sub(" ", s).split())
        if not s:
            return (None, None, None, None, None, None)

        toks = s.split()
        if self.joined_suffix_map and len(toks) >= 2 and toks[-1] in self.joined_suffix_map:
            w1, w2 = self.joined_suffix_map[toks[-1]]
            toks = toks[:-1] + [w1, w2]
            self.joined_split_count += 1

        expanded = self._expand_tokens(toks)
        name_norm = " ".join(expanded)
        core_toks, legal_suffix = self._split_suffix(expanded)
        name_core = " ".join(core_toks)
        return (name_norm, name_core, legal_suffix, "".join(core_toks), " ".join(sorted(core_toks)), sorted(set(core_toks)))

    def build_cache(self, values: list[str | None]) -> dict[str | None, tuple]:
        return {v: self.clean_one(v) for v in set(values)}


class AddressNormalizer:
    """Canonicalizes street words and extracts deduplicated address token sets."""

    _PUNCT_RE = re.compile(r"[^a-z0-9\s]")
    _ORD_RE = re.compile(r"\b(\d+)(?:st|nd|rd|th)\b")
    STREET_MAP = {
        "road": "rd", "street": "st", "str": "st",
        "avenue": "ave", "av": "ave", "avn": "ave",
        "boulevard": "blvd", "drive": "dr", "drv": "dr",
        "lane": "ln", "court": "ct", "crt": "ct",
        "place": "pl", "square": "sq", "parkway": "pkwy",
        "highway": "hwy", "terrace": "ter", "circle": "cir",
        "building": "bldg", "floor": "fl", "flr": "fl",
        "suite": "ste", "apartment": "apt",
        "centre": "center", "ctr": "center",
        "north": "n", "south": "s", "east": "e", "west": "w",
    }
    _MISSING_RAW = frozenset({"", "nan", "null", "n/a", "none", "-"})

    def clean_one(self, raw: str | None) -> tuple[str | None, list[str] | None]:
        if raw is None or raw.strip().lower() in self._MISSING_RAW:
            return None, None
        s = unidecode(unicodedata.normalize("NFKC", raw)).lower()
        s = self._ORD_RE.sub(r"\1", s)
        s = self._PUNCT_RE.sub(" ", s)
        toks = []
        for t in s.split():
            if t.isdigit():
                toks.append(t.lstrip("0") or "0")
            else:
                toks.append(self.STREET_MAP.get(t, t))
        if not toks:
            return None, None
        return " ".join(toks), sorted(set(toks))

    def build_cache(self, values: list[str | None]) -> dict[str | None, tuple[str | None, list[str] | None]]:
        return {v: self.clean_one(v) for v in set(values)}


class CityNormalizer:
    """Vocabulary-based city/address swap fix and unambiguous 3-letter code expansion."""

    _PUNCT_RE = re.compile(r"[^a-z0-9\s]")

    def __init__(self, vocab: VocabularyLearner) -> None:
        self.vocab = vocab
        self.swap_count = 0
        self.expand_count = 0

    @classmethod
    def _norm_str(cls, raw: str | None) -> str | None:
        if raw is None:
            return None
        s = unidecode(unicodedata.normalize("NFKC", raw)).lower()
        s = " ".join(cls._PUNCT_RE.sub(" ", s).split())
        return s or None

    def _is_known_city_token(self, s: str | None) -> bool:
        if s is None:
            return False
        return (s in self.vocab.city_vocab) or (len(s) == 3 and s.isalpha())

    def clean_pair(self, city_raw: str | None, addr_raw: str | None) -> tuple[str | None, str | None, bool]:
        c = self._norm_str(city_raw)
        a = self._norm_str(addr_raw)
        did_swap = False
        if not self._is_known_city_token(c) and a in self.vocab.city_vocab:
            c, a = a, c
            did_swap = True
            self.swap_count += 1
        if c in self.vocab.city_code_map:
            c = self.vocab.city_code_map[c]
            self.expand_count += 1
        return c, a, did_swap


class DateNormalizer:
    """Multi-format date parser producing year, candidate MM-DD readings, and precision."""

    MONTHS = {
        "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
        "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6,
        "jul": 7, "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
        "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
    }
    _RE_Y = re.compile(r"^(\d{4})$")
    _RE_YMD = re.compile(r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})$")
    _RE_DMY_NUM = re.compile(r"^(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})$")
    _RE_D_MON_Y = re.compile(r"^(\d{1,2})[\s,-]+([A-Za-z]+)[\s,-]+(\d{4})$")
    _RE_MON_D_Y = re.compile(r"^([A-Za-z]+)[\s,-]+(\d{1,2})[\s,-]+(\d{4})$")
    _MISSING_RAW = frozenset({"", "nan", "null", "n/a", "none", "-"})

    def __init__(self, cfg: CleanConfig, slash_convention: str = "MIXED") -> None:
        self.cfg = cfg
        self.slash_convention = slash_convention
        self.unparsed: list[str] = []

    def _valid_date(self, y: int, m: int, d: int) -> str | None:
        if not (self.cfg.min_year <= y <= self.cfg.max_year):
            return None
        try:
            date(y, m, d)
            return f"{m:02d}-{d:02d}"
        except ValueError:
            return None

    def clean_one(self, raw: str | None) -> tuple[int | None, list[str] | None, str | None]:
        if raw is None or raw.strip().lower() in self._MISSING_RAW:
            return None, None, None
        s = raw.strip()
        if m := self._RE_Y.match(s):
            y = int(m.group(1))
            return (y, None, "year") if self.cfg.min_year <= y <= self.cfg.max_year else (None, None, None)
        if m := self._RE_YMD.match(s):
            y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
            md = self._valid_date(y, mo, d)
            return (y, [md], "full") if md else (None, None, None)
        if m := self._RE_D_MON_Y.match(s):
            d, mon_s, y = int(m.group(1)), m.group(2).lower(), int(m.group(3))
            mo = self.MONTHS.get(mon_s)
            md = self._valid_date(y, mo, d) if mo else None
            return (y, [md], "full") if md else (None, None, None)
        if m := self._RE_MON_D_Y.match(s):
            mon_s, d, y = m.group(1).lower(), int(m.group(2)), int(m.group(3))
            mo = self.MONTHS.get(mon_s)
            md = self._valid_date(y, mo, d) if mo else None
            return (y, [md], "full") if md else (None, None, None)
        if m := self._RE_DMY_NUM.match(s):
            a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
            readings = set()
            if self.slash_convention in ("DMY", "MIXED"):
                if md := self._valid_date(y, b, a):
                    readings.add(md)
            if self.slash_convention in ("MDY", "MIXED"):
                if md := self._valid_date(y, a, b):
                    readings.add(md)
            return (y, sorted(readings), "full") if readings else (None, None, None)
        self.unparsed.append(s)
        return None, None, None

    def build_cache(self, values: list[str | None]) -> dict:
        return {v: self.clean_one(v) for v in set(values)}


class JurisdictionNormalizer:
    """Uppercases, normalizes country variants, and validates 2-letter codes."""

    VARIANTS = {"UK": "GB", "EL": "GR"}
    _MISSING_RAW = frozenset({"", "nan", "null", "n/a", "none", "-"})

    def clean_one(self, raw: str | None) -> str | None:
        if raw is None or raw.strip().lower() in self._MISSING_RAW:
            return None
        s = self.VARIANTS.get(raw.strip().upper(), raw.strip().upper())
        return s if (len(s) == 2 and s.isascii() and s.isalpha()) else None

    def build_cache(self, values: list[str | None]) -> dict[str | None, str | None]:
        return {v: self.clean_one(v) for v in set(values)}


class RecordNormalizer:
    """Applies all field normalizers to a register DataFrame using unique-value caching."""

    def __init__(
        self,
        cfg: CleanConfig,
        vocab: VocabularyLearner,
        enable_os_fix: bool = True,
        joined_suffix_map: dict[str, tuple[str, str]] | None = None,
    ) -> None:
        self.cfg = cfg
        self.vocab = vocab
        self.null_cleaner = MissingValueCleaner(cfg)
        self.name_norm = NameNormalizer(enable_os_fix=enable_os_fix, joined_suffix_map=joined_suffix_map)
        self.addr_norm = AddressNormalizer()
        self.jur_norm = JurisdictionNormalizer()

    def transform(self, df: pl.DataFrame, slash_convention: str = "MIXED") -> tuple[pl.DataFrame, dict]:
        t0 = time.perf_counter()
        cols = ["name", "jurisdiction", "city", "address_line", "incorporated", "registry_ref"]
        clean_df = df.select([self.null_cleaner.sanitize_series(pl.col(c)).alias(c) for c in cols])

        name_vals = clean_df["name"].to_list()
        ncache = self.name_norm.build_cache(name_vals)
        nm_res = [ncache[v] for v in name_vals]

        city_normer = CityNormalizer(self.vocab)
        city_vals = clean_df["city"].to_list()
        addr_vals = clean_df["address_line"].to_list()
        pair_cache = {p: city_normer.clean_pair(*p) for p in set(zip(city_vals, addr_vals))}
        swapped = [pair_cache[p] for p in zip(city_vals, addr_vals)]
        swapped_cities = [p[0] for p in swapped]
        post_swap_addrs = [
            (c_raw if did_swap else a_raw)
            for c_raw, a_raw, (_, _, did_swap) in zip(city_vals, addr_vals, swapped)
        ]
        acache = self.addr_norm.build_cache(post_swap_addrs)
        ad_res = [acache[v] for v in post_swap_addrs]

        date_normer = DateNormalizer(self.cfg, slash_convention=slash_convention)
        inc_vals = clean_df["incorporated"].to_list()
        dcache = date_normer.build_cache(inc_vals)
        dt_res = [dcache[v] for v in inc_vals]

        jur_vals = clean_df["jurisdiction"].to_list()
        jcache = self.jur_norm.build_cache(jur_vals)
        jur_res = [jcache[v] for v in jur_vals]

        out = df.with_columns(
            pl.Series("name_norm", [r[0] for r in nm_res], dtype=pl.Utf8),
            pl.Series("name_core", [r[1] for r in nm_res], dtype=pl.Utf8),
            pl.Series("legal_suffix_norm", [r[2] for r in nm_res], dtype=pl.Utf8),
            pl.Series("name_nospace_norm", [r[3] for r in nm_res], dtype=pl.Utf8),
            pl.Series("name_sorted_norm", [r[4] for r in nm_res], dtype=pl.Utf8),
            pl.Series("name_tokens_norm", [r[5] for r in nm_res], dtype=pl.List(pl.Utf8)),
            pl.Series("address_norm", [r[0] for r in ad_res], dtype=pl.Utf8),
            pl.Series("address_tokens_norm", [r[1] for r in ad_res], dtype=pl.List(pl.Utf8)),
            pl.Series("city_norm", swapped_cities, dtype=pl.Utf8),
            pl.Series("incorporated_year_norm", [r[0] for r in dt_res], dtype=pl.Int32),
            pl.Series("incorporated_md_norm", [r[1] for r in dt_res], dtype=pl.List(pl.Utf8)),
            pl.Series("incorporated_precision_norm", [r[2] for r in dt_res], dtype=pl.Utf8),
            pl.Series("jurisdiction_norm", jur_res, dtype=pl.Utf8),
            clean_df["registry_ref"].alias("registry_ref_norm"),
        )
        stats = {
            "seconds": round(time.perf_counter() - t0, 3),
            "city_swaps": city_normer.swap_count,
            "city_expands": city_normer.expand_count,
            "unparsed_date_count": len(date_normer.unparsed),
        }
        return out, stats
