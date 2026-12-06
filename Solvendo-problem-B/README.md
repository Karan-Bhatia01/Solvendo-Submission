# Problem B — The Verifier

This folder contains our submission for **The Verifier**, evaluating 30 geopolitical claims in `claims.json` as of each claim's `as_of` date (`2026-12-04`) using authoritative primary documents.

## Submission Files

- `answers.json` — 30 calibrated verdicts (`supported`, `contradicted`, or `unverifiable`), confidences in `[0.73, 0.96]`, primary source URLs, and one-line reasoning.
- `claims_check.json` — Self-estimated expected correct count (`27.75`) and expected 3-class Brier score (`0.137035`) computed from our own confidences.
- `claims.json` — Input dataset of 30 claims.
- `check_format.py` — Provided format validator.
- `README.md` — This workflow summary.

## Verification Workflow

1. **Setup & Validation (Phase 0):** Defined strict primary-source, `as_of`, and Brier calibration rules and validated all 30 unique claim IDs, fields, and ISO `as_of` dates.
2. **Claim-by-Claim Planning (Phase 1):** Created an isolated verification plan per claim (`c-01` through `c-30`), naming the authoritative issuing body, official domain allowlist, atomic checks, and `as_of` cutoff notes.
3. **Pilot Retrieval (Phase 2):** Executed browser-based primary-source retrieval on `c-01` first, verified verbatim passages and URL logging, and refined rules to track post-`as_of` updates and distinguish States from non-state signatories (such as the EU).
4. **Primary-Document Retrieval (Phase 3):** Retrieved each claim individually in a live browser restricted to official domains (`treaties.un.org`, `legal.un.org`, `digitallibrary.un.org`, `docs.un.org`, `press.un.org`, `disarmament.unoda.org`, `www.wto.org`, `docs.wto.org`, `www.nato.int`, `www.state.gov`, `www.iaea.org`, `www.icc-cpi.int`, `asp.icc-cpi.int`, `kormany.hu`, `magyarkozlony.hu`, `unfccc.int`). Every opened URL was logged before citation, and non-public/restricted records were recorded as explicit gaps rather than filled from memory or secondary news.
5. **Frozen Dossier (Phase 4):** Merged all 30 plans, verbatim primary passages, and gaps into a frozen, SHA-256-hashed dossier with no verdicts.
6. **Multi-Judge Evaluation (Phase 5):** Evaluated the frozen dossier independently across three no-browsing judges (two local fresh-context judges and one external Claude judge).
7. **Aggregation & Final Validation (Phases 6–8):** Combined the three judge outputs (28/30 unanimous; 2-of-3 majority with a `-0.08` confidence penalty on `c-09` and `c-18`), verified every `supported`/`contradicted` `primary_source` against the fetch log, enforced `0.34 <= confidence < 1.0`, computed `claims_check.json`, and skimmed all `unverifiable` and low-confidence claims before finalizing.

## Calibration & Scoring Summary

- **Verdict distribution:** `12 supported`, `12 contradicted`, `6 unverifiable`.
- **Self-estimated metrics (`claims_check.json`):**
  - `expected_correct`: `27.75` (sum of per-claim confidences)
  - `expected_brier`: `0.137035` (mean of $c \cdot 1.5(1-c)^2 + (1-c)[(1-\frac{1-c}{2})^2 + c^2 + (\frac{1-c}{2})^2]$)

## Validation

Run the provided format checker from this directory:

```bash
python check_format.py answers.json claims.json
```
