#!/usr/bin/env python3
"""Format checker for Problem B.

Checks that answers.json is well-formed. It does NOT tell you your score,
and it does not look at whether your verdicts are correct.

    python3 check_format.py answers.json claims.json
"""
import json
import sys

VERDICTS = {"supported", "contradicted", "unverifiable"}
REQUIRED = {"claim_id", "verdict", "confidence", "primary_source", "reasoning"}


def main(answers_path, claims_path):
    problems = []

    try:
        answers = json.load(open(answers_path, encoding="utf-8"))
    except FileNotFoundError:
        print(f"FAIL: no such file: {answers_path}")
        return 1
    except json.JSONDecodeError as e:
        print(f"FAIL: {answers_path} is not valid JSON — {e}")
        return 1

    try:
        claims = json.load(open(claims_path, encoding="utf-8"))
    except FileNotFoundError:
        print(f"FAIL: no such file: {claims_path}")
        return 1

    if not isinstance(answers, list):
        print("FAIL: answers.json must be a JSON array of objects")
        return 1

    want = [c["claim_id"] for c in claims]
    got = [a.get("claim_id") for a in answers if isinstance(a, dict)]

    for cid in want:
        if cid not in got:
            problems.append(f"missing an answer for {cid}")
    for cid in got:
        if cid not in want:
            problems.append(f"{cid} is not a claim in claims.json")
    dupes = {c for c in got if got.count(c) > 1}
    for c in sorted(dupes):
        problems.append(f"{c} answered more than once")

    for i, a in enumerate(answers):
        where = a.get("claim_id", f"entry {i}") if isinstance(a, dict) else f"entry {i}"
        if not isinstance(a, dict):
            problems.append(f"{where}: not a JSON object")
            continue
        for k in sorted(REQUIRED - set(a)):
            problems.append(f"{where}: missing field {k!r}")
        v = a.get("verdict")
        if v is not None and v not in VERDICTS:
            problems.append(f"{where}: verdict {v!r} must be one of {sorted(VERDICTS)}")
        c = a.get("confidence")
        if c is not None:
            if not isinstance(c, (int, float)) or isinstance(c, bool):
                problems.append(f"{where}: confidence must be a number, got {c!r}")
            elif not (0.34 <= c <= 1.0):
                problems.append(f"{where}: confidence {c} is outside 0.34 to 1.0")
        r = a.get("reasoning")
        if isinstance(r, str) and not r.strip():
            problems.append(f"{where}: reasoning is empty")
        src = a.get("primary_source")
        if v in {"supported", "contradicted"} and isinstance(src, str) and not src.strip():
            problems.append(f"{where}: verdict is {v} but primary_source is empty")

    if problems:
        print(f"FAIL: {len(problems)} problem(s) in {answers_path}\n")
        for p in problems[:30]:
            print("  " + p)
        if len(problems) > 30:
            print(f"  ... and {len(problems) - 30} more")
        return 1

    print(f"OK: {answers_path} is well-formed — {len(answers)} answers.")
    print("This says nothing about whether they are correct.")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2]))
