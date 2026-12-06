#!/usr/bin/env python3
"""Format checker for Problem A.

Checks that matches.csv is well-formed. It does NOT tell you your score,
and it does not look at whether your matches are correct.

    python3 check_format.py matches.csv
"""
import csv
import re
import sys

A_RE = re.compile(r"^A\d{6}$")
B_RE = re.compile(r"^B\d{6}$")


def main(path):
    problems = []
    seen = set()
    rows = 0

    try:
        with open(path, newline="", encoding="utf-8") as f:
            for i, row in enumerate(csv.reader(f), start=1):
                if not row or (len(row) == 1 and not row[0].strip()):
                    continue
                rows += 1
                if i == 1 and row[:2] == ["a_record_id", "b_record_id"]:
                    problems.append(
                        "line 1: looks like a header row. matches.csv must have NO header."
                    )
                    continue
                if len(row) != 2:
                    problems.append(f"line {i}: {len(row)} columns, expected exactly 2")
                    continue
                a, b = row[0].strip(), row[1].strip()
                if not A_RE.match(a):
                    problems.append(f"line {i}: {a!r} is not an A-record id (expected A123456)")
                if not B_RE.match(b):
                    problems.append(f"line {i}: {b!r} is not a B-record id (expected B123456)")
                if (a, b) in seen:
                    problems.append(f"line {i}: duplicate pair {a},{b}")
                seen.add((a, b))
                if len(problems) > 20:
                    problems.append("... stopping after 20 problems")
                    break
    except FileNotFoundError:
        print(f"FAIL: no such file: {path}")
        return 1
    except UnicodeDecodeError as e:
        print(f"FAIL: {path} is not valid UTF-8 ({e})")
        return 1

    if rows == 0:
        print("FAIL: the file is empty")
        return 1

    if problems:
        print(f"FAIL: {len(problems)} problem(s) in {path}\n")
        for p in problems:
            print("  " + p)
        return 1

    print(f"OK: {path} is well-formed — {len(seen):,} unique pairs.")
    print("This says nothing about whether they are correct.")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
