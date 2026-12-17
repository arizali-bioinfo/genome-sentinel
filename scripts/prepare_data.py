#!/usr/bin/env python3
"""Rebuild data/splice_junction.csv from the UCI ARFF distribution.

The repository already ships the parsed CSV. Use this only if you want to
regenerate it from an original download of the UCI Molecular Biology
(Splice-junction Gene Sequences) dataset.

    python scripts/prepare_data.py --arff path/to/splice.arff
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path


def parse_arff(path: Path) -> list[tuple[str, str, str]]:
    rows, in_data = [], False
    for line in path.read_text(errors="replace").splitlines():
        line = line.strip()
        if line.lower().startswith("@data"):
            in_data = True
            continue
        if not in_data or not line or line.startswith("%"):
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 62:
            continue
        rows.append((parts[0], "".join(parts[1:-1]).upper(), parts[-1].upper()))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arff", required=True)
    ap.add_argument("--out", default="data/splice_junction.csv")
    a = ap.parse_args()
    rows = parse_arff(Path(a.arff))
    if not rows:
        print("No records parsed — is this the splice ARFF file?")
        return 1
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "sequence", "label"])
        w.writerows(rows)
    print(f"{len(rows)} records -> {out}")
    print("labels:", Counter(r[2] for r in rows))
    print("lengths:", Counter(len(r[1]) for r in rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
