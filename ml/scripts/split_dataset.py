#!/usr/bin/env python3
"""Assign leakage-safe train/val/test splits to a manifest (in a copy)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from manifest import (  # noqa: E402
    grouped_stratified_split, read_manifest, split_summary, validate_rows,
    write_manifest,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--out", type=Path, default=None,
                    help="default: <manifest>.split.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratios", default="0.70,0.15,0.15",
                    help="train,val,test ratios")
    args = ap.parse_args()

    ratios = tuple(float(x) for x in args.ratios.split(","))
    if len(ratios) != 3:
        ap.error("--ratios needs three numbers")
    rows = grouped_stratified_split(read_manifest(args.manifest), ratios, args.seed)
    problems = validate_rows(rows)
    if problems:
        for problem in problems:
            print(f"ERROR: {problem}", file=sys.stderr)
        return 1
    out = args.out or args.manifest.with_suffix(".split.csv")
    write_manifest(rows, out)
    print(f"seed={args.seed} ratios={ratios} -> {out}")
    for split, counts in split_summary(rows).items():
        print(f"  {split}: {sum(counts.values())} images, {len(counts)} labels")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
