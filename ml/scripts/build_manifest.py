#!/usr/bin/env python3
"""Build a manifest.csv from a folder-per-label dataset (read-only scan)."""
import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from manifest import build_manifest, validate_rows, write_manifest  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path, help="dataset root with one folder per label")
    ap.add_argument("--source", required=True, help="e.g. plantvillage / plantdoc / field-2026")
    ap.add_argument("--source-url", default="")
    ap.add_argument("--license", default="", help="record the license you verified")
    ap.add_argument("--out", type=Path, default=Path("ml/data/manifest.csv"))
    args = ap.parse_args()

    rows = build_manifest(args.root, args.source, args.source_url, args.license)
    if not rows:
        print("no images found under recognised label folders", file=sys.stderr)
        return 1
    write_manifest(rows, args.out)
    print(f"wrote {len(rows)} rows -> {args.out}")
    for label, n in sorted(Counter(r['label'] for r in rows).items()):
        print(f"  {label}: {n}")
    for problem in validate_rows(rows):
        print(f"  WARNING: {problem}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
