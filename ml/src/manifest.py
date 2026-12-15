"""Dataset manifest utilities for Crop-diagnosis.

Stdlib-only on purpose: data governance (inventory, de-duplication,
leakage-safe splitting) should run before any ML framework is installed.
Raw images are never committed; only manifests and configs are.
"""
from __future__ import annotations

import csv
import hashlib
import random
from collections import Counter, defaultdict
from pathlib import Path

LABELS: dict[str, str] = {
    "bacterial_spot": "疑似细菌性斑点病",
    "early_blight": "疑似早疫病",
    "late_blight": "疑似晚疫病",
    "leaf_mold": "疑似叶霉病",
    "septoria_leaf_spot": "疑似斑枯病",
    "spider_mites": "疑似二斑叶螨危害",
    "target_spot": "疑似靶斑病",
    "yellow_leaf_curl_virus": "疑似黄化曲叶病毒病",
    "mosaic_virus": "疑似花叶病毒病",
    "healthy": "未见明显病斑",
}

# Common folder names in public datasets -> canonical label.
LABEL_ALIASES: dict[str, str] = {
    "tomato___bacterial_spot": "bacterial_spot",
    "tomato___early_blight": "early_blight",
    "tomato___late_blight": "late_blight",
    "tomato___leaf_mold": "leaf_mold",
    "tomato___septoria_leaf_spot": "septoria_leaf_spot",
    "tomato___spider_mites_two-spotted_spider_mite": "spider_mites",
    "tomato___target_spot": "target_spot",
    "tomato___tomato_yellow_leaf_curl_virus": "yellow_leaf_curl_virus",
    "tomato___tomato_mosaic_virus": "mosaic_virus",
    "tomato___healthy": "healthy",
}

FIELDS = [
    "image_id", "path", "source_dataset", "source_url", "license", "sha256",
    "perceptual_hash", "crop", "label", "label_zh", "plant_id", "session_id",
    "capture_date", "device", "background_type", "labeler",
    "label_confidence", "split", "notes",
]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SPLITS = ("train", "val", "test")


def canonical_label(name: str) -> str | None:
    key = name.strip().lower().replace(" ", "_").replace("-", "_")
    if key in LABELS:
        return key
    return LABEL_ALIASES.get(key)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(root: Path, source_dataset: str, source_url: str = "",
                   license_name: str = "") -> list[dict[str, str]]:
    """Scan ``root/<label-folder>/*.jpg`` into manifest rows.

    Unknown label folders are skipped (reported by the caller via the
    returned rows' absence); nothing is copied or modified.
    """
    rows: list[dict[str, str]] = []
    for label_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        label = canonical_label(label_dir.name)
        if label is None:
            continue
        for image in sorted(label_dir.rglob("*")):
            if not image.is_file() or image.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            rel = image.relative_to(root).as_posix()
            rows.append({
                **{field: "" for field in FIELDS},
                "image_id": f"{source_dataset}:{rel}",
                "path": rel,
                "source_dataset": source_dataset,
                "source_url": source_url,
                "license": license_name,
                "sha256": sha256_file(image),
                "crop": "tomato",
                "label": label,
                "label_zh": LABELS[label],
                "label_confidence": "source",
            })
    return rows


def write_manifest(rows: list[dict[str, str]], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows({f: row.get(f, "") for f in FIELDS} for row in rows)


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def group_key(row: dict[str, str]) -> str:
    """Leakage unit: same plant/session must never cross splits."""
    return row.get("plant_id") or row.get("session_id") or row["image_id"]


def validate_rows(rows: list[dict[str, str]]) -> list[str]:
    """Return human-readable problems; empty list means clean."""
    problems: list[str] = []
    seen_sha: dict[str, str] = {}
    group_split: dict[str, str] = {}
    for row in rows:
        if row.get("label") not in LABELS:
            problems.append(f"{row.get('image_id')}: unknown label {row.get('label')!r}")
        sha = row.get("sha256", "")
        if sha:
            if sha in seen_sha:
                problems.append(
                    f"duplicate image content: {row['image_id']} == {seen_sha[sha]}")
            seen_sha.setdefault(sha, row["image_id"])
        split = row.get("split", "")
        if split:
            if split not in SPLITS:
                problems.append(f"{row['image_id']}: invalid split {split!r}")
            key = group_key(row)
            if key in group_split and group_split[key] != split:
                problems.append(f"group {key} leaks across splits "
                                f"({group_split[key]} vs {split})")
            group_split.setdefault(key, split)
    return problems


def grouped_stratified_split(
    rows: list[dict[str, str]],
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> list[dict[str, str]]:
    """Assign train/val/test by group, roughly stratified per label.

    Groups are shuffled deterministically, then greedily placed into the
    split furthest below its per-label target, so a plant/session (and
    near-duplicate shots of one leaf) can never straddle splits.
    """
    if abs(sum(ratios) - 1.0) > 1e-9 or any(r < 0 for r in ratios):
        raise ValueError(f"ratios must be non-negative and sum to 1: {ratios}")
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[group_key(row)].append(row)
    by_label: dict[str, list[str]] = defaultdict(list)
    for key, members in groups.items():
        labels = {m["label"] for m in members}
        if len(labels) != 1:
            raise ValueError(f"group {key} has multiple labels: {sorted(labels)}")
        by_label[members[0]["label"]].append(key)

    rng = random.Random(seed)
    assignment: dict[str, str] = {}
    for label, keys in sorted(by_label.items()):
        keys = sorted(keys)
        rng.shuffle(keys)
        total = sum(len(groups[k]) for k in keys)
        targets = [total * r for r in ratios]
        placed = [0, 0, 0]
        for key in keys:
            # Split with the largest remaining deficit (ties -> earlier split).
            idx = max(range(3), key=lambda i: (targets[i] - placed[i], -i))
            assignment[key] = SPLITS[idx]
            placed[idx] += len(groups[key])
    return [{**row, "split": assignment[group_key(row)]} for row in rows]


def split_summary(rows: list[dict[str, str]]) -> dict[str, Counter]:
    summary: dict[str, Counter] = {split: Counter() for split in SPLITS}
    for row in rows:
        if row.get("split") in summary:
            summary[row["split"]][row["label"]] += 1
    return summary
