"""Shared helpers for training and evaluation."""
from __future__ import annotations

import json
import random
from pathlib import Path

from manifest import LABELS, read_manifest, validate_rows

LABEL_ORDER = list(LABELS.keys())
LABEL_TO_INDEX = {label: idx for idx, label in enumerate(LABEL_ORDER)}


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    config.setdefault("model", "mobilenet_v3_large")
    config.setdefault("input_size", 224)
    config.setdefault("seed", 42)
    config.setdefault("epochs", 30)
    config.setdefault("batch_size", 32)
    config.setdefault("lr_backbone", 1e-4)
    config.setdefault("lr_head", 3e-4)
    config.setdefault("weight_decay", 1e-4)
    config.setdefault("label_smoothing", 0.05)
    config.setdefault("patience", 7)
    config.setdefault("pretrained", True)
    return config


def load_rows(manifest: Path, split: str | None = None) -> list[dict[str, str]]:
    rows = read_manifest(manifest)
    problems = validate_rows(rows)
    if problems:
        raise ValueError("manifest validation failed:\n" + "\n".join(problems[:20]))
    if split:
        rows = [row for row in rows if row.get("split") == split]
    if not rows:
        raise ValueError(f"no rows found for split={split!r} in {manifest}")
    return rows


def seed_everything(seed: int) -> None:
    random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
