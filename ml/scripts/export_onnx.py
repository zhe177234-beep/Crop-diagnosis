#!/usr/bin/env python3
"""Export a training checkpoint to ONNX with a dynamic batch axis."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from common import LABEL_ORDER
from model import create_model


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    labels = checkpoint.get("labels", LABEL_ORDER)
    model = create_model(config["model"], len(labels), pretrained=False)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    size = int(config["input_size"])
    dummy = torch.randn(1, 3, size, size)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model, dummy, args.out,
        input_names=["image"], output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=args.opset,
    )
    print(f"exported {args.out} ({args.out.stat().st_size / 1024 / 1024:.2f} MiB)")
    print("labels:", ",".join(labels))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
