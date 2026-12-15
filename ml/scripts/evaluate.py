#!/usr/bin/env python3
"""Evaluate a checkpoint and write JSON + Markdown reports and predictions."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from torch.utils.data import DataLoader

from common import LABEL_ORDER, load_rows
from dataset import ManifestDataset
from metrics import (
    classification_report,
    expected_calibration_error,
    rejection_summary,
    softmax,
    top_k_accuracy,
)
from model import create_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--image-root", required=True, type=Path)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--threshold", type=float, default=0.60)
    parser.add_argument("--margin", type=float, default=0.10)
    return parser.parse_args()


def markdown_report(report: dict, extra: dict) -> str:
    lines = [
        "# Evaluation report", "",
        f"- Samples: {report['samples']}",
        f"- Accuracy: {report['accuracy']:.4f}",
        f"- Macro F1: {report['macro_f1']:.4f}",
        f"- Top-3 accuracy: {extra['top3_accuracy']:.4f}",
        f"- ECE: {extra['ece']:.4f}",
        f"- Rejection coverage: {extra['rejection']['coverage']:.4f}",
        f"- Accepted accuracy: {extra['rejection']['accepted_accuracy']:.4f}",
        f"- Mean latency: {extra['mean_latency_ms']:.2f} ms/image", "",
        "| Label | Precision | Recall | F1 | Support |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for label in report["labels"]:
        item = report["per_class"][label]
        lines.append(
            f"| {label} | {item['precision']:.4f} | {item['recall']:.4f} | "
            f"{item['f1']:.4f} | {item['support']} |"
        )
    lines += ["", "## Confusion matrix", "", "Rows are true labels; columns are predictions.", ""]
    lines.append("| true \\ pred | " + " | ".join(report["labels"]) + " |")
    lines.append("| --- | " + " | ".join("---:" for _ in report["labels"]) + " |")
    for label, row in zip(report["labels"], report["confusion_matrix"]):
        lines.append(f"| {label} | " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    labels = checkpoint.get("labels", LABEL_ORDER)
    rows = load_rows(args.manifest, args.split)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(config["model"], len(labels), pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    loader = DataLoader(
        ManifestDataset(rows, args.image_root, int(config["input_size"]), train=False),
        batch_size=args.batch_size, shuffle=False,
    )

    y_true, y_pred, probabilities, prediction_rows = [], [], [], []
    started = time.perf_counter()
    with torch.no_grad():
        for images, targets, image_ids in loader:
            logits = model(images.to(device)).detach().cpu().tolist()
            for target, image_id, row_logits in zip(targets.tolist(), image_ids, logits):
                probs = softmax(row_logits, temperature=args.temperature)
                ranked = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
                pred = ranked[0]
                y_true.append(int(target)); y_pred.append(pred); probabilities.append(probs)
                prediction_rows.append({
                    "image_id": image_id,
                    "true_label": labels[int(target)],
                    "pred_label": labels[pred],
                    "confidence": f"{probs[pred]:.6f}",
                    "top3": ";".join(f"{labels[i]}:{probs[i]:.6f}" for i in ranked[:3]),
                    "correct": str(pred == int(target)).lower(),
                })
    elapsed = time.perf_counter() - started
    report = classification_report(y_true, y_pred, labels)
    extra = {
        "split": args.split,
        "checkpoint": str(args.checkpoint),
        "manifest": str(args.manifest),
        "temperature": args.temperature,
        "top3_accuracy": top_k_accuracy(y_true, probabilities, k=3),
        "ece": expected_calibration_error(y_true, probabilities),
        "rejection": rejection_summary(y_true, probabilities, args.threshold, args.margin),
        "mean_latency_ms": elapsed * 1000 / max(len(rows), 1),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(
        json.dumps({"metrics": report, "extra": extra}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    (args.out / "report.md").write_text(markdown_report(report, extra), encoding="utf-8")
    with (args.out / "predictions.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(prediction_rows[0].keys()))
        writer.writeheader(); writer.writerows(prediction_rows)
    print(json.dumps({"accuracy": report["accuracy"], "macro_f1": report["macro_f1"], **extra},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
