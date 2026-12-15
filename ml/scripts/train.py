#!/usr/bin/env python3
"""Train a tomato leaf classifier from a split manifest CSV.

Example:
  python ml/scripts/train.py \
    --manifest ml/data/plantvillage.split.csv \
    --image-root /path/to/PlantVillage/tomato \
    --config ml/configs/baseline.json \
    --out ml/reports/E0
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from torch import nn
from torch.utils.data import DataLoader

from common import LABEL_ORDER, load_config, load_rows, seed_everything
from dataset import ManifestDataset
from metrics import classification_report, softmax
from model import create_model, parameter_groups


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--image-root", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=Path("ml/configs/baseline.json"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--model")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--num-workers", type=int, default=2)
    return parser.parse_args()


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    y_true, y_pred, probabilities = [], [], []
    for images, targets, _ids in loader:
        logits = model(images.to(device)).detach().cpu().tolist()
        for target, row in zip(targets.tolist(), logits):
            probs = softmax(row)
            y_true.append(int(target))
            y_pred.append(max(range(len(probs)), key=lambda i: probs[i]))
            probabilities.append(probs)
    return y_true, y_pred, probabilities


def class_weights(rows, device):
    counts = Counter(row["label"] for row in rows)
    total = sum(counts.values())
    weights = [total / (len(LABEL_ORDER) * max(counts.get(label, 0), 1)) for label in LABEL_ORDER]
    return torch.tensor(weights, dtype=torch.float32, device=device)


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    if args.epochs:
        config["epochs"] = args.epochs
    if args.batch_size:
        config["batch_size"] = args.batch_size
    if args.model:
        config["model"] = args.model
    if args.no_pretrained:
        config["pretrained"] = False
    seed_everything(int(config["seed"]))

    train_rows = load_rows(args.manifest, "train")
    val_rows = load_rows(args.manifest, "val")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(
        ManifestDataset(train_rows, args.image_root, int(config["input_size"]), train=True),
        batch_size=int(config["batch_size"]), shuffle=True, num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        ManifestDataset(val_rows, args.image_root, int(config["input_size"]), train=False),
        batch_size=int(config["batch_size"]), shuffle=False, num_workers=args.num_workers,
    )

    model = create_model(config["model"], len(LABEL_ORDER), bool(config["pretrained"])).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights(train_rows, device),
        label_smoothing=float(config["label_smoothing"]),
    )
    optimizer = torch.optim.AdamW(parameter_groups(
        model, float(config["lr_backbone"]), float(config["lr_head"]), float(config["weight_decay"])
    ))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(config["epochs"]))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    args.out.mkdir(parents=True, exist_ok=True)
    history = []
    best_f1 = -1.0
    stale = 0
    for epoch in range(1, int(config["epochs"]) + 1):
        started = time.time()
        model.train()
        running_loss = 0.0
        seen = 0
        for images, targets, _ids in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                loss = criterion(model(images), targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item()) * len(targets)
            seen += len(targets)
        scheduler.step()

        y_true, y_pred, _ = predict(model, val_loader, device)
        report = classification_report(y_true, y_pred, LABEL_ORDER)
        row = {
            "epoch": epoch,
            "train_loss": running_loss / max(seen, 1),
            "val_accuracy": report["accuracy"],
            "val_macro_f1": report["macro_f1"],
            "seconds": round(time.time() - started, 2),
        }
        history.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

        if report["macro_f1"] > best_f1:
            best_f1 = report["macro_f1"]
            stale = 0
            torch.save({
                "model_state": model.state_dict(),
                "config": config,
                "labels": LABEL_ORDER,
                "epoch": epoch,
                "val_macro_f1": best_f1,
                "manifest": str(args.manifest),
            }, args.out / "best.pt")
            (args.out / "best_val_report.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        else:
            stale += 1
            if stale >= int(config["patience"]):
                print(f"early stopping after {epoch} epochs")
                break

    (args.out / "history.json").write_text(
        json.dumps({"config": config, "history": history, "best_val_macro_f1": best_f1},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"best val macro F1: {best_f1:.4f}; checkpoint: {args.out / 'best.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
