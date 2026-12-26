#!/usr/bin/env python3
"""Train the 256x256 MobileNetV2 cat classifier and log run-over-run progression.

Splits strictly by calendar day, balances classes + day/night lighting, tracks
overall macro-F1 alongside Day vs. Night accuracy and Night empty-bed specificity,
and appends each run to training/runs/history.jsonl.

Usage:
    uv run python train.py
    uv run python train.py --allow-unverified --epochs 12 --note "baseline-s3-plus-night1"
"""
import argparse
from collections import Counter
import csv
from datetime import datetime
import json
import os
import random
import sys

import numpy as np
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from dataset_utils import (
    CLASSES,
    CLASS_TO_IDX,
    IMG_SIZE,
    format_dataset_summary,
    load_manifest,
    split_by_date,
    subsample_naps,
)
from model import CatClassifier, build_transforms

TRAINING_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(TRAINING_DIR, "data")
MANIFEST_PATH = os.path.join(DATA_DIR, "manifest.csv")
RUNS_DIR = os.path.join(TRAINING_DIR, "runs")
HISTORY_PATH = os.path.join(RUNS_DIR, "history.jsonl")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class CatDataset(Dataset):
    def __init__(self, rows, data_dir, transform):
        self.rows = rows
        self.data_dir = data_dir
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        path = os.path.join(self.data_dir, row["rel_path"])
        with Image.open(path) as img:
            img = img.convert("RGB")
            x = self.transform(img)
        y = CLASS_TO_IDX[row["label"]]
        return x, y, idx


def build_balanced_sampler(train_rows):
    """Inverse-frequency weights over (label, lighting) so night/minority buckets aren't drowned out."""
    bucket_counts = Counter((r["label"], r.get("lighting", "day")) for r in train_rows)
    weights = [1.0 / bucket_counts[(r["label"], r.get("lighting", "day"))] for r in train_rows]
    return WeightedRandomSampler(weights, num_samples=len(train_rows), replacement=True)


def evaluate(model, loader, rows, device):
    model.eval()
    y_true, y_pred, probs_all, indices = [], [], [], []
    with torch.no_grad():
        for x, y, idx in loader:
            logits = model(x.to(device))
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)
            y_true.extend(y.numpy().tolist())
            y_pred.extend(preds.tolist())
            probs_all.extend(probs.tolist())
            indices.extend(idx.numpy().tolist())

    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)
    acc = float((y_true_arr == y_pred_arr).mean()) if len(y_true) else 0.0
    present_labels = sorted(set(y_true))
    macro_f1 = float(f1_score(y_true, y_pred, labels=present_labels, average="macro", zero_division=0)) if present_labels else 0.0
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES)))).tolist()

    # Slice metrics by day vs. night, plus night empty-bed ("neither") specificity.
    day_idx = [i for i, r_i in enumerate(indices) if rows[r_i].get("lighting", "day") == "day"]
    night_idx = [i for i, r_i in enumerate(indices) if rows[r_i].get("lighting", "day") == "night"]
    night_neither_idx = [i for i in night_idx if y_true[i] == CLASS_TO_IDX["neither"]]

    def slice_acc(idxs):
        if not idxs:
            return None
        return float(np.mean([y_true[i] == y_pred[i] for i in idxs]))

    details = []
    for i, r_i in enumerate(indices):
        row = rows[r_i]
        details.append({
            "filename": row["filename"],
            "date": row.get("date", ""),
            "lighting": row.get("lighting", "day"),
            "true_label": CLASSES[y_true[i]],
            "pred_label": CLASSES[y_pred[i]],
            "confidence": round(float(max(probs_all[i])), 4),
            "correct": y_true[i] == y_pred[i],
        })

    return {
        "n_val": len(y_true),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "day_accuracy": round(slice_acc(day_idx), 4) if day_idx else None,
        "day_n": len(day_idx),
        "night_accuracy": round(slice_acc(night_idx), 4) if night_idx else None,
        "night_n": len(night_idx),
        "night_neither_acc": round(slice_acc(night_neither_idx), 4) if night_neither_idx else None,
        "night_neither_n": len(night_neither_idx),
        "confusion_matrix": cm,
        "predictions": details,
    }


def format_confusion_matrix(cm):
    header = "true \\ pred | " + " ".join(f"{c:>8s}" for c in CLASSES)
    lines = [header, "-" * len(header)]
    for i, c in enumerate(CLASSES):
        vals = " ".join(f"{cm[i][j]:8d}" for j in range(len(CLASSES)))
        lines.append(f"{c:>11s} | {vals}")
    return "\n".join(lines)


def print_history(history_path, limit=10):
    if not os.path.exists(history_path):
        return
    with open(history_path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    if not records:
        return
    print("\nTraining Progression (recent runs):")
    print("  run_id          | train/val | acc    | macroF1 | dayAcc | nightAcc | nightEmpty | note")
    print("  " + "-" * 92)
    for r in records[-limit:]:
        day_s = f"{r['day_accuracy']*100:5.1f}%" if r.get("day_accuracy") is not None else "   n/a"
        night_s = f"{r['night_accuracy']*100:6.1f}%" if r.get("night_accuracy") is not None else "    n/a"
        empty_s = f"{r['night_neither_acc']*100:8.1f}%" if r.get("night_neither_acc") is not None else "      n/a"
        print(
            f"  {r['run_id']:15s} | {r['n_train']:4d}/{r['n_val']:<4d} | "
            f"{r['accuracy']*100:5.1f}% | {r['macro_f1']*100:6.1f}% | "
            f"{day_s} | {night_s}  | {empty_s}  | {r.get('note', '')}"
        )


def main():
    parser = argparse.ArgumentParser(description="Train Cat Finder MobileNetV2 classifier.")
    parser.add_argument("--manifest", default=MANIFEST_PATH)
    parser.add_argument("--allow-unverified", action="store_true", help="Include auto-labeled (unverified) rows")
    parser.add_argument("--max-per-hour", type=int, default=10, help="Cap frames per (date, hour, label, lighting)")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true", help="Train from random weights (offline tests)")
    parser.add_argument("--note", default="", help="Optional label stored in runs/history.jsonl")
    args = parser.parse_args()

    set_seed(args.seed)
    all_rows = load_manifest(args.manifest)
    if not all_rows:
        raise SystemExit(f"Manifest not found or empty: {args.manifest}. Run collect_dataset.py first.")

    print(format_dataset_summary(all_rows))
    print()

    usable = []
    skipped_corrupt = 0
    for r in all_rows:
        if r.get("label") not in CLASSES:
            continue
        if not args.allow_unverified and str(r.get("verified", "")).lower() != "true":
            continue
        full_path = os.path.join(DATA_DIR, r["rel_path"])
        if not os.path.isfile(full_path):
            continue
        try:
            with Image.open(full_path) as img:
                img.verify()
        except Exception as e:
            skipped_corrupt += 1
            print(f"Warning: skipping corrupt image {r['rel_path']}: {e}")
            continue
        usable.append(r)
    if skipped_corrupt:
        print(f"Skipped {skipped_corrupt} corrupt image(s) before split.")

    if len(usable) < 10:
        hint = "" if args.allow_unverified else " (pass --allow-unverified to run a baseline before manual review)"
        raise SystemExit(f"Only {len(usable)} usable training images found{hint}.")

    deduped = subsample_naps(usable, max_per_hour=args.max_per_hour, seed=args.seed)
    train_rows, val_rows = split_by_date(deduped, val_fraction=args.val_fraction, seed=args.seed)
    if not val_rows:
        raise SystemExit("Need images from at least 2 distinct dates to create a date-grouped validation split.")

    train_counts = Counter((r["label"], r.get("lighting", "day")) for r in train_rows)
    val_counts = Counter((r["label"], r.get("lighting", "day")) for r in val_rows)
    print(f"Split (by calendar day): train={len(train_rows)} {dict(train_counts)}")
    print(f"                         val  ={len(val_rows)} {dict(val_counts)}")

    device = pick_device()
    print(f"Device: {device} | IMG_SIZE={IMG_SIZE}")

    train_ds = CatDataset(train_rows, DATA_DIR, build_transforms(train=True))
    val_ds = CatDataset(val_rows, DATA_DIR, build_transforms(train=False))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=build_balanced_sampler(train_rows), num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = CatClassifier(num_classes=len(CLASSES), pretrained=not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(RUNS_DIR, run_id)
    os.makedirs(run_dir, exist_ok=True)

    best_f1 = -1.0
    best_metrics = None
    best_path = os.path.join(run_dir, "best_model.pt")

    def run_stage(stage_name, epochs, lr, freeze_backbone):
        nonlocal best_f1, best_metrics
        for p in model.features.parameters():
            p.requires_grad = not freeze_backbone
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

        for epoch in range(1, epochs + 1):
            model.train()
            losses = []
            for x, y, _ in train_loader:
                optimizer.zero_grad()
                out = model(x.to(device))
                loss = criterion(out, y.to(device))
                loss.backward()
                optimizer.step()
                losses.append(float(loss.item()))
            scheduler.step()

            metrics = evaluate(model, val_loader, val_rows, device)
            marker = ""
            if metrics["macro_f1"] >= best_f1:
                best_f1 = metrics["macro_f1"]
                best_metrics = metrics
                torch.save({
                    "state_dict": model.state_dict(),
                    "classes": list(CLASSES),
                    "img_size": IMG_SIZE,
                    "run_id": run_id,
                    "metrics": {k: v for k, v in metrics.items() if k != "predictions"},
                }, best_path)
                marker = " *"
            print(
                f"[{stage_name} {epoch:02d}/{epochs:02d}] loss={np.mean(losses):.4f} "
                f"val_acc={metrics['accuracy']*100:5.1f}% macro_f1={metrics['macro_f1']*100:5.1f}%{marker}",
                flush=True,
            )

    if args.warmup_epochs > 0:
        run_stage("warmup", args.warmup_epochs, args.head_lr, freeze_backbone=True)
    if args.epochs > 0:
        run_stage("finetune", args.epochs, args.lr, freeze_backbone=False)

    print(f"\nBest validation result (saved to {best_path}):")
    print(f"  Accuracy: {best_metrics['accuracy']*100:.1f}% | Macro-F1: {best_metrics['macro_f1']*100:.1f}%")
    if best_metrics["day_accuracy"] is not None:
        print(f"  Day accuracy ({best_metrics['day_n']}): {best_metrics['day_accuracy']*100:.1f}%")
    if best_metrics["night_accuracy"] is not None:
        print(f"  Night accuracy ({best_metrics['night_n']}): {best_metrics['night_accuracy']*100:.1f}%")
    if best_metrics["night_neither_acc"] is not None:
        print(f"  Night empty-bed specificity ({best_metrics['night_neither_n']}): {best_metrics['night_neither_acc']*100:.1f}%")
    print()
    print(format_confusion_matrix(best_metrics["confusion_matrix"]))

    # Persist run artifacts for reproducibility and comparison.
    with open(os.path.join(run_dir, "split.json"), "w", encoding="utf-8") as f:
        json.dump({
            "train": [r["filename"] for r in train_rows],
            "val": [r["filename"] for r in val_rows],
        }, f, indent=2)

    with open(os.path.join(run_dir, "val_predictions.csv"), "w", newline="", encoding="utf-8") as f:
        pred_fields = ["filename", "date", "lighting", "true_label", "pred_label", "confidence", "correct"]
        writer = csv.DictWriter(f, fieldnames=pred_fields)
        writer.writeheader()
        writer.writerows(best_metrics["predictions"])

    summary = {
        "run_id": run_id,
        "note": args.note,
        "allow_unverified": args.allow_unverified,
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "train_buckets": {f"{k[0]}_{k[1]}": v for k, v in train_counts.items()},
        "val_buckets": {f"{k[0]}_{k[1]}": v for k, v in val_counts.items()},
        **{k: v for k, v in best_metrics.items() if k != "predictions"},
    }
    with open(os.path.join(run_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    os.makedirs(RUNS_DIR, exist_ok=True)
    with open(HISTORY_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(summary) + "\n")

    print_history(HISTORY_PATH)


if __name__ == "__main__":
    sys.exit(main())
