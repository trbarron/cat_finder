#!/usr/bin/env python3
"""Quantize a trained PyTorch checkpoint with Sony MCT (INT8) and export for IMX500.

Pipeline:
  1. Load best_model.pt and wrap with Softmax (matching cat_finder.py probabilities)
  2. Run Sony model-compression-toolkit (MCT) PTQ calibrated on balanced bright+dark frames
  3. Compare FP32 vs INT8 validation accuracy/macro-F1
  4. Export quantized ONNX model
  5. Convert ONNX -> packerOut.zip via imxconv-pt (requires Java JRE)
  6. Optionally package on pi2 via /usr/bin/imx500-package -> network.rpk

Usage:
    uv run python export_imx500.py --run latest
    uv run python export_imx500.py --run latest --package-pi pi2
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

import model_compression_toolkit as mct
import numpy as np
from PIL import Image
from sklearn.metrics import f1_score
import torch
from torch.utils.data import DataLoader

from dataset_utils import CLASSES, IMG_SIZE, load_manifest
from model import CatClassifier, SoftmaxClassifier, build_transforms
from train import CatDataset, DATA_DIR, MANIFEST_PATH, RUNS_DIR

CALIBRATION_LIMIT = 100


def resolve_run_dir(run_arg):
    if run_arg != "latest":
        path = run_arg if os.path.isdir(run_arg) else os.path.join(RUNS_DIR, run_arg)
        if not os.path.isdir(path):
            raise SystemExit(f"Run directory not found: {run_arg}")
        return path
    if not os.path.isdir(RUNS_DIR):
        raise SystemExit(f"No runs found in {RUNS_DIR}. Run train.py first.")
    candidates = sorted(
        d for d in os.listdir(RUNS_DIR)
        if os.path.isdir(os.path.join(RUNS_DIR, d)) and os.path.isfile(os.path.join(RUNS_DIR, d, "best_model.pt"))
    )
    if not candidates:
        raise SystemExit(f"No trained checkpoints found in {RUNS_DIR}.")
    return os.path.join(RUNS_DIR, candidates[-1])


def pick_calibration_rows(train_rows, limit=CALIBRATION_LIMIT):
    """Select balanced calibration images across (label, lighting) buckets."""
    buckets = {}
    for r in train_rows:
        buckets.setdefault((r["label"], r.get("lighting", "day")), []).append(r)
    chosen = []
    per_bucket = max(1, limit // max(1, len(buckets)))
    for key in sorted(buckets):
        items = buckets[key]
        step = max(1, len(items) // per_bucket)
        chosen.extend(items[::step][:per_bucket])
    return chosen[:limit]


def eval_accuracy_f1(model, loader):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y, _ in loader:
            out = model(x)
            y_true.extend(y.numpy().tolist())
            y_pred.extend(out.argmax(dim=1).numpy().tolist())
    acc = float(np.mean(np.array(y_true) == np.array(y_pred))) if y_true else 0.0
    present = sorted(set(y_true))
    f1 = float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)) if present else 0.0
    return acc, f1


def main():
    parser = argparse.ArgumentParser(description="Quantize and export a trained Cat Finder model for IMX500.")
    parser.add_argument("--run", default="latest", help="Run ID under training/runs/ or 'latest'")
    parser.add_argument("--manifest", default=MANIFEST_PATH)
    parser.add_argument("--calib-samples", type=int, default=CALIBRATION_LIMIT)
    parser.add_argument("--tpc-version", default="v1", help="Sony IMX500 TPC version (default: v1)")
    parser.add_argument("--package-pi", default=None, help="SSH host (e.g., pi2) to run /usr/bin/imx500-package")
    args = parser.parse_args()

    run_dir = resolve_run_dir(args.run)
    ckpt_path = os.path.join(run_dir, "best_model.pt")
    split_path = os.path.join(run_dir, "split.json")
    export_dir = os.path.join(run_dir, "imx500_export")
    os.makedirs(export_dir, exist_ok=True)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    base_model = CatClassifier(num_classes=len(CLASSES), pretrained=False)
    base_model.load_state_dict(ckpt["state_dict"])
    base_model.eval()
    full_model = SoftmaxClassifier(base_model).eval()

    manifest_by_name = {r["filename"]: r for r in load_manifest(args.manifest)}
    with open(split_path, "r", encoding="utf-8") as f:
        split = json.load(f)
    train_rows = [manifest_by_name[n] for n in split["train"] if n in manifest_by_name]
    val_rows = [manifest_by_name[n] for n in split["val"] if n in manifest_by_name]

    eval_tf = build_transforms(train=False)
    val_loader = DataLoader(CatDataset(val_rows, DATA_DIR, eval_tf), batch_size=24, shuffle=False)
    fp32_acc, fp32_f1 = eval_accuracy_f1(full_model, val_loader)
    print(f"FP32 validation ({len(val_rows)} imgs): acc={fp32_acc*100:.1f}% macro_f1={fp32_f1*100:.1f}%")

    calib_rows = pick_calibration_rows(train_rows, limit=args.calib_samples)
    print(f"Running Sony MCT INT8 PTQ calibrated on {len(calib_rows)} balanced frames (IMX500 TPC {args.tpc_version})...")

    def representative_dataset_gen():
        for row in calib_rows:
            path = os.path.join(DATA_DIR, row["rel_path"])
            with Image.open(path) as img:
                x = eval_tf(img.convert("RGB")).unsqueeze(0)
            yield [x]

    tpc = mct.get_target_platform_capabilities("pytorch", "imx500", target_platform_version=args.tpc_version)
    quantized_model, _ = mct.ptq.pytorch_post_training_quantization(
        in_module=full_model,
        representative_data_gen=representative_dataset_gen,
        target_platform_capabilities=tpc,
    )

    int8_acc, int8_f1 = eval_accuracy_f1(quantized_model, val_loader)
    print(f"INT8 validation ({len(val_rows)} imgs): acc={int8_acc*100:.1f}% macro_f1={int8_f1*100:.1f}%")

    onnx_path = os.path.join(export_dir, "cat_finder_int8.onnx")
    mct.exporter.pytorch_export_model(
        model=quantized_model,
        save_model_path=onnx_path,
        repr_dataset=representative_dataset_gen,
    )
    print(f"Exported quantized ONNX: {onnx_path}")

    # Convert quantized ONNX -> packerOut.zip using Sony's imxconv-pt (requires Java).
    if not shutil.which("java"):
        print(
            "\nJava runtime not found (required by imxconv-pt). Install OpenJDK 17+ and run:\n"
            f"  sudo apt install -y openjdk-17-jre-headless\n"
            f"  cd training && uv run imxconv-pt -i {onnx_path} -o {export_dir}/converter_out\n"
        )
        return 0

    conv_out = os.path.join(export_dir, "converter_out")
    os.makedirs(conv_out, exist_ok=True)
    cmd = ["imxconv-pt", "-i", onnx_path, "-o", conv_out, "--overwrite-output"]
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    packer_zip = os.path.join(conv_out, "packerOut.zip")
    print(f"Created IMX500 converter package: {packer_zip}")

    if args.package_pi:
        remote_tmp = f"/tmp/imx500_pkg_{os.path.basename(run_dir)}"
        ssh_opts = ["-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3", "-o", "ConnectTimeout=15"]
        subprocess.run(["ssh", *ssh_opts, args.package_pi, f"mkdir -p {remote_tmp}"], check=True)
        subprocess.run(["scp", *ssh_opts, packer_zip, f"{args.package_pi}:{remote_tmp}/packerOut.zip"], check=True)
        # Briefly stop catfinder.service on 512 MB Pi Zero 2 W so imx500-package has ample RAM.
        pkg_cmd = (
            f"trap 'sudo systemctl start catfinder.service >/dev/null 2>&1 || true' EXIT; "
            f"sudo systemctl stop catfinder.service >/dev/null 2>&1 || true; "
            f"imx500-package -i {remote_tmp}/packerOut.zip -o {remote_tmp}/out && "
            f"ls -lh {remote_tmp}/out/network.rpk"
        )
        subprocess.run(["ssh", *ssh_opts, args.package_pi, pkg_cmd], check=True)
        local_rpk = os.path.join(export_dir, "network.rpk")
        subprocess.run(["scp", *ssh_opts, f"{args.package_pi}:{remote_tmp}/out/network.rpk", local_rpk], check=True)
        print(f"Packaged IMX500 network.rpk saved to: {local_rpk}")
        print(
            f"\nTo deploy to {args.package_pi} (keeping a backup):\n"
            f"  ssh {args.package_pi} 'cp -n /home/admin/CatFinder/network.rpk /home/admin/CatFinder/network.rpk.bak'\n"
            f"  scp {local_rpk} {args.package_pi}:/home/admin/CatFinder/network.rpk\n"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
