# Local Cat Finder Model Training & IMX500 Export

Self-contained PyTorch + Sony MCT (`model-compression-toolkit`) + `imx500-converter` pipeline — **no Sony Brain Builder required**. Keeps its own isolated `uv` environment (`training/.venv`) so the main repo's CI stays fast and lightweight.

## Setup

```bash
cd training
uv sync
```

*(For final ONNX → `packerOut.zip` conversion via `imxconv-pt`, OpenJDK 17+ is required on x86_64 Linux: `sudo apt install -y openjdk-17-jre-headless`.)*

## End-to-End Workflow

### 1. Sync & pre-label dataset (safe to re-run as new Pi samples arrive)
Human-verified labels in `training/data/manifest.csv` are never overwritten:

```bash
cd training
uv run python collect_dataset.py --s3-profile audit-readonly --pi-host pi2
# Optional: also import MacBook backup-catbucketimages + catDataRollup JSON:
# uv run python collect_dataset.py --skip-s3 --extra-dir /path/to/backup-catbucketimages --rollup-json /path/to/dynamodb-catDataRollup-2026-10-02.json
```

### 2. Verify labels in a fast local browser UI
Keys: `1`=`neither`, `2`=`checo`, `3`=`tuni`, `4`=`skip`, `Enter`/`Space`=accept auto-label, `z`=undo.

```bash
uv run python review_labels.py --filter night
uv run python review_labels.py --filter unverified
```

### 3. Train & track progression across dataset iterations
Splits strictly by calendar day, balances classes + day/night lighting, and appends every run to `training/runs/history.jsonl`:

```bash
# Verified labels only (recommended for production):
uv run python train.py --note "day+night-v1"

# Quick baseline before finishing manual label verification:
uv run python train.py --allow-unverified --note "baseline-auto-labels"

# Generate interactive HTML progression & dataset-readiness report:
uv run python plot_progress.py
```

### 4. INT8 quantize (Sony MCT) & export for IMX500
Compares FP32 vs. INT8 validation accuracy before exporting ONNX → `packerOut.zip` → `network.rpk`:

```bash
uv run python export_imx500.py --run latest
# Package directly on pi2 via /usr/bin/imx500-package (saves locally without overwriting active model):
uv run python export_imx500.py --run latest --package-pi pi2
```

## Tests

```bash
cd training
uv run pytest -q
```
