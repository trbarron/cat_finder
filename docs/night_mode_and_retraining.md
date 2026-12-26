# Night Mode Investigation, Dataset Inventory & Local Retraining Plan

This document captures our December 2026 low-light experiments on the Raspberry Pi AI Camera (IMX500), the exact inventory and gaps in our current dataset, the automated sample collection running on `pi2`, and our local (no Sony Brain Builder) PyTorch + Sony MCT retraining and Night Mode rollout plan.

---

## 1. Key Hardware & Model Findings (`2026-12-21`)

### IMX500 Capabilities
- **IR-cut filter:** The official Raspberry Pi AI Camera (IMX500) has a built-in IR-cut filter, so 850 nm / 940 nm IR illuminators are mostly blocked without hardware modification.
- **Long exposure works natively with on-chip inference:** Once started, `picamera2` exposes `ExposureTime` up to **`105.9 s`** and `AnalogueGain` up to **`22.26×`**, and `imx500.get_outputs()` continues returning valid classifications at multi-second exposures.
- **Auto-exposure ceiling:** Setting `AeEnable=True` with relaxed `FrameDurationLimits` still stays capped at **`33 ms` / `5.99×` gain** in the dark under the stock `/usr/share/libcamera/ipa/rpi/vc4/imx500.json` tuning profile, so low-light operation requires manual exposure (`AeEnable=False`).
- **`XBGR8888` brightness floor:** Picamera2's `"main"` stream is 4-channel `XBGR8888` where the padding channel is always `255`. That adds a `255 / 4 = 63.75` floor to `np.mean(arr)`, which is why dark frames read `~64.3–64.5` and `DARKNESS_THRESHOLD = 69` corresponds to true RGB mean `~7.0 / 255`.

### Empirical Night Sweeps (`scripts/probe_long_exposure.py`, `~0.05 lux`)

| Scene | Exposure / Gain | `raw` mean | True `rgb` | `p95` | Model Scores (`neither` / `checo` / `tuni`) | Visual Quality |
| --- | --- | ---: | ---: | ---: | --- | --- |
| Checo in bed | `33 ms / 5.99×` (baseline) | `64.35` | `0.80` | `4` | `37.9% / 62.1% / 0.0%` | Pitch black |
| Checo in bed | `2.0 s / 16.0×` | `78.24` | `19.32` | `53` | `0.0% / 99.6% / 0.0%` | Clear silhouette |
| **Checo in bed** | **`4.0 s / 16.0×`** | **`90.19`** | **`35.25`** | **`94`** | **`0.0% / 99.6% / 0.0%`** | **Sharp — green collar, ear tufts, bed texture visible** |
| Checo in bed | `4.0 s / 21.8×` | `91.36` | `36.81` | `96` | `0.0% / 99.6% / 0.0%` | More speckle noise for little gain |
| Checo in bed | `8.0 s / 16.0×` | `101.05` | `49.73` | `121` | `0.0% / 99.6% / 0.0%` | Very bright, slow settle |
| Empty bed | `33 ms / 5.99×` (baseline) | `64.35` | `0.79` | `4` | `50.4% / 50.4% / 0.0%` | Pitch black |
| **Empty bed** | **`4.0 s / 16.0×`** | **`91.67`** | **`37.23`** | **`83`** | **`0.0% / 99.6% / 0.0%`** | **Unmistakably empty bed to human eyes** |
| Empty bed | `6.0 s / 16.0×` | `100.44` | `48.92` | `102` | `0.4% / 99.6% / 0.0%` | Unmistakably empty bed to human eyes |

### Why Night Mode Is NOT Enabled Yet
The **camera hardware** produces clean, sharp images at **`4 s @ 16×` gain** with zero added lighting. However, the Nov 2024 `network.rpk` (256×256 RGB, `2.9 MB`, originally created in Sony Brain Builder) was trained only on bright daylight frames (`rgb ≈ 65–110`). Because Checo is a black cat, the model learned a dark-center shortcut and classifies an **empty dimly-lit bed as `checo = 99.6%`**. Enabling Night Mode before retraining would log false Checo work hours all night.

---

## 2. Current Dataset Inventory (`2026-12-21` Audit)

### Existing Sources
1. **MacBook backup (`393` JPGs, `141.7 MB`, `2024-08-31` → `2026-01-02`, `165` unique dates):**
   - Path: `/Users/trb/Desktop/assets/backup-catbucketimages`
   - Matching label backups: `/Users/trb/Documents/Github/aws-audit-backups-2026-10/dynamodb-catDataRollup-2026-10-02.json`
   - Current model backup: `/Users/trb/Documents/homelab-backups/2026-12-18/network.rpk` (`2.9 MB`, exact match to `pi2`)
   - Breakdown by resolution era:
     - **`640×480` IMX500 era (`2024-12-06` → `2026-01-02`, `248` images — 100% matched):** `145 checo`, `95 tuni`, `8 none`, `0 neither` (3 files on `2026-01-02` overlap with S3).
     - **`4608×2592` pre-IMX500 era (`2024-08-31` → `2024-11-21`, `145` images):** `100` generic ImageNet cat labels (`Siamese`, `Egyptian`, etc.), `9 checo/tuni`, `36` unmatched/null. Different 16:9 framing — inspect before deciding whether to include.
2. **S3 bucket `s3://catbucketimages/` (`241` JPGs, `2026-01-02` → `2026-12-21`, `156` unique dates across all 12 months of 2026):**
   - All `640×480` IMX500 captures (`08:00–22:00` MT), cross-referenced with `s3://catbucketimages/catdata-archive/`:
   - `134 tuni`, `63 checo`, `22 none`, `22 <unmatched>` (mostly first-frame button presses or today/yesterday still in `catData`), `0 neither`.
3. **Combined deduplicated IMX500 `640×480` daytime pool today:**
   - **`checo` (day):** `205` labeled images (`145 + 63 - 3` overlap)
   - **`tuni` (day):** `229` labeled images (`95 + 134`)
   - **`neither` (day):** `0` (button presses skip bright `neither` — now being collected via `COLLECT_DAY_NEITHER_SAMPLES=1`)
   - **`none` (dark 33 ms):** `30` (skip for training; not usable low-light frames)
   - **`<unmatched>` (2026):** `22` (quick manual review)
4. **Pi (`pi2`) active training-sample collectors:**
   - `/home/admin/CatFinder/night_samples/` — ongoing `4 s @ 16×` dark frames (empty bed, Checo, Tuni overnight).
   - `/home/admin/CatFinder/day_neither_samples/` — ongoing daytime empty-bed (`neither`) frames across morning, midday, afternoon, and dusk.
   - `/home/admin/CatFinder/long_exposure_samples/` — initial `2026-12-21` sweep frames.

### Dataset Size & Quality Targets (Fixed-Camera 3-Class Transfer Learning)

Because the camera is fixed and we fine-tune a pretrained backbone (MobileNetV2), **diversity across days, lighting, blankets, and poses matters much more than raw frame count**:

| Class / Bucket | Minimum Viable | Solid Production Target | Current Status |
| --- | ---: | ---: | --- |
| `checo` (day) | 100 | **200–350** | **205** across ~2 years (strong; verify labels) |
| `tuni` (day) | 100 | **200–350** | **229** across ~2 years (strong; verify labels) |
| `neither` (day) | 100 | **200–300** | **0** → ~3–4 days via `COLLECT_DAY_NEITHER_SAMPLES=1` |
| `checo` (night `4 s @ 16×`) | 30–50 | **100–150** | Collecting now via `COLLECT_NIGHT_SAMPLES=1` |
| `tuni` (night `4 s @ 16×`) | 30–50 | **100–150** | Collecting now via `COLLECT_NIGHT_SAMPLES=1` |
| `neither` (night `4 s @ 16×`) | 50 | **150–200** | Collecting now (`12+` on night 1 already) |
| **Total curated dataset** | **~450–500** | **~1,000–1,500** | **~434 labeled day + growing night & day-neither** |

**Curation rules:**
- **Always visually verify auto-labels** before training (archive labels came from the old model; a quick pass catches old mistakes before they get baked into the new model).
- **Split 80% train / 20% val by calendar day** (never randomly across consecutive frames from the same nap, which leaks near-duplicates into validation).
- **Subsample long naps** when pulling `night_samples/` (keep at most ~5–10 frames per uninterrupted multi-hour nap so one night doesn't dominate the training loss).

---

## 3. Active Sample Collection on `pi2`

Both collectors are opt-in via `/home/admin/CatFinder/.env` and **never write to DynamoDB or S3**:

```bash
COLLECT_NIGHT_SAMPLES=1
COLLECT_DAY_NEITHER_SAMPLES=1
```

| Collector | Directory on `pi2` | Trigger | Cadence | Hard Cap | Exposure |
| --- | --- | --- | --- | --- | --- |
| Night samples | `night_samples/` | `label == "none"` (dark) | 1 / 5 min (`300 s`) | `1,000` files (~45 MB) | `4 s @ 16×`, auto-restores 30 fps Day Mode |
| Day `neither` samples | `day_neither_samples/` | `label == "neither"` (bright) | 1 / 15 min (`900 s`) | `500` files (~20 MB) | Normal Day Mode (30 fps auto) |

### Labeled Night Burst (When a Cat Is in the Bed in the Dark)
The passive collector saves unlabeled frames. When you know who is in the bed, a burst
captures 7 labeled frames (2–6 s @ 12–16×) in ~5 min. It stops `catfinder.service`
for the burst and starts it again on exit, even if the burst fails:

```bash
ssh pi2 'cd /home/admin/CatFinder && python3 scripts/probe_long_exposure.py --burst tuni'   # or checo / neither
```

Files land in `long_exposure_samples/<timestamp>_<label>/` named
`<timestamp>_<label>_night_<exposure>.jpg`. `training/collect_dataset.py --pi-host pi2`
pulls them with that label pre-filled (unverified, so a quick `review_labels.py` grid
pass can catch a cat that left mid-burst).

### Pull Collected Samples Off `pi2`
`training/collect_dataset.py --pi-host pi2` syncs all three folders into the training manifest. To copy them by hand instead:
```bash
mkdir -p ./night_samples ./day_neither_samples
rsync -avz pi2:/home/admin/CatFinder/night_samples/ ./night_samples/
rsync -avz pi2:/home/admin/CatFinder/day_neither_samples/ ./day_neither_samples/
```

### Turn Off Collection Once Dataset Is Complete
```bash
ssh pi2 'cd /home/admin/CatFinder && \
  sed -i "s/^COLLECT_NIGHT_SAMPLES=.*/COLLECT_NIGHT_SAMPLES=0/; s/^COLLECT_DAY_NEITHER_SAMPLES=.*/COLLECT_DAY_NEITHER_SAMPLES=0/" .env && \
  sudo systemctl restart catfinder.service'
```

---

## 4. Local Open-Source Retraining Pipeline (No Sony Brain Builder)

We will build a reproducible, self-contained PyTorch + Sony MCT training pipeline directly in this repo (no cloud vendor lock-in):

1. **Dataset assembly & fast label verification:**
   - Merge MacBook `backup-catbucketimages` (`640×480` set) + `s3://catbucketimages/` + `pi2` `night_samples/` + `day_neither_samples/`.
   - Auto-pre-label from archives, deduplicate near-identical nap frames, and verify labels via a lightweight local review UI into `dataset/{train,val}/{neither,checo,tuni}` (split by calendar day).
2. **PyTorch training (`256×256 RGB`, MobileNetV2):**
   - Fine-tune `torchvision.models.mobilenet_v2` with a 3-class head (`neither`, `checo`, `tuni`) and baked-in `Softmax` (matching `cat_finder.py`'s existing output contract).
   - Augmentations: horizontal flip, mild affine/crop, `ColorJitter`, random gamma/brightness shifts, and light Gaussian noise to cover dusk/night lighting smoothly.
   - Balanced sampling across `(class, day/night)` buckets; trains in ~3–5 minutes on MacBook Apple Silicon (`mps`) or CPU/Colab.
3. **INT8 quantization & IMX500 packaging (Sony open-source CLI toolchain):**
   - Quantize with Sony's **`model-compression-toolkit` (`mct`)** using ~100 balanced bright + dark calibration frames → quantized `.onnx`.
   - Convert on x86_64 Linux using **`imx500-converter[pt]` (`imxconv-pt`)** → `packerOut.zip`.
   - Package on `pi2` with `/usr/bin/imx500-package -i packerOut.zip -o out/` → `network.rpk`.
4. **Validation & adaptive Day/Night rollout:**
   - Keep `network.rpk.bak` on `pi2`, verify confusion matrix on held-out day + night frames (especially confirming empty dark bed → `neither` and separating `checo` vs. `tuni` at `4 s @ 16×`).
   - Enable TLA+-verified Adaptive Day/Night exposure in `cat_finder.py` (`ADAPTIVE_NIGHT_MODE=1`):
     - **Day Mode (`AeEnable=True`, 30 fps):** enters Night Mode at rung 2 (`0.5 s @ 12×`) after `2` consecutive dark cycles (`rgb_mean < 10.0`) with a `2`-cycle mode cooldown.
     - **Night Mode (`AeEnable=False`, 7-rung ladder `0.25 s @ 8×` → `12 s @ 12×` targeting `rgb_mean ∈ [22, 75]`):** stays settled in Night Mode with zero per-cycle settle overhead; steps up/down 1 rung as ambient shifts; exits immediately back to Day Mode on blowout (`rgb_mean >= 150` or `p95 >= 245`) when lights turn on; falls back to `"none"` if `rgb_mean < 4` even at max rung; pings `sd_notify("WATCHDOG=1")` during settles so systemd `WatchdogSec=600` is never threatened.
   - Disable `COLLECT_NIGHT_SAMPLES=0` and `COLLECT_DAY_NEITHER_SAMPLES=0` once all night buckets are strong (or keep `COLLECT_NIGHT_SAMPLES=1` alongside `ADAPTIVE_NIGHT_MODE=1` — `capture_adaptive_night_sample` captures directly from the active night rung without changing camera controls).

---

## 5. Formal Verification (TLA+) & Property-Based Testing (Hypothesis)

- **[specs/RollupProtocol.tla](/home/trb/gh/cat_finder/specs/RollupProtocol.tla):** Models the nightly `ChecoCleanUpDB` archive → rollup-summary → `catData` delete protocol concurrently with `checoRestEndpointDetails` reads and `checoRestEndpoint` cache. TLC proved a real double-counting window when a read landed between writing the summary and deleting raw `catData` rows, and verified our `summarized_dates` deduplication fix across all 224 distinct states (`0` errors).
- **[specs/DayNightExposure.tla](/home/trb/gh/cat_finder/specs/DayNightExposure.tla):** Models the `ExposureController` state machine across all ambient light levels `0..9`. TLC verified `NoOscillation` (`modeFlips <= 1` under constant ambient light) and `WatchdogSafe` (`lastCycleSec < 120` vs. `WatchdogSec=600`) across all 401 distinct states (`0` errors).
- Run `./specs/verify.sh` to re-run TLC on both specs, `uv run --locked pytest -q` for root + Lambda + Hypothesis property tests, and `cd training && uv run pytest -q` for training + dataset Hypothesis tests.

---

## 6. Future Idea: Detecting Other Things in the Scene

Because we are archiving clean, full `640×480` frames now, the same dataset can later be extended without re-collecting from scratch:
- **Exclusive extra states** (e.g., `both_cats`, `person`, `blanket_only`): just add a class folder and retrain the same MobileNetV2 classifier.
- **Multiple simultaneous scene attributes** (e.g., `checo` + `tuni` together, closet door open/closed, toy in bed, sunbeam): switch the final layer from `Softmax` to multi-label `Sigmoid` (still fast and tiny on IMX500).
- **Spatial multi-object detection** (bounding boxes for cats, people, objects anywhere in the room): switch to an IMX500-supported detector backbone (`NanoDet`, `SSD MobileNetV2`, or `YOLO-Nano`) using bounding-box annotations on these same archived frames.
