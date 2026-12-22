# Night Mode Investigation, Data Collection & Retraining Plan

This document captures our December 2026 low-light experiments on the Raspberry Pi AI Camera (IMX500), the night training-data collection currently running on `pi2`, and the plan to retrain `network.rpk` and enable adaptive Night Mode.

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
The **camera hardware** produces clean, sharp images at **`4 s @ 16×` gain** with zero added lighting. However, the Nov 2024 `network.rpk` (256×256 RGB, `2.9 MB`) was trained only on bright daylight frames (`rgb ≈ 65–110`). Because Checo is a black cat, the model learned a dark-center shortcut and classifies an **empty dimly-lit bed as `checo = 99.6%`**. Enabling Night Mode before retraining would log false Checo work hours all night.

---

## 2. Active Night Data Collection on `pi2`

To fix that shortcut cleanly, `cat_finder.py` includes an opt-in night sample collector (`capture_night_sample`) currently running on `pi2`.

### What Is Being Collected
- **Location on `pi2`:** `/home/admin/CatFinder/night_samples/` (gitignored)
- **Filename format:** `YYYY-MM-DD_HH-MM-SS_exp4s_g16.jpg` (~45 KB each, 640×480 JPEG)
- **Capture settings:** `ExposureTime = 4,000,000 µs` (`4 s`), `AnalogueGain = 16.0` (verified via sensor metadata before saving; unsettled frames are discarded)
- **Cadence:** 1 frame every **5 minutes** (`NIGHT_SAMPLE_INTERVAL_SECONDS = 300`, ~12/hour, ~140/night) only while the room is dark (`label == "none"`)
- **Safety limits:**
  - Hard cap of **1,000 files** (`NIGHT_SAMPLE_MAX_FILES = 1000`, ~45 MB max on 22 GB free)
  - **Zero AWS writes** — never logs to DynamoDB or uploads to S3
  - Immediately restores **30 fps Day auto-exposure** after every capture (~9 s total per sample)
  - Automatically stops collecting as soon as room lights turn on or sunrise arrives

### How It Is Controlled
Enabled via `.env` on `pi2`:
```bash
COLLECT_NIGHT_SAMPLES=1
```

To **turn off** collection once enough night frames are gathered:
```bash
ssh pi2 'cd /home/admin/CatFinder && sed -i "s/^COLLECT_NIGHT_SAMPLES=.*/COLLECT_NIGHT_SAMPLES=0/" .env && pkill -f "[p]ython.*[ /]cat_finder\.py$" && ./monitor_script.sh'
```

### Existing Image Sources Available for Retraining
1. **`pi2:/home/admin/CatFinder/night_samples/`** — ongoing `4 s @ 16×` night frames (empty bed, Checo, Tuni across overnight hours).
2. **`pi2:/home/admin/CatFinder/long_exposure_samples/`** — initial dusk/night sweep frames from `2026-12-21` (Checo + empty bed across `1 s–8 s`).
3. **`s3://catbucketimages/*.jpg`** — 239+ real daytime button-triggered camera photos (timestamps match `s3://catbucketimages/catdata-archive/` for semi-automated pre-labeling).
4. **Original training dataset + newer cat photos** (off-Pi).

### Pulling Collected Samples Off `pi2`
```bash
mkdir -p ./night_samples
rsync -avz pi2:/home/admin/CatFinder/night_samples/ ./night_samples/
```

---

## 3. Next Steps: Retrain → Enable Adaptive Night Mode

1. **Gather 2–3 nights of samples** so `night_samples/` includes empty-bed (`neither`), `checo`, and `tuni` night frames across different poses and ambient light levels.
2. **Build & verify the combined dataset**:
   - Organize into `train/{neither,checo,tuni}` and `val/{neither,checo,tuni}`, **splitting by calendar day** so validation tests unseen lighting/blankets.
   - Include varied daytime + nighttime `neither` frames (empty bed, shifted shadows, moved objects).
3. **Train, quantize, and package `network.rpk`**:
   - Fine-tune a lightweight 256×256 RGB backbone (MobileNetV2 / MobileNetV3 / EfficientNet-Lite) with brightness, contrast, color-jitter, and noise augmentations.
   - INT8-quantize using Sony's `model_compression_toolkit` with ~50–100 representative bright + dim calibration images, convert via `imx500-converter` (`packerOut.zip`), and package on `pi2` with `/usr/bin/imx500-package`.
   - Keep a backup of the Nov 2024 model (`network.rpk.bak`) and verify confusion matrix on held-out dark + bright frames (confirming empty dark bed → `neither`).
4. **Implement adaptive Day/Night exposure in `cat_finder.py`**:
   - **Day Mode (`AeEnable=True`, 30 fps):** normal operation; enter Night Mode when true `rgb_mean < 12`.
   - **Night Mode (`AeEnable=False`, `gain=16×`, adaptive `1 s → 2 s → 4 s → 6 s` targeting `rgb ∈ [25, 65]`):** stays in Night Mode with zero per-cycle settle lag; exits immediately back to Day Mode on blowout (`rgb_mean > 150` or `p95 >= 245`) when lights turn on; falls back to `"none"` if `rgb_mean < 5` even at max exposure.
   - Turn off `COLLECT_NIGHT_SAMPLES=0` on `pi2`.
