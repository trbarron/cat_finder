#!/usr/bin/env python3
"""Sweep IMX500 exposure/gain settings on the Pi and inspect brightness + inference.

Temporarily pauses cat_finder.py (via /tmp/cat_finder.pause), captures sample
frames across auto and manual long-exposure presets (up to 8 s / 22x gain),
waits for sensor metadata to match each preset, prints real RGB brightness and
full IMX500 class scores, saves JPEGs under long_exposure_samples/, and
restarts cat_finder.py automatically on exit.

Usage (on the Pi):
    python3 scripts/probe_long_exposure.py
"""
import argparse
from datetime import datetime
import os
import signal
import subprocess
import sys
import time
import numpy as np

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_DIR)

import cat_finder  # noqa: E402

PAUSE_FILE = "/tmp/cat_finder.pause"
PROC_PATTERN = r"[p]ython.*[ /]cat_finder\.py$"


PRESETS = [
    ("01_baseline_33ms_auto", {"mode": "baseline"}),
    ("02_auto_4s_limits", {"mode": "auto_low_fps", "max_frame_us": 4_000_000}),
    ("03_manual_1s_g8", {"mode": "manual", "exposure_us": 1_000_000, "gain": 8.0}),
    ("04_manual_1s_g16", {"mode": "manual", "exposure_us": 1_000_000, "gain": 16.0}),
    ("05_manual_2s_g16", {"mode": "manual", "exposure_us": 2_000_000, "gain": 16.0}),
    ("06_manual_4s_g12", {"mode": "manual", "exposure_us": 4_000_000, "gain": 12.0}),
    ("07_manual_4s_g16", {"mode": "manual", "exposure_us": 4_000_000, "gain": 16.0}),
    ("08_manual_4s_g22", {"mode": "manual", "exposure_us": 4_000_000, "gain": 22.0}),
    ("09_manual_6s_g16", {"mode": "manual", "exposure_us": 6_000_000, "gain": 16.0}),
    ("10_manual_8s_g16", {"mode": "manual", "exposure_us": 8_000_000, "gain": 16.0}),
]


def clamp(val, bounds):
    lo, hi = bounds[0], bounds[1]
    return max(lo, min(hi, val))


def touch_pause():
    with open(PAUSE_FILE, "w") as f:
        f.write(str(os.getpid()))


def stop_cat_finder():
    touch_pause()
    res = subprocess.run(["pgrep", "-f", PROC_PATTERN], capture_output=True, text=True)
    pids = [int(p) for p in res.stdout.split() if p.isdigit()]
    if not pids:
        return False
    print(f"Stopping cat_finder.py (PIDs: {pids}) for probe...")
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    for _ in range(10):
        check = subprocess.run(["pgrep", "-f", PROC_PATTERN], capture_output=True)
        if check.returncode != 0:
            return True
        time.sleep(1)
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    time.sleep(1)
    return True


def resume_cat_finder(restart):
    if os.path.exists(PAUSE_FILE):
        os.remove(PAUSE_FILE)
    if restart:
        print("Restarting cat_finder.py via monitor_script.sh...")
        subprocess.run([os.path.join(REPO_DIR, "monitor_script.sh")], check=False)


def _metadata_matches(meta, target_exp, target_gain):
    actual_exp = meta.get("ExposureTime")
    actual_gain = meta.get("AnalogueGain")
    if actual_exp is None or actual_gain is None:
        return False
    exp_ok = abs(actual_exp - target_exp) <= max(5_000, 0.10 * target_exp)
    gain_ok = abs(actual_gain - target_gain) <= max(0.5, 0.15 * target_gain)
    return exp_ok and gain_ok


def apply_and_capture(picam2, imx500, intrinsics, labels, name, spec, out_dir, max_settle):
    touch_pause()
    t0 = time.monotonic()
    controls = picam2.camera_controls
    exp_bounds = controls.get("ExposureTime", (100, 10_000_000))
    gain_bounds = controls.get("AnalogueGain", (1.0, 16.0))
    dur_bounds = controls.get("FrameDurationLimits", (33_333, 10_000_000))

    mode = spec["mode"]
    target_exp = None
    target_gain = None
    if mode == "baseline":
        frame_us = int(clamp(round(1_000_000 / intrinsics.inference_rate), dur_bounds))
        ctrl = {"AeEnable": True, "FrameDurationLimits": (frame_us, frame_us)}
    elif mode == "auto_low_fps":
        max_us = int(clamp(spec["max_frame_us"], dur_bounds))
        min_us = int(clamp(33_333, dur_bounds))
        ctrl = {"AeEnable": True, "FrameDurationLimits": (min(min_us, max_us), max_us)}
    else:
        target_exp = int(clamp(spec["exposure_us"], exp_bounds))
        target_gain = float(clamp(spec["gain"], gain_bounds))
        frame_us = int(clamp(max(target_exp + 20_000, 33_333), dur_bounds))
        ctrl = {
            "AeEnable": False,
            "FrameDurationLimits": (frame_us, frame_us),
            "ExposureTime": target_exp,
            "AnalogueGain": target_gain,
        }

    picam2.set_controls(ctrl)

    # Wait until sensor metadata confirms the requested exposure/gain (or fixed drain for auto modes).
    matched = False
    for frame_idx in range(max_settle):
        req = picam2.capture_request()
        meta = req.get_metadata()
        req.release()
        if mode == "manual":
            if _metadata_matches(meta, target_exp, target_gain):
                matched = True
                break
        elif frame_idx >= 5:
            matched = True
            break

    # Capture one more frame after match so IMX500 inference tensor reflects the settled exposure.
    req = picam2.capture_request()
    try:
        meta = req.get_metadata()
        arr = req.make_array("main")
        sample = arr[::8, ::8]
        raw_mean = float(np.mean(sample))
        rgb = sample[..., :3] if sample.ndim == 3 and sample.shape[2] >= 3 else sample
        rgb_mean = float(np.mean(rgb))
        rgb_p95 = float(np.percentile(rgb, 95))

        np_outputs = imx500.get_outputs(meta)
        scores_str = "no-output"
        if np_outputs is not None and np_outputs[0].size > 0:
            vec = np_outputs[0].flatten()
            if intrinsics.softmax:
                vec = cat_finder.softmax(vec)
            parts = [f"{cat_finder.get_label(labels, i)}={float(vec[i]):.1%}" for i in range(len(vec))]
            scores_str = " ".join(parts)

        img_path = os.path.join(out_dir, f"{name}.jpg")
        req.save("main", img_path)

        elapsed = time.monotonic() - t0
        actual_exp = meta.get("ExposureTime")
        actual_gain = meta.get("AnalogueGain")
        actual_lux = meta.get("Lux")
        sync_flag = "" if matched else " [UNSETTLED]"
        print(
            f"{name:22s} | exp={str(actual_exp):>9s}us gain={str(round(actual_gain, 2) if actual_gain is not None else None):>5s} "
            f"lux={str(round(actual_lux, 3) if actual_lux is not None else None):>6s} | "
            f"raw={raw_mean:6.2f} rgb={rgb_mean:6.2f} p95={rgb_p95:5.1f} | {elapsed:4.1f}s | {scores_str}{sync_flag}"
        )
    finally:
        req.release()


def main():
    parser = argparse.ArgumentParser(description="Probe IMX500 long-exposure settings.")
    parser.add_argument("--max-settle", type=int, default=10, help="Max frames to wait for controls to apply")
    parser.add_argument("--no-restart", action="store_true", help="Do not stop/restart cat_finder.py")
    args = parser.parse_args()

    was_running = False if args.no_restart else stop_cat_finder()
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = os.path.join(REPO_DIR, "long_exposure_samples", stamp)
    os.makedirs(out_dir, exist_ok=True)

    picam2 = None
    try:
        imx500, intrinsics, labels = cat_finder.load_model()
        picam2, config = cat_finder.create_camera(imx500, intrinsics)
        print(f"Network inference_rate: {intrinsics.inference_rate}, labels: {labels}")
        cat_finder.start_camera(picam2, config, imx500, intrinsics)
        time.sleep(2.0)
        print("Live camera_controls after start:")
        for key in ("ExposureTime", "AnalogueGain", "FrameDurationLimits", "AeEnable", "AeExposureMode"):
            if key in picam2.camera_controls:
                print(f"  control {key}: {picam2.camera_controls[key]}")

        print(f"\nSaving samples to {out_dir}")
        for name, spec in PRESETS:
            apply_and_capture(picam2, imx500, intrinsics, labels, name, spec, out_dir, args.max_settle)
    finally:
        if picam2 is not None:
            picam2.stop()
        if not args.no_restart:
            resume_cat_finder(was_running)


if __name__ == "__main__":
    main()
