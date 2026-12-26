#!/usr/bin/env python3
"""Sync images from S3, pi2, and local backups into training/data/ and update manifest.csv.

Safe to re-run as new night/day samples arrive: human-verified labels in
training/data/manifest.csv are always preserved.

Examples:
    uv run python collect_dataset.py --s3-profile audit-readonly --pi-host pi2
    uv run python collect_dataset.py --extra-dir ~/backup-catbucketimages --rollup-json ~/dynamodb-catDataRollup.json
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys

import boto3

from dataset_utils import (
    CLASSES,
    format_dataset_summary,
    load_manifest,
    merge_manifest_rows,
    parse_date_hour,
    read_jpeg_size,
    save_manifest,
)

TRAINING_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(TRAINING_DIR, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
MANIFEST_PATH = os.path.join(DATA_DIR, "manifest.csv")


def _normalize_label(raw_label):
    if raw_label in CLASSES:
        return raw_label
    if raw_label == "none":
        return "none"
    return "unlabeled"


def sync_s3(profile, region, bucket):
    """Download s3://<bucket>/*.jpg and match auto-labels from catdata-archive/."""
    dest = os.path.join(RAW_DIR, "s3")
    os.makedirs(dest, exist_ok=True)
    session = boto3.Session(profile_name=profile, region_name=region) if profile else boto3.Session(region_name=region)
    s3 = session.client("s3")

    paginator = s3.get_paginator("list_objects_v2")
    keys = []
    for page in paginator.paginate(Bucket=bucket):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if "/" not in key and key.endswith(".jpg"):
                keys.append(key)

    downloaded = 0
    by_date = {}
    for key in sorted(keys):
        local_path = os.path.join(dest, key)
        if not os.path.exists(local_path):
            s3.download_file(bucket, key, local_path)
            downloaded += 1
        date, _ = parse_date_hour(key)
        by_date.setdefault(date, []).append(key)

    print(f"S3 ({bucket}): {len(keys)} total JPGs ({downloaded} newly downloaded)")

    # Load per-day archive labels once per date (cached locally under data/archive_cache/).
    cache_dir = os.path.join(DATA_DIR, "archive_cache")
    os.makedirs(cache_dir, exist_ok=True)
    rows = []
    for date, day_keys in sorted(by_date.items()):
        by_img, by_ts = {}, {}
        if date != "unknown":
            cache_file = os.path.join(cache_dir, f"{date}.json")
            entries = None
            if os.path.exists(cache_file):
                with open(cache_file, "r", encoding="utf-8") as f:
                    entries = json.load(f)
            else:
                try:
                    arch_key = f"catdata-archive/{date[:4]}/{date}.json"
                    body = s3.get_object(Bucket=bucket, Key=arch_key)["Body"].read()
                    entries = json.loads(body).get("Entries", [])
                    with open(cache_file, "w", encoding="utf-8") as f:
                        json.dump(entries, f)
                except Exception:
                    entries = []
            for e in entries or []:
                if e.get("image_name"):
                    by_img[e["image_name"]] = e.get("label")
                if e.get("Timestamp"):
                    by_ts[e["Timestamp"]] = e.get("label")

        for key in day_keys:
            local_path = os.path.join(dest, key)
            w, h = read_jpeg_size(local_path)
            _, hour = parse_date_hour(key)
            ts = "_".join(key.split("_")[:2])
            auto_lbl = _normalize_label(by_img.get(key) or by_ts.get(ts))
            rows.append({
                "rel_path": os.path.relpath(local_path, DATA_DIR),
                "filename": key,
                "source": "s3",
                "date": date,
                "hour": hour,
                "lighting": "day",
                "width": str(w),
                "height": str(h),
                "auto_label": auto_lbl,
                "label": auto_lbl,
                "verified": "false",
            })
    return rows


def sync_pi(pi_host, remote_dir):
    """Rsync night_samples/ and day_neither_samples/ from the Pi."""
    rows = []
    pulls = [
        ("night_samples", "pi_night", "night", "unlabeled"),
        ("day_neither_samples", "pi_day_neither", "day", "neither"),
    ]
    for folder, source_name, lighting, default_label in pulls:
        dest = os.path.join(RAW_DIR, source_name)
        os.makedirs(dest, exist_ok=True)
        remote = f"{pi_host}:{remote_dir.rstrip('/')}/{folder}/"
        ssh_cmd = "ssh -o ConnectTimeout=10 -o ServerAliveInterval=10 -o ServerAliveCountMax=3"
        cmd = ["rsync", "-a", "--bwlimit=1000", "--timeout=30", "-e", ssh_cmd, "--ignore-missing-args",
               "--include=*.jpg", "--exclude=*", remote, f"{dest}/"]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode not in (0, 23):  # 23 = remote folder may not exist yet
            print(f"Warning: rsync {remote} exited {res.returncode}: {res.stderr.strip()}")
        jpgs = sorted(f for f in os.listdir(dest) if f.endswith(".jpg"))
        print(f"Pi ({folder}): {len(jpgs)} JPGs synced")
        for fname in jpgs:
            local_path = os.path.join(dest, fname)
            w, h = read_jpeg_size(local_path)
            date, hour = parse_date_hour(fname)
            rows.append({
                "rel_path": os.path.relpath(local_path, DATA_DIR),
                "filename": fname,
                "source": source_name,
                "date": date,
                "hour": hour,
                "lighting": lighting,
                "width": str(w),
                "height": str(h),
                "auto_label": default_label,
                "label": default_label,
                "verified": "false",
            })
    rows.extend(sync_pi_bursts(pi_host, remote_dir))
    return rows


BURST_NAME_RE = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_(neither|checo|tuni)_night_.+\.jpg$")


def sync_pi_bursts(pi_host, remote_dir):
    """Rsync labeled night bursts (probe_long_exposure.py --burst LABEL) from the Pi.

    The label comes from the filename, set by whoever ran the burst. Rows stay
    unverified so a quick review_labels.py pass can catch a cat that left mid-burst.
    """
    dest = os.path.join(RAW_DIR, "pi_burst")
    os.makedirs(dest, exist_ok=True)
    remote = f"{pi_host}:{remote_dir.rstrip('/')}/long_exposure_samples/"
    ssh_cmd = "ssh -o ConnectTimeout=10 -o ServerAliveInterval=10 -o ServerAliveCountMax=3"
    cmd = ["rsync", "-am", "--bwlimit=1000", "--timeout=30", "-e", ssh_cmd, "--ignore-missing-args",
           "--include=*/", "--include=*_night_*.jpg", "--exclude=*", remote, f"{dest}/"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode not in (0, 23):
        print(f"Warning: rsync {remote} exited {res.returncode}: {res.stderr.strip()}")

    rows = []
    for root, _, files in os.walk(dest):
        for fname in sorted(files):
            match = BURST_NAME_RE.match(fname)
            if not match:
                continue
            local_path = os.path.join(root, fname)
            w, h = read_jpeg_size(local_path)
            date, hour = parse_date_hour(fname)
            rows.append({
                "rel_path": os.path.relpath(local_path, DATA_DIR),
                "filename": fname,
                "source": "pi_burst",
                "date": date,
                "hour": hour,
                "lighting": "night",
                "width": str(w),
                "height": str(h),
                "auto_label": match.group(1),
                "label": match.group(1),
                "verified": "false",
            })
    print(f"Pi (labeled night bursts): {len(rows)} JPGs synced")
    return rows


def _load_rollup_label_map(rollup_json_path):
    """Build {image_name: label} from a DynamoDB catDataRollup JSON export."""
    if not rollup_json_path:
        return {}
    with open(rollup_json_path, "r", encoding="utf-8") as f:
        doc = json.load(f)
    items = doc.get("Items", doc) if isinstance(doc, dict) else doc
    label_map = {}
    for item in items:
        entries = item.get("Entries", [])
        if isinstance(entries, dict) and "L" in entries:
            entries = entries["L"]
        for entry in entries:
            if isinstance(entry, dict) and "M" in entry:
                entry = entry["M"]
            if not isinstance(entry, dict):
                continue
            img = entry.get("image_name")
            lbl = entry.get("label")
            if isinstance(img, dict):
                img = next(iter(img.values()), None)
            if isinstance(lbl, dict):
                lbl = next(iter(lbl.values()), None)
            if isinstance(img, str):
                label_map[img] = lbl
    return label_map


def import_extra_dir(extra_dir, rollup_json=None, include_hires=False, lighting="day"):
    """Copy JPGs from a local backup directory (skipping non-640x480 unless --include-hires)."""
    dest = os.path.join(RAW_DIR, "extra")
    os.makedirs(dest, exist_ok=True)
    label_map = _load_rollup_label_map(rollup_json)
    rows = []
    skipped_hires = 0
    for fname in sorted(os.listdir(extra_dir)):
        if not fname.endswith(".jpg"):
            continue
        src_path = os.path.join(extra_dir, fname)
        if not os.path.isfile(src_path):
            continue
        w, h = read_jpeg_size(src_path)
        if not include_hires and (w, h) != (640, 480) and (w, h) != (0, 0):
            skipped_hires += 1
            continue
        local_path = os.path.join(dest, fname)
        if not os.path.exists(local_path):
            shutil.copy2(src_path, local_path)
        date, hour = parse_date_hour(fname)
        auto_lbl = _normalize_label(label_map.get(fname))
        rows.append({
            "rel_path": os.path.relpath(local_path, DATA_DIR),
            "filename": fname,
            "source": "backup",
            "date": date,
            "hour": hour,
            "lighting": lighting,
            "width": str(w),
            "height": str(h),
            "auto_label": auto_lbl,
            "label": auto_lbl,
            "verified": "false",
        })
    print(f"Extra dir ({extra_dir}): imported {len(rows)} JPGs (skipped {skipped_hires} non-640x480)")
    return rows


def main():
    parser = argparse.ArgumentParser(description="Collect and pre-label Cat Finder training images.")
    parser.add_argument("--s3-profile", default=None, help="AWS CLI profile for s3://catbucketimages")
    parser.add_argument("--region", default="us-west-2")
    parser.add_argument("--bucket", default="catbucketimages")
    parser.add_argument("--skip-s3", action="store_true", help="Do not sync from S3")
    parser.add_argument("--pi-host", default=None, help="SSH host for the Pi (e.g., pi2)")
    parser.add_argument("--pi-dir", default="/home/admin/CatFinder")
    parser.add_argument("--extra-dir", default=None, help="Local directory of extra JPGs (e.g. backup-catbucketimages)")
    parser.add_argument("--rollup-json", default=None, help="DynamoDB catDataRollup JSON export for pre-labeling --extra-dir")
    parser.add_argument("--include-hires", action="store_true", help="Include non-640x480 images from --extra-dir")
    parser.add_argument("--extra-lighting", default="day", choices=("day", "night"))
    args = parser.parse_args()

    incoming = []
    if not args.skip_s3:
        incoming.extend(sync_s3(args.s3_profile, args.region, args.bucket))
    if args.pi_host:
        incoming.extend(sync_pi(args.pi_host, args.pi_dir))
    if args.extra_dir:
        incoming.extend(import_extra_dir(args.extra_dir, args.rollup_json, args.include_hires, args.extra_lighting))

    existing = load_manifest(MANIFEST_PATH)
    merged, added, updated = merge_manifest_rows(existing, incoming)
    save_manifest(MANIFEST_PATH, merged)
    print(f"\nManifest updated: {MANIFEST_PATH} (+{added} added, {updated} updated)")
    print()
    print(format_dataset_summary(merged))


if __name__ == "__main__":
    sys.exit(main())
