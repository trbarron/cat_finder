"""Shared dataset manifest, splitting, deduplication, and readiness helpers."""
from collections import Counter, defaultdict
import csv
import os
import random
import re

CLASSES = ("neither", "checo", "tuni")
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASSES)}
VALID_LABELS = (*CLASSES, "none", "skip", "unlabeled")
IMG_SIZE = 256

MANIFEST_FIELDS = [
    "rel_path",
    "filename",
    "source",
    "date",
    "hour",
    "lighting",
    "width",
    "height",
    "auto_label",
    "label",
    "verified",
]

TARGETS = {
    ("checo", "day"): (100, 200),
    ("tuni", "day"): (100, 200),
    ("neither", "day"): (100, 200),
    ("checo", "night"): (30, 100),
    ("tuni", "night"): (30, 100),
    ("neither", "night"): (50, 150),
}

STAMP_RE = re.compile(r"(\d{4}-\d{2}-\d{2})_(\d{2})-\d{2}-\d{2}")


def parse_date_hour(filename):
    """Extract (YYYY-MM-DD, HH) from a filename, or ('unknown', '') if absent."""
    match = STAMP_RE.search(filename)
    if not match:
        return "unknown", ""
    return match.group(1), match.group(2)


def read_jpeg_size(path):
    """Read (width, height) from a JPEG SOF header without decoding pixels."""
    try:
        with open(path, "rb") as f:
            if f.read(2) != b"\xff\xd8":
                return 0, 0
            while True:
                byte = f.read(1)
                if not byte:
                    return 0, 0
                if byte != b"\xff":
                    continue
                marker = f.read(1)
                while marker == b"\xff":
                    marker = f.read(1)
                if not marker:
                    return 0, 0
                m = marker[0]
                if m in (0xD8, 0xD9) or (0xD0 <= m <= 0xD7):
                    continue
                length_bytes = f.read(2)
                if len(length_bytes) < 2:
                    return 0, 0
                length = int.from_bytes(length_bytes, "big")
                if m in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                    sof = f.read(5)
                    if len(sof) < 5:
                        return 0, 0
                    h = int.from_bytes(sof[1:3], "big")
                    w = int.from_bytes(sof[3:5], "big")
                    return w, h
                f.seek(length - 2, os.SEEK_CUR)
    except OSError:
        return 0, 0


def load_manifest(path):
    """Return list of manifest row dicts, or [] if manifest doesn't exist yet."""
    if not os.path.exists(path):
        return []
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save_manifest(path, rows):
    """Atomically write manifest rows sorted by (date, filename)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ordered = sorted(rows, key=lambda r: (r.get("date", ""), r.get("filename", ""), r.get("rel_path", "")))
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for row in ordered:
            writer.writerow({k: row.get(k, "") for k in MANIFEST_FIELDS})
    os.replace(tmp_path, path)


def merge_manifest_rows(existing_rows, new_rows):
    """Merge newly discovered images into existing manifest without overwriting verified labels."""
    by_filename = {r["filename"]: dict(r) for r in existing_rows}
    added = 0
    updated = 0
    for incoming in new_rows:
        fname = incoming["filename"]
        if fname not in by_filename:
            by_filename[fname] = dict(incoming)
            added += 1
            continue
        cur = by_filename[fname]
        # Preserve human-verified labels; fill missing auto_label/dimensions/path if empty.
        is_verified = str(cur.get("verified", "")).lower() == "true"
        changed = False
        for key in ("rel_path", "width", "height"):
            if not cur.get(key) and incoming.get(key):
                cur[key] = incoming[key]
                changed = True
        if incoming.get("auto_label") and incoming["auto_label"] != "unlabeled":
            if cur.get("auto_label") in ("", "unlabeled"):
                cur["auto_label"] = incoming["auto_label"]
                changed = True
            if not is_verified and cur.get("label") in ("", "unlabeled"):
                cur["label"] = incoming["auto_label"]
                changed = True
        if changed:
            updated += 1
    return list(by_filename.values()), added, updated


def subsample_naps(rows, max_per_hour=10, seed=42):
    """Cap frames per (date, hour, label, lighting) so one long nap doesn't skew training."""
    if not max_per_hour or max_per_hour <= 0:
        return list(rows)
    rng = random.Random(seed)
    groups = defaultdict(list)
    for row in rows:
        key = (row.get("date", ""), row.get("hour", ""), row.get("label", ""), row.get("lighting", "day"))
        groups[key].append(row)
    kept = []
    for key in sorted(groups):
        items = sorted(groups[key], key=lambda r: r["filename"])
        if len(items) <= max_per_hour:
            kept.extend(items)
        else:
            # Evenly spread across the hour to keep temporal diversity.
            step = len(items) / max_per_hour
            indices = [int(i * step) for i in range(max_per_hour)]
            kept.extend(items[idx] for idx in indices)
    rng.shuffle(kept)
    return kept


def split_by_date(rows, val_fraction=0.2, seed=42):
    """Split rows into (train_rows, val_rows) strictly grouped by calendar date.

    Greedy day assignment keeps the validation fraction close to val_fraction
    while balancing (label, lighting) buckets across train and val.
    """
    by_date = defaultdict(list)
    for row in rows:
        by_date[row.get("date") or row["filename"]].append(row)

    dates = sorted(by_date)
    if len(dates) <= 1:
        return list(rows), []

    rng = random.Random(seed)
    rng.shuffle(dates)
    # Sort largest days first for smoother greedy balancing.
    dates.sort(key=lambda d: len(by_date[d]), reverse=True)

    total_by_bucket = Counter((r["label"], r.get("lighting", "day")) for r in rows)
    target_val = {b: max(1, round(c * val_fraction)) if c >= 2 else 0 for b, c in total_by_bucket.items()}
    val_counts = Counter()
    train_counts = Counter()

    train_rows, val_rows = [], []
    for d in dates:
        day_items = by_date[d]
        day_buckets = Counter((r["label"], r.get("lighting", "day")) for r in day_items)

        # Never starve train of every example of a bucket.
        can_go_val = all(
            (total_by_bucket[b] - val_counts[b] - c) >= 1
            for b, c in day_buckets.items()
            if total_by_bucket[b] >= 2
        ) and all(total_by_bucket[b] >= 2 for b in day_buckets)

        # Score how much putting this day in val moves us toward target_val.
        # Normalizing by target_val[b] prevents large buckets (e.g. neither_night)
        # from drowning out smaller multi-day buckets (e.g. tuni_night).
        need_val = sum(
            (max(0, target_val[b] - val_counts[b]) - max(0, (val_counts[b] + c) - target_val[b]))
            / max(1, target_val[b])
            for b, c in day_buckets.items()
        )
        if can_go_val and need_val > 0:
            val_rows.extend(day_items)
            val_counts.update(day_buckets)
        else:
            train_rows.extend(day_items)
            train_counts.update(day_buckets)

    # Fallback if greedy put nothing in val (e.g., tiny dataset with 2+ dates).
    if not val_rows and len(dates) >= 2:
        smallest = min(dates, key=lambda d: len(by_date[d]))
        val_set = set(id(r) for r in by_date[smallest])
        val_rows = [r for r in rows if id(r) in val_set]
        train_rows = [r for r in rows if id(r) not in val_set]

    return train_rows, val_rows


def format_dataset_summary(rows):
    """Format a human-readable table of dataset counts vs. targets."""
    counts = Counter()
    verified_counts = Counter()
    days_by_bucket = defaultdict(set)
    other = Counter()

    for r in rows:
        lbl = r.get("label") or "unlabeled"
        lighting = r.get("lighting") or "day"
        if lbl in CLASSES:
            key = (lbl, lighting)
            counts[key] += 1
            if str(r.get("verified", "")).lower() == "true":
                verified_counts[key] += 1
            if r.get("date"):
                days_by_bucket[key].add(r["date"])
        else:
            other[(lbl, lighting)] += 1

    lines = [
        "Dataset Summary (label / lighting | total | verified | days | target)",
        "-" * 74,
    ]
    for (lbl, lighting), (min_t, prod_t) in TARGETS.items():
        n = counts[(lbl, lighting)]
        v = verified_counts[(lbl, lighting)]
        d = len(days_by_bucket[(lbl, lighting)])
        status = "STRONG" if n >= prod_t else ("VIABLE" if n >= min_t else "NEED DATA")
        lines.append(
            f"  {lbl:8s} {lighting:5s} | {n:5d} | {v:8d} | {d:4d} | {min_t:3d}-{prod_t:<3d}  [{status}]"
        )
    if other:
        lines.append("-" * 74)
        for (lbl, lighting), n in sorted(other.items()):
            lines.append(f"  {lbl:8s} {lighting:5s} | {n:5d} | (excluded/unlabeled)")
    lines.append("-" * 74)
    trainable = sum(counts.values())
    trainable_ver = sum(verified_counts.values())
    lines.append(f"  Trainable total: {trainable} ({trainable_ver} verified) | Manifest total: {len(rows)}")
    return "\n".join(lines)
