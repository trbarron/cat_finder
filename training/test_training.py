import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(__file__))

import torch
from hypothesis import given, settings, strategies as st

from dataset_utils import (
    CLASSES,
    IMG_SIZE,
    format_dataset_summary,
    load_manifest,
    merge_manifest_rows,
    parse_date_hour,
    save_manifest,
    split_by_date,
    subsample_naps,
)
from model import CatClassifier, SoftmaxClassifier
from review_labels import apply_batch_updates, filter_rows, reload_if_changed, undo_last_batch
from collect_dataset import BURST_NAME_RE


def make_row(fname, date, hour="10", label="checo", lighting="day", verified="false", auto_label=None):
    return {
        "rel_path": f"raw/{fname}",
        "filename": fname,
        "source": "s3",
        "date": date,
        "hour": hour,
        "lighting": lighting,
        "width": "640",
        "height": "480",
        "auto_label": auto_label if auto_label is not None else label,
        "label": label,
        "verified": verified,
    }


class TestDatasetUtils(unittest.TestCase):
    def test_parse_date_hour(self):
        self.assertEqual(parse_date_hour("2026-12-21_18-01-59_exp4s_g16.jpg"), ("2026-12-21", "18"))
        self.assertEqual(parse_date_hour("random.jpg"), ("unknown", ""))

    def test_merge_preserves_human_verified_labels(self):
        existing = [make_row("a.jpg", "2026-12-20", label="neither", verified="true", auto_label="checo")]
        incoming = [
            make_row("a.jpg", "2026-12-20", label="checo", verified="false", auto_label="checo"),
            make_row("b.jpg", "2026-12-21", label="tuni", verified="false", auto_label="tuni"),
        ]
        merged, added, updated = merge_manifest_rows(existing, incoming)
        by_name = {r["filename"]: r for r in merged}
        self.assertEqual(added, 1)
        self.assertEqual(by_name["a.jpg"]["label"], "neither")
        self.assertEqual(by_name["a.jpg"]["verified"], "true")
        self.assertEqual(by_name["b.jpg"]["label"], "tuni")

    def test_save_and_load_manifest_roundtrip(self):
        rows = [
            make_row("b.jpg", "2026-12-21", label="tuni"),
            make_row("a.jpg", "2026-12-20", label="checo"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "manifest.csv")
            save_manifest(path, rows)
            loaded = load_manifest(path)
        self.assertEqual([r["filename"] for r in loaded], ["a.jpg", "b.jpg"])

    def test_split_by_date_has_zero_date_leakage(self):
        rows = []
        for day_idx in range(10):
            date = f"2026-12-{day_idx + 1:02d}"
            for i in range(4):
                lbl = CLASSES[i % len(CLASSES)]
                rows.append(make_row(f"{date}_{i}.jpg", date, label=lbl, lighting="day" if i < 3 else "night"))

        train_rows, val_rows = split_by_date(rows, val_fraction=0.2, seed=42)
        train_dates = {r["date"] for r in train_rows}
        val_dates = {r["date"] for r in val_rows}
        self.assertTrue(len(train_rows) > 0 and len(val_rows) > 0)
        self.assertEqual(train_dates & val_dates, set())
        self.assertEqual(len(train_rows) + len(val_rows), len(rows))

    def test_subsample_naps_caps_frames_per_hour(self):
        rows = [make_row(f"2026-12-21_22-{m:02d}-00.jpg", "2026-12-21", hour="22", label="checo", lighting="night")
                for m in range(30)]
        kept = subsample_naps(rows, max_per_hour=5, seed=42)
        self.assertEqual(len(kept), 5)

    def test_format_dataset_summary_includes_all_buckets(self):
        summary = format_dataset_summary([make_row("a.jpg", "2026-12-21", label="checo", verified="true")])
        self.assertIn("checo", summary)
        self.assertIn("tuni", summary)
        self.assertIn("neither", summary)


class TestModel(unittest.TestCase):
    def test_classifier_and_softmax_output_shapes(self):
        base = CatClassifier(num_classes=len(CLASSES), pretrained=False).eval()
        wrapped = SoftmaxClassifier(base).eval()
        x = torch.randn(2, 3, IMG_SIZE, IMG_SIZE)
        with torch.no_grad():
            logits = base(x)
            probs = wrapped(x)
        self.assertEqual(tuple(logits.shape), (2, 3))
        self.assertEqual(tuple(probs.shape), (2, 3))
        for row_sum in probs.sum(dim=1).tolist():
            self.assertAlmostEqual(row_sum, 1.0, places=5)


class TestReviewLabels(unittest.TestCase):
    def test_batch_update_and_undo_restore_previous_state(self):
        rows = [
            make_row("a.jpg", "2026-12-20", label="checo", auto_label="checo", verified="false"),
            make_row("b.jpg", "2026-12-20", label="checo", auto_label="checo", verified="false"),
        ]
        history = []
        applied = apply_batch_updates(rows, history, [
            {"filename": "a.jpg", "label": "neither"},
            {"filename": "b.jpg", "label": "checo"},
        ])
        self.assertEqual(applied, 2)
        self.assertEqual(rows[0]["label"], "neither")
        self.assertEqual(rows[0]["verified"], "true")
        self.assertEqual(filter_rows(rows, "unverified"), [])

        restored = undo_last_batch(rows, history)
        self.assertEqual(restored, 2)
        self.assertEqual(rows[0]["label"], "checo")
        self.assertEqual(rows[0]["verified"], "false")
        self.assertEqual(len(filter_rows(rows, "auto_checo")), 2)

    def test_reload_if_changed_picks_up_external_manifest_updates(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "manifest.csv")
            save_manifest(path, [make_row("a.jpg", "2026-12-20")])
            state = {"rows": load_manifest(path), "mtime": os.path.getmtime(path)}
            self.assertFalse(reload_if_changed(state, path))

            save_manifest(path, [make_row("a.jpg", "2026-12-20"), make_row("b.jpg", "2026-12-21")])
            os.utime(path, (state["mtime"] + 5, state["mtime"] + 5))
            self.assertTrue(reload_if_changed(state, path))
            self.assertEqual(len(state["rows"]), 2)


class TestBurstNames(unittest.TestCase):
    def test_burst_filename_carries_label(self):
        m = BURST_NAME_RE.match("2026-12-22_18-03-27_tuni_night_4s_g16_a.jpg")
        self.assertIsNotNone(m)
        self.assertEqual(m.group(1), "tuni")
        # Sweep frames and unstamped/unknown labels are ignored.
        self.assertIsNone(BURST_NAME_RE.match("tuni_night_4s_g16_a.jpg"))
        self.assertIsNone(BURST_NAME_RE.match("2026-12-22_18-03-27_07_manual_4s_g16.jpg"))
        self.assertIsNone(BURST_NAME_RE.match("2026-12-22_18-03-27_dog_night_4s_g16.jpg"))


@st.composite
def manifest_dataset(draw):
    n_days = draw(st.integers(min_value=2, max_value=12))
    rows = []
    idx = 0
    for d in range(n_days):
        date = f"2026-12-{d + 1:02d}"
        count = draw(st.integers(min_value=1, max_value=5))
        for _ in range(count):
            lbl = draw(st.sampled_from(CLASSES))
            lighting = draw(st.sampled_from(("day", "night")))
            rows.append(make_row(f"{date}_{idx:03d}.jpg", date, label=lbl, lighting=lighting, verified="true"))
            idx += 1
    return rows


class TestDatasetProperties(unittest.TestCase):
    @settings(max_examples=75, deadline=None)
    @given(
        rows=manifest_dataset(),
        val_fraction=st.floats(min_value=0.1, max_value=0.45),
        seed=st.integers(min_value=0, max_value=10_000),
    )
    def test_split_by_date_invariants(self, rows, val_fraction, seed):
        train_rows, val_rows = split_by_date(rows, val_fraction=val_fraction, seed=seed)
        train_dates = {r["date"] for r in train_rows}
        val_dates = {r["date"] for r in val_rows}
        # Zero calendar-day leakage across train and val.
        self.assertEqual(train_dates & val_dates, set())
        # Exact partition (no dropped or duplicated images).
        self.assertEqual(len(train_rows) + len(val_rows), len(rows))
        self.assertEqual(
            sorted(r["filename"] for r in train_rows + val_rows),
            sorted(r["filename"] for r in rows),
        )
        # Non-empty train and val whenever there are 2+ dates.
        self.assertGreater(len(train_rows), 0)
        self.assertGreater(len(val_rows), 0)

    @settings(max_examples=50, deadline=None)
    @given(
        verified_label=st.sampled_from(CLASSES),
        incoming_label=st.sampled_from(CLASSES),
    )
    def test_merge_manifest_idempotent_and_preserves_verified(self, verified_label, incoming_label):
        existing = [make_row("img.jpg", "2026-12-21", label=verified_label, verified="true")]
        incoming = [make_row("img.jpg", "2026-12-21", label=incoming_label, verified="false")]
        merged1, added1, _ = merge_manifest_rows(existing, incoming)
        merged2, added2, updated2 = merge_manifest_rows(merged1, incoming)
        self.assertEqual(added1, 0)
        self.assertEqual(added2, 0)
        self.assertEqual(updated2, 0)
        self.assertEqual(merged1[0]["label"], verified_label)
        self.assertEqual(merged1[0]["verified"], "true")
        self.assertEqual(merged2, merged1)


if __name__ == "__main__":
    unittest.main()
