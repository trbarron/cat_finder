import io
import os
import signal
import sys
import tempfile
import threading
import unittest
from datetime import datetime
from unittest.mock import DEFAULT, MagicMock, call, patch

import numpy as np
from botocore.exceptions import ClientError, EndpointConnectionError
from hypothesis import given, settings, strategies as st

# Mock hardware modules before importing cat_finder
sys.modules['pigpio'] = MagicMock()
sys.modules['picamera2'] = MagicMock()
sys.modules['picamera2.devices'] = MagicMock()
sys.modules['picamera2.devices.imx500'] = MagicMock()
sys.modules['picamera2.devices.imx500.postprocess'] = MagicMock()

# Mock softmax to just return its input
sys.modules['picamera2.devices.imx500.postprocess'].softmax = lambda x: x

from cat_finder import (
    AWS_CONFIG,
    BUTTON_GLITCH_FILTER_US,
    CAMERA_BUFFER_COUNT,
    CYCLE_SECONDS,
    DARKNESS_THRESHOLD,
    DAY_NEITHER_MIN_RGB,
    DAY_RGB_DARK_THRESHOLD,
    DEFAULT_DAY_FRAME_RATE,
    IMGS_DIR,
    MAX_ENTRY_SECONDS,
    NIGHT_BLOWOUT_RGB_MEAN,
    NIGHT_BLOWOUT_RGB_P95,
    NIGHT_ENTER_DARK_STREAK,
    NIGHT_ENTER_STEP,
    NIGHT_EXPOSURE_LADDER,
    NIGHT_MIN_USABLE_RGB,
    NIGHT_MODE_COOLDOWN,
    NIGHT_TARGET_RGB_HIGH,
    NIGHT_TARGET_RGB_LOW,
    REQUIRED_ENV_VARS,
    Classification,
    ExposureController,
    TimestampedStream,
    adaptive_night_mode_enabled,
    add_to_data_dynamodb,
    add_to_url_dynamodb,
    button_pressed,
    capture_adaptive_night_sample,
    capture_day_neither_sample,
    capture_night_sample,
    classify_request,
    compute_duration_seconds,
    connect_gpio,
    create_aws_clients,
    create_camera,
    day_frame_rate,
    day_neither_sample_collection_enabled,
    frame_rgb_stats,
    get_label,
    install_signal_handlers,
    is_image_too_dark,
    load_model,
    load_settings,
    night_sample_collection_enabled,
    parse_classification_results,
    process_detection,
    register_button,
    retry_pending_uploads,
    run_button_capture,
    run_detection_cycle,
    save_and_upload_image,
    setup_output_streams,
    start_camera,
    upload_to_s3,
)


class TestClassification(unittest.TestCase):
    def test_basic_attributes(self):
        c = Classification(idx=1, score=0.95)
        self.assertEqual(c.idx, 1)
        self.assertAlmostEqual(c.score, 0.95)


class TestGetLabel(unittest.TestCase):
    def setUp(self):
        self.labels = ["neither", "checo", "tuni"]

    def test_valid_index(self):
        self.assertEqual(get_label(self.labels, 0), "neither")
        self.assertEqual(get_label(self.labels, 1), "checo")
        self.assertEqual(get_label(self.labels, 2), "tuni")

    def test_out_of_range_index(self):
        self.assertEqual(get_label(self.labels, 5), "unknown")

    def test_negative_index(self):
        self.assertEqual(get_label(self.labels, -1), "unknown")

    def test_index_equal_to_length_of_labels(self):
        self.assertEqual(get_label(self.labels, len(self.labels)), 'unknown')


class TestIsImageTooDark(unittest.TestCase):
    def test_dark_image(self):
        request = MagicMock()
        request.make_array.return_value = np.full((100, 100, 3), 10, dtype=np.uint8)
        self.assertTrue(is_image_too_dark(request, darkness_threshold=30))
        request.make_array.assert_called_once_with("main")

    def test_bright_image(self):
        request = MagicMock()
        request.make_array.return_value = np.full((100, 100, 3), 150, dtype=np.uint8)
        self.assertFalse(is_image_too_dark(request, darkness_threshold=30))

    def test_error_handling(self):
        request = MagicMock()
        request.make_array.side_effect = RuntimeError("camera error")
        self.assertIs(is_image_too_dark(request), False)

    def test_image_at_darkness_threshold(self):
        request = MagicMock()
        request.make_array.return_value = np.full((100, 100, 3), 30, dtype=np.uint8)
        self.assertFalse(is_image_too_dark(request))

    def test_image_just_below_threshold(self):
        request = MagicMock()
        request.make_array.return_value = np.full((100, 100, 3), 25, dtype=np.uint8)
        self.assertTrue(is_image_too_dark(request, darkness_threshold=30))

    def test_1d_array_supported(self):
        request = MagicMock()
        request.make_array.return_value = np.array([29], dtype=np.uint8)
        self.assertTrue(is_image_too_dark(request, darkness_threshold=30))

    def test_strided_sampling_uses_subgrid(self):
        request = MagicMock()
        # Only sampled indices [::8, ::8] are 0; all other pixels are 255 (2D and 3D).
        for shape in ((16, 16), (16, 16, 3)):
            with self.subTest(shape=shape):
                img = np.full(shape, 255, dtype=np.uint8)
                img[::8, ::8] = 0
                request.make_array.return_value = img
                self.assertTrue(is_image_too_dark(request, darkness_threshold=30))


class TestComputeDurationSeconds(unittest.TestCase):
    def test_none_returns_default(self):
        self.assertEqual(compute_duration_seconds(None), CYCLE_SECONDS)
        self.assertEqual(compute_duration_seconds(None, default=30), 30)

    def test_rounds_elapsed(self):
        self.assertEqual(compute_duration_seconds(41.4), 41)
        self.assertEqual(compute_duration_seconds(41.6), 42)

    def test_clamps_minimum_to_one(self):
        self.assertEqual(compute_duration_seconds(0.0), 1)
        self.assertEqual(compute_duration_seconds(-5.0), 1)

    def test_clamps_maximum(self):
        self.assertEqual(compute_duration_seconds(500.0), MAX_ENTRY_SECONDS)
        self.assertEqual(compute_duration_seconds(95.0, max_seconds=90), 90)

    @settings(max_examples=60, deadline=None)
    @given(elapsed=st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False))
    def test_duration_always_within_bounds_and_exact_in_range(self, elapsed):
        val = compute_duration_seconds(elapsed)
        self.assertIsInstance(val, int)
        self.assertGreaterEqual(val, 1)
        self.assertLessEqual(val, MAX_ENTRY_SECONDS)
        if 1 <= round(elapsed) <= MAX_ENTRY_SECONDS:
            self.assertEqual(val, round(elapsed))


class TestParseClassificationResults(unittest.TestCase):
    def test_valid_output(self):
        imx500 = MagicMock()
        request = MagicMock()
        intrinsics = MagicMock()
        intrinsics.softmax = False

        output = np.array([[0.1, 0.8, 0.1]])
        imx500.get_outputs.return_value = [output]

        results = parse_classification_results(imx500, request, intrinsics, [])
        self.assertEqual(len(results), 3)
        self.assertEqual(results[0].idx, 1)
        self.assertAlmostEqual(results[0].score, 0.8)

    def test_none_output(self):
        imx500 = MagicMock()
        request = MagicMock()
        intrinsics = MagicMock()
        imx500.get_outputs.return_value = None

        last = [Classification(0, 0.5)]
        results = parse_classification_results(imx500, request, intrinsics, last)
        self.assertEqual(results, last)

    def test_empty_output(self):
        imx500 = MagicMock()
        request = MagicMock()
        intrinsics = MagicMock()
        intrinsics.softmax = False

        imx500.get_outputs.return_value = [np.array([])]

        last = [Classification(0, 0.5)]
        results = parse_classification_results(imx500, request, intrinsics, last)
        self.assertEqual(results, last)

    def test_get_outputs_called_with_request_metadata(self):
        imx500 = MagicMock()
        request = MagicMock()
        meta = object()
        request.get_metadata.return_value = meta
        intrinsics = MagicMock()
        intrinsics.softmax = False
        imx500.get_outputs.return_value = [np.array([[0.1, 0.9, 0.0]])]

        results = parse_classification_results(imx500, request, intrinsics, [])
        imx500.get_outputs.assert_called_once_with(meta)
        self.assertEqual(results[0].idx, 1)
        self.assertAlmostEqual(results[0].score, 0.9)

    def test_more_than_three_classes_limits_to_three(self):
        imx500 = MagicMock()
        request = MagicMock()
        intrinsics = MagicMock()
        intrinsics.softmax = False
        imx500.get_outputs.return_value = [np.array([[0.1, 0.9, 0.2, 0.8, 0.05]])]

        results = parse_classification_results(imx500, request, intrinsics, [])
        self.assertEqual(len(results), 3)
        self.assertEqual(results[0].idx, 1)
        self.assertAlmostEqual(results[0].score, 0.9)
        self.assertEqual(results[1].idx, 3)
        self.assertAlmostEqual(results[1].score, 0.8)
        self.assertEqual(results[2].idx, 2)
        self.assertAlmostEqual(results[2].score, 0.2)

    def test_softmax_applied_scores_sum_to_one(self):
        imx500 = MagicMock()
        request = MagicMock()
        intrinsics = MagicMock()
        intrinsics.softmax = True

        output = np.array([[2.0, 1.0, 0.1]])
        imx500.get_outputs.return_value = [output]

        with patch('cat_finder.softmax', new=lambda x: np.exp(x) / np.sum(np.exp(x))):
            results = parse_classification_results(imx500, request, intrinsics, [])

        self.assertEqual(len(results), 3)
        self.assertAlmostEqual(sum(r.score for r in results), 1.0, places=6)


class TestAddToDataDynamodb(unittest.TestCase):
    def test_correct_item_structure_without_duration(self):
        table = MagicMock()
        self.assertIs(add_to_data_dynamodb(table, "2025-01-15_12-30-00", "img.jpg", "checo", 95), True)

        table.put_item.assert_called_once_with(
            Item={
                'Date': '2025-01-15',
                'Timestamp': '2025-01-15_12-30-00',
                'image_name': 'img.jpg',
                'label': 'checo',
                'confidence': 95,
            }
        )

    def test_includes_duration_seconds_when_provided(self):
        table = MagicMock()
        self.assertIs(
            add_to_data_dynamodb(table, "2025-01-15_12-30-00", "img.jpg", "checo", 95, duration_seconds=41),
            True,
        )
        table.put_item.assert_called_once_with(
            Item={
                'Date': '2025-01-15',
                'Timestamp': '2025-01-15_12-30-00',
                'image_name': 'img.jpg',
                'label': 'checo',
                'confidence': 95,
                'duration_seconds': 41,
            }
        )

    def test_connection_failure_returns_false(self):
        table = MagicMock()
        table.put_item.side_effect = EndpointConnectionError(endpoint_url="https://example.invalid")
        self.assertIs(add_to_data_dynamodb(table, "2025-01-15_12-30-00", "img.jpg", "checo", 95), False)


class TestAddToUrlDynamodb(unittest.TestCase):
    def test_rejected_write_returns_false(self):
        table = MagicMock()
        table.put_item.side_effect = ClientError({"Error": {"Code": "AccessDenied"}}, "PutItem")
        self.assertIs(add_to_url_dynamodb(table, "s3://bucket/img.jpg"), False)

    def test_static_key(self):
        table = MagicMock()
        self.assertIs(add_to_url_dynamodb(table, "https://bucket.s3.amazonaws.com/img.jpg"), True)
        table.put_item.assert_called_once()
        item = table.put_item.call_args[1]['Item']
        self.assertEqual(item['URL'], 'url')
        self.assertEqual(item['URL_value'], "https://bucket.s3.amazonaws.com/img.jpg")

    def test_overwrites_same_key(self):
        table = MagicMock()
        add_to_url_dynamodb(table, "s3://bucket/first.jpg")
        add_to_url_dynamodb(table, "s3://bucket/second.jpg")

        keys = [c[1]['Item']['URL'] for c in table.put_item.call_args_list]
        self.assertEqual(keys, ['url', 'url'])
        self.assertEqual(table.put_item.call_args_list[1][1]['Item']['URL_value'], "s3://bucket/second.jpg")


class TestUploadToS3(unittest.TestCase):
    def test_success(self):
        client = MagicMock()
        url = upload_to_s3(client, "/tmp/img.jpg", "my-bucket", "img.jpg")
        client.upload_file.assert_called_once_with("/tmp/img.jpg", "my-bucket", "img.jpg")
        self.assertEqual(url, "https://my-bucket.s3.amazonaws.com/img.jpg")

    def test_failure(self):
        client = MagicMock()
        client.upload_file.side_effect = ClientError(
            {"Error": {"Code": "403", "Message": "Forbidden"}}, "upload_file"
        )
        url = upload_to_s3(client, "/tmp/img.jpg", "my-bucket", "img.jpg")
        self.assertIsNone(url)

    def test_default_object_name(self):
        client = MagicMock()
        url = upload_to_s3(client, "/tmp/some_image.jpg", "my-bucket")
        client.upload_file.assert_called_once_with("/tmp/some_image.jpg", "my-bucket", "some_image.jpg")
        self.assertEqual(url, "https://my-bucket.s3.amazonaws.com/some_image.jpg")


class TestSaveAndRetryUploads(unittest.TestCase):
    @patch('cat_finder.os.path.exists', return_value=True)
    @patch('cat_finder.os.remove')
    @patch('cat_finder.os.makedirs')
    def test_save_and_upload_deletes_on_success(self, makedirs, remove, exists):
        request, s3, url_table = MagicMock(), MagicMock(), MagicMock()
        url = save_and_upload_image(request, s3, url_table, "bucket", "a.jpg", imgs_dir="imgs")
        path = os.path.join("imgs", "a.jpg")
        makedirs.assert_called_once_with("imgs", exist_ok=True)
        request.save.assert_called_once_with("main", path)
        s3.upload_file.assert_called_once_with(path, "bucket", "a.jpg")
        url_table.put_item.assert_called_once_with(
            Item={'URL': 'url', 'URL_value': 'https://bucket.s3.amazonaws.com/a.jpg'}
        )
        exists.assert_called_once_with(path)
        remove.assert_called_once_with(path)
        self.assertEqual(url, "https://bucket.s3.amazonaws.com/a.jpg")

    @patch('cat_finder.os.path.exists', return_value=True)
    @patch('cat_finder.os.remove')
    @patch('cat_finder.os.makedirs')
    def test_save_and_upload_keeps_file_on_failure(self, makedirs, remove, exists):
        request, s3, url_table = MagicMock(), MagicMock(), MagicMock()
        s3.upload_file.side_effect = EndpointConnectionError(endpoint_url="https://x")
        url = save_and_upload_image(request, s3, url_table, "bucket", "a.jpg", imgs_dir="imgs")
        self.assertIsNone(url)
        url_table.put_item.assert_not_called()
        remove.assert_not_called()

    def test_retry_pending_uploads_only_retries_jpgs_and_deletes_uploaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            open(os.path.join(tmp, ".DS_Store"), "wb").close()
            os.mkdir(os.path.join(tmp, "000_subdir.jpg"))
            open(os.path.join(tmp, "2026-01-01_00-00-01_a.jpg"), "wb").close()
            open(os.path.join(tmp, "2026-01-01_00-00-02_b.jpg"), "wb").close()
            s3 = MagicMock()

            count = retry_pending_uploads(s3, "bucket", imgs_dir=tmp)

            self.assertEqual(count, 2)
            self.assertEqual(s3.upload_file.call_count, 2)
            self.assertTrue(os.path.exists(os.path.join(tmp, ".DS_Store")))
            self.assertFalse(os.path.exists(os.path.join(tmp, "2026-01-01_00-00-01_a.jpg")))
            self.assertFalse(os.path.exists(os.path.join(tmp, "2026-01-01_00-00-02_b.jpg")))

    def test_retry_pending_uploads_stops_on_first_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            p1 = os.path.join(tmp, "a.jpg")
            p2 = os.path.join(tmp, "b.jpg")
            open(p1, "wb").close()
            open(p2, "wb").close()
            s3 = MagicMock()
            s3.upload_file.side_effect = EndpointConnectionError(endpoint_url="https://x")

            count = retry_pending_uploads(s3, "bucket", imgs_dir=tmp)

            self.assertEqual(count, 0)
            s3.upload_file.assert_called_once_with(p1, "bucket", "a.jpg")
            self.assertTrue(os.path.exists(p1))
            self.assertTrue(os.path.exists(p2))

    def test_retry_pending_uploads_missing_dir_returns_zero(self):
        s3 = MagicMock()
        self.assertEqual(retry_pending_uploads(s3, "bucket", imgs_dir="/nonexistent/cat_finder_dir"), 0)
        s3.upload_file.assert_not_called()


class TestClassifyRequest(unittest.TestCase):
    def test_dark_frame_returns_none_label(self):
        request = MagicMock()
        request.make_array.return_value = np.full((16, 16, 3), 5, dtype=np.uint8)
        self.assertEqual(classify_request(request, MagicMock(), MagicMock(), ["neither", "checo"], 30), ("none", 1.0))

    def test_empty_outputs_returns_none_tuple(self):
        request, imx500, intrinsics = MagicMock(), MagicMock(), MagicMock(softmax=False)
        request.make_array.return_value = np.full((16, 16, 3), 150, dtype=np.uint8)
        imx500.get_outputs.return_value = None
        self.assertEqual(classify_request(request, imx500, intrinsics, ["neither", "checo"], 30), (None, 0.0))

    def test_bright_frame_returns_top_label_and_score(self):
        request, imx500, intrinsics = MagicMock(), MagicMock(), MagicMock(softmax=False)
        request.make_array.return_value = np.full((16, 16, 3), 150, dtype=np.uint8)
        imx500.get_outputs.return_value = [np.array([[0.05, 0.92, 0.03]])]
        label, score = classify_request(request, imx500, intrinsics, ["neither", "checo", "tuni"], 30)
        self.assertEqual(label, "checo")
        self.assertAlmostEqual(score, 0.92)


class TestProcessDetection(unittest.TestCase):
    def setUp(self):
        self.request = MagicMock()
        self.imx500 = MagicMock()
        self.intrinsics = MagicMock()
        self.intrinsics.softmax = False
        self.data_table = MagicMock()
        self.url_table = MagicMock()
        self.s3_client = MagicMock()
        self.labels = ["neither", "checo", "tuni"]

    def test_dark_image_returns_none(self):
        self.request.make_array.return_value = np.full((100, 100, 3), 5, dtype=np.uint8)
        result = process_detection(
            self.request, self.imx500, self.intrinsics,
            self.data_table, self.url_table, self.s3_client,
            self.labels, s3_bucket="bucket", darkness_threshold=30
        )
        self.assertEqual(result, "none")
        self.data_table.put_item.assert_not_called()

    @patch('cat_finder.os.path.exists', return_value=True)
    @patch('cat_finder.os.remove')
    @patch('cat_finder.os.makedirs')
    def test_dark_image_button_triggered(self, mock_makedirs, mock_remove, mock_exists):
        self.request.make_array.return_value = np.full((100, 100, 3), 5, dtype=np.uint8)
        self.s3_client.upload_file.return_value = None

        result = process_detection(
            self.request, self.imx500, self.intrinsics,
            self.data_table, self.url_table, self.s3_client,
            self.labels, s3_bucket="bucket",
            is_button_triggered=True, darkness_threshold=30
        )
        self.assertEqual(result, "none")
        self.data_table.put_item.assert_called_once()
        self.url_table.put_item.assert_called_once()
        mock_remove.assert_called_once()

    def test_consecutive_match_records_duration(self):
        self.request.make_array.return_value = np.full((100, 100, 3), 150, dtype=np.uint8)
        output = np.array([[0., 1., 0.]])
        self.imx500.get_outputs.return_value = [output]

        result = process_detection(
            self.request, self.imx500, self.intrinsics,
            self.data_table, self.url_table, self.s3_client,
            self.labels, s3_bucket="bucket",
            previous_label="checo", darkness_threshold=30, duration_seconds=44,
        )
        self.assertEqual(result, "checo")
        self.data_table.put_item.assert_called_once()
        item = self.data_table.put_item.call_args.kwargs["Item"]
        self.assertEqual(item["confidence"], 100)
        self.assertEqual(item["duration_seconds"], 44)

    def test_no_match_below_confidence(self):
        self.request.make_array.return_value = np.full((100, 100, 3), 150, dtype=np.uint8)
        output = np.array([[0.4, 0.5, 0.1]])
        self.imx500.get_outputs.return_value = [output]

        result = process_detection(
            self.request, self.imx500, self.intrinsics,
            self.data_table, self.url_table, self.s3_client,
            self.labels, s3_bucket="bucket",
            previous_label="checo", darkness_threshold=30
        )
        self.assertEqual(result, "checo")
        self.data_table.put_item.assert_not_called()

    def test_no_consecutive_match(self):
        self.request.make_array.return_value = np.full((100, 100, 3), 150, dtype=np.uint8)
        output = np.array([[0.05, 0.90, 0.05]])
        self.imx500.get_outputs.return_value = [output]

        result = process_detection(
            self.request, self.imx500, self.intrinsics,
            self.data_table, self.url_table, self.s3_client,
            self.labels, s3_bucket="bucket",
            previous_label="tuni", darkness_threshold=30
        )
        self.assertEqual(result, "checo")
        self.data_table.put_item.assert_not_called()

    @patch('cat_finder.os.path.exists', return_value=True)
    @patch('cat_finder.os.remove')
    @patch('cat_finder.os.makedirs')
    def test_button_triggered_with_upload_failure_keeps_image(self, mock_makedirs, mock_remove, mock_exists):
        self.request.make_array.return_value = np.full((100, 100, 3), 150, dtype=np.uint8)
        output = np.array([[0.05, 0.90, 0.05]])
        self.imx500.get_outputs.return_value = [output]
        self.s3_client.upload_file.side_effect = ClientError(
            {"Error": {"Code": "500", "Message": "Error"}}, "upload_file"
        )

        result = process_detection(
            self.request, self.imx500, self.intrinsics,
            self.data_table, self.url_table, self.s3_client,
            self.labels, s3_bucket="bucket",
            is_button_triggered=True, previous_label="checo", darkness_threshold=30
        )
        self.assertEqual(result, "checo")
        mock_remove.assert_not_called()
        self.s3_client.upload_file.assert_called_once()
        self.url_table.put_item.assert_not_called()

    def test_exactly_75_percent_does_not_confirm_a_detection(self):
        self.request.make_array.return_value = np.array([30])
        self.imx500.get_outputs.return_value = [np.array([[0.20, 0.75, 0.05]])]
        result = process_detection(
            self.request, self.imx500, self.intrinsics, self.data_table, self.url_table,
            self.s3_client, self.labels, previous_label="checo",
        )
        self.assertEqual(result, "checo")
        self.data_table.put_item.assert_not_called()

    @patch('cat_finder.os.makedirs')
    def test_button_does_not_save_or_upload_neither(self, makedirs):
        self.request.make_array.return_value = np.array([150])
        self.imx500.get_outputs.return_value = [np.array([[0.90, 0.05, 0.05]])]
        result = process_detection(
            self.request, self.imx500, self.intrinsics, self.data_table, self.url_table,
            self.s3_client, self.labels, is_button_triggered=True, s3_bucket="bucket",
        )
        self.assertEqual(result, "neither")
        self.request.save.assert_not_called()
        self.s3_client.upload_file.assert_not_called()
        self.url_table.put_item.assert_not_called()

    @patch('cat_finder.os.makedirs')
    @patch('cat_finder.os.path.exists', return_value=True)
    @patch('cat_finder.os.remove')
    @patch('cat_finder.uuid.uuid4', return_value="frame")
    @patch('cat_finder.datetime')
    def test_button_upload_links_the_saved_frame_to_the_detection(self, clock, uuid4, remove, exists, makedirs):
        clock.now.return_value = datetime(2026, 4, 9, 7, 8, 3)
        stamp = "2026-04-09_07-08-03"
        name = f"{stamp}_frame.jpg"
        path = os.path.join("imgs", name)
        self.request.make_array.return_value = np.array([50])
        self.imx500.get_outputs.return_value = [np.array([[0.03, 0.91, 0.06]])]
        for threshold, label, confidence in [(69, "none", 100), (30, "checo", 91)]:
            with self.subTest(threshold=threshold):
                for mock in (self.request, self.data_table, self.url_table, self.s3_client, makedirs, remove, exists):
                    mock.reset_mock()
                result = process_detection(
                    self.request, self.imx500, self.intrinsics, self.data_table, self.url_table,
                    self.s3_client, self.labels, s3_bucket="bucket", previous_label="checo",
                    is_button_triggered=True, darkness_threshold=threshold, imgs_dir="imgs",
                )
                self.assertEqual(result, label)
                self.data_table.put_item.assert_called_once_with(Item={
                    "Date": "2026-04-09", "Timestamp": stamp, "image_name": name,
                    "label": label, "confidence": confidence,
                })
                makedirs.assert_called_once_with("imgs", exist_ok=True)
                self.request.save.assert_called_once_with("main", path)
                self.s3_client.upload_file.assert_called_once_with(path, "bucket", name)
                self.url_table.put_item.assert_called_once_with(Item={
                    "URL": "url", "URL_value": f"https://bucket.s3.amazonaws.com/{name}",
                })
                exists.assert_called_once_with(path)
                remove.assert_called_once_with(path)


class TestButtonPressed(unittest.TestCase):
    def test_sets_event_on_falling_edge(self):
        event = threading.Event()
        button_pressed(event, gpio=17, level=0, tick=0)
        self.assertTrue(event.is_set())

    def test_ignores_non_zero_level(self):
        event = threading.Event()
        button_pressed(event, gpio=17, level=1, tick=0)
        self.assertFalse(event.is_set())


class TestProcessDetectionNeitherLabel(unittest.TestCase):
    def setUp(self):
        self.request = MagicMock()
        self.imx500 = MagicMock()
        self.intrinsics = MagicMock()
        self.intrinsics.softmax = False
        self.data_table = MagicMock()
        self.url_table = MagicMock()
        self.s3_client = MagicMock()
        self.labels = ["neither", "checo", "tuni"]

    def test_neither_label_not_logged(self):
        self.request.make_array.return_value = np.full((100, 100, 3), 150, dtype=np.uint8)
        output = np.array([[0.90, 0.05, 0.05]])
        self.imx500.get_outputs.return_value = [output]

        result = process_detection(
            self.request, self.imx500, self.intrinsics,
            self.data_table, self.url_table, self.s3_client,
            self.labels, s3_bucket="bucket",
            previous_label="neither", darkness_threshold=30
        )
        self.assertEqual(result, "neither")
        self.data_table.put_item.assert_not_called()

    def test_empty_results_returns_previous_label(self):
        self.request.make_array.return_value = np.full((100, 100, 3), 150, dtype=np.uint8)
        self.imx500.get_outputs.return_value = None

        result = process_detection(
            self.request, self.imx500, self.intrinsics,
            self.data_table, self.url_table, self.s3_client,
            self.labels, s3_bucket="bucket",
            previous_label="tuni", darkness_threshold=30
        )
        self.assertEqual(result, "tuni")
        self.data_table.put_item.assert_not_called()

    def test_consecutive_match_no_button_logs_but_no_upload(self):
        self.request.make_array.return_value = np.full((100, 100, 3), 150, dtype=np.uint8)
        output = np.array([[0.05, 0.90, 0.05]])
        self.imx500.get_outputs.return_value = [output]

        result = process_detection(
            self.request, self.imx500, self.intrinsics,
            self.data_table, self.url_table, self.s3_client,
            self.labels, s3_bucket="bucket",
            is_button_triggered=False, previous_label="checo", darkness_threshold=30
        )
        self.assertEqual(result, "checo")
        self.data_table.put_item.assert_called_once()
        self.s3_client.upload_file.assert_not_called()
        self.url_table.put_item.assert_not_called()


FULL_ENV = {
    'AWS_ACCESS_KEY_ID': 'key',
    'AWS_SECRET_ACCESS_KEY': 'secret',
    'AWS_REGION': 'us-east-1',
    'DYNAMODB_DATA_TABLE_NAME': 'data',
    'DYNAMODB_URL_TABLE_NAME': 'urls',
    'S3_BUCKET_NAME': 'bucket',
}


class TestMainEnvValidation(unittest.TestCase):
    def _env_with_mutmut(self, env_dict):
        mutant = os.environ.get('MUTANT_UNDER_TEST')
        if mutant is not None:
            env_dict['MUTANT_UNDER_TEST'] = mutant
        return env_dict

    @patch('cat_finder.install_signal_handlers')
    @patch('cat_finder.load_dotenv')
    @patch('cat_finder.boto3')
    def test_missing_env_vars_exits(self, mock_boto3, mock_dotenv, mock_sig):
        from cat_finder import main
        with patch.dict('os.environ', self._env_with_mutmut({}), clear=True):
            with self.assertRaises(SystemExit) as ctx:
                main()
            error_msg = str(ctx.exception)
            for var in REQUIRED_ENV_VARS:
                self.assertIn(var, error_msg)

    @patch('cat_finder.install_signal_handlers')
    @patch('cat_finder.load_dotenv')
    @patch('cat_finder.boto3')
    def test_partial_env_vars_exits(self, mock_boto3, mock_dotenv, mock_sig):
        from cat_finder import main
        partial_env = self._env_with_mutmut({
            'AWS_ACCESS_KEY_ID': 'key',
            'AWS_SECRET_ACCESS_KEY': 'secret',
            'AWS_REGION': 'us-east-1',
        })
        with patch.dict('os.environ', partial_env, clear=True):
            with self.assertRaises(SystemExit) as ctx:
                main()
            error_msg = str(ctx.exception)
            self.assertIn('DYNAMODB_DATA_TABLE_NAME', error_msg)
            self.assertIn('S3_BUCKET_NAME', error_msg)
            self.assertNotIn('AWS_ACCESS_KEY_ID', error_msg)


class TestTimestampedStream(unittest.TestCase):
    TIME = r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d "

    def write(self, *chunks):
        out = io.StringIO()
        stream = TimestampedStream(out)
        for chunk in chunks:
            stream.write(chunk)
        return out.getvalue()

    def test_prefixes_each_line(self):
        self.assertRegex(self.write("a\nb\n"), rf"^{self.TIME}a\n{self.TIME}b\n$")

    def test_prefixes_only_at_line_start(self):
        self.assertRegex(self.write("ab", "cd", "\n"), rf"^{self.TIME}abcd\n$")

    def test_empty_lines_get_no_prefix(self):
        self.assertEqual(self.write("\n\n"), "\n\n")

    def test_progress_bar_redraw_stays_on_one_line(self):
        out = self.write("10%\r", "20%\r")
        self.assertEqual(out.count(":"), 2)
        self.assertTrue(out.endswith("10%\r20%\r"))

    def test_passes_other_attributes_through(self):
        inner = MagicMock()
        stream = TimestampedStream(inner)
        stream.flush()
        inner.flush.assert_called_once()
        self.assertIs(stream.encoding, inner.encoding)


class TestSetupOutputStreams(unittest.TestCase):
    def test_line_buffers_and_wraps_both_streams(self):
        out, err = MagicMock(), MagicMock()
        with patch('sys.stdout', out), patch('sys.stderr', err):
            setup_output_streams()
            self.assertIsInstance(sys.stdout, TimestampedStream)
            self.assertIsInstance(sys.stderr, TimestampedStream)
        out.reconfigure.assert_called_once_with(line_buffering=True)
        err.reconfigure.assert_called_once_with(line_buffering=True)

    def test_real_streams_become_line_buffered(self):
        out = io.TextIOWrapper(io.BytesIO())
        err = io.TextIOWrapper(io.BytesIO())
        with patch('sys.stdout', out), patch('sys.stderr', err):
            setup_output_streams()
            sys.stdout.write("ready")
            sys.stderr.write("diagnostic")
            sys.stdout.flush()
            sys.stderr.flush()
        self.assertTrue(out.line_buffering)
        self.assertTrue(err.line_buffering)
        self.assertTrue(out.buffer.getvalue().endswith(b"ready"))
        self.assertTrue(err.buffer.getvalue().endswith(b"diagnostic"))

    def test_streams_without_reconfigure_are_still_wrapped(self):
        with patch('sys.stdout', io.StringIO()), patch('sys.stderr', io.StringIO()):
            setup_output_streams()
            self.assertIsInstance(sys.stdout, TimestampedStream)


class TestLoadSettings(unittest.TestCase):
    @patch('cat_finder.load_dotenv')
    def test_returns_every_required_setting(self, mock_dotenv):
        with patch.dict('os.environ', FULL_ENV, clear=True):
            self.assertEqual(load_settings(), FULL_ENV)
        mock_dotenv.assert_called_once()

    @patch('cat_finder.load_dotenv')
    def test_empty_value_counts_as_missing(self, mock_dotenv):
        env = dict(FULL_ENV, S3_BUCKET_NAME='')
        with patch.dict('os.environ', env, clear=True):
            with self.assertRaises(SystemExit) as ctx:
                load_settings()
        self.assertEqual(str(ctx.exception), "Missing required environment variables: S3_BUCKET_NAME")

    @patch('cat_finder.load_dotenv')
    def test_lists_every_missing_setting(self, mock_dotenv):
        env = {k: v for k, v in FULL_ENV.items() if k not in ('AWS_REGION', 'S3_BUCKET_NAME')}
        with patch.dict('os.environ', env, clear=True):
            with self.assertRaises(SystemExit) as ctx:
                load_settings()
        self.assertEqual(str(ctx.exception), "Missing required environment variables: AWS_REGION, S3_BUCKET_NAME")


class TestCreateAwsClients(unittest.TestCase):
    @patch('cat_finder.boto3')
    def test_uses_settings_and_retry_config(self, mock_boto3):
        mock_boto3.resource.return_value.Table.side_effect = lambda name: f"table:{name}"
        data_table, url_table, s3_client = create_aws_clients(FULL_ENV)
        expected = dict(aws_access_key_id='key', aws_secret_access_key='secret',
                        region_name='us-east-1', config=AWS_CONFIG)
        mock_boto3.resource.assert_called_once_with('dynamodb', **expected)
        mock_boto3.client.assert_called_once_with('s3', **expected)
        self.assertEqual((data_table, url_table), ("table:data", "table:urls"))
        self.assertIs(s3_client, mock_boto3.client.return_value)


class TestConnectGpio(unittest.TestCase):
    @patch('cat_finder.pigpio')
    def test_sets_up_button_pin_with_pull_up_and_debounce(self, mock_pigpio):
        pi = mock_pigpio.pi.return_value
        pi.connected = True
        self.assertIs(connect_gpio(17), pi)
        pi.set_mode.assert_called_once_with(17, mock_pigpio.INPUT)
        pi.set_pull_up_down.assert_called_once_with(17, mock_pigpio.PUD_UP)
        pi.set_glitch_filter.assert_called_once_with(17, BUTTON_GLITCH_FILTER_US)

    @patch('cat_finder.pigpio')
    def test_exits_when_daemon_is_not_running(self, mock_pigpio):
        mock_pigpio.pi.return_value.connected = False
        with self.assertRaises(SystemExit) as ctx:
            connect_gpio()
        self.assertEqual(ctx.exception.code, "Failed to connect to pigpio daemon")
        mock_pigpio.pi.return_value.set_mode.assert_not_called()


class TestLoadModel(unittest.TestCase):
    @patch('cat_finder.IMX500')
    def test_uses_network_intrinsics_and_labels(self, mock_imx):
        intrinsics = MagicMock(task="classification", labels=["neither", "checo", "tuni"])
        mock_imx.return_value.network_intrinsics = intrinsics
        imx500, got_intrinsics, labels = load_model("model.rpk")
        mock_imx.assert_called_once_with("model.rpk")
        self.assertIs(got_intrinsics, intrinsics)
        self.assertEqual(labels, ["neither", "checo", "tuni"])
        intrinsics.update_with_defaults.assert_called_once()

    @patch('cat_finder.NetworkIntrinsics')
    @patch('cat_finder.IMX500')
    def test_missing_intrinsics_default_to_classification(self, mock_imx, mock_intrinsics_cls):
        mock_imx.return_value.network_intrinsics = None
        mock_intrinsics_cls.return_value.labels = ["a"]
        _, intrinsics, _ = load_model()
        self.assertIs(intrinsics, mock_intrinsics_cls.return_value)
        self.assertEqual(intrinsics.task, "classification")
        intrinsics.update_with_defaults.assert_called_once()

    @patch('cat_finder.IMX500')
    def test_other_network_types_exit(self, mock_imx):
        mock_imx.return_value.network_intrinsics = MagicMock(task="object detection")
        with self.assertRaises(SystemExit):
            load_model()

    @patch('cat_finder.IMX500')
    def test_reads_labels_file_when_network_has_none(self, mock_imx):
        mock_imx.return_value.network_intrinsics = MagicMock(task="classification", labels=None)
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write("neither\ncheco\ntuni\n")
        try:
            _, _, labels = load_model(labels_path=f.name)
        finally:
            os.remove(f.name)
        self.assertEqual(labels, ["neither", "checo", "tuni"])


class TestCamera(unittest.TestCase):
    def test_day_frame_rate_env_parsing_and_cap(self):
        intrinsics = MagicMock(inference_rate=30.0)
        with patch.dict("os.environ", {}, clear=True), patch("builtins.print") as mock_print:
            self.assertEqual(day_frame_rate(intrinsics), DEFAULT_DAY_FRAME_RATE)
            mock_print.assert_not_called()
        for val, expected in [("1", 1.0), ("2", 2.0), ("5.5", 5.5), ("30", 30.0), ("60", 30.0)]:
            with self.subTest(val=val):
                with patch.dict("os.environ", {"DAY_FRAME_RATE": val}, clear=True):
                    self.assertEqual(day_frame_rate(intrinsics), expected)
        for bad in ("0", "-2", "abc", "nan", "inf"):
            with self.subTest(bad=bad):
                with patch.dict("os.environ", {"DAY_FRAME_RATE": bad}, clear=True):
                    self.assertEqual(day_frame_rate(intrinsics), DEFAULT_DAY_FRAME_RATE)
        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(day_frame_rate(MagicMock(inference_rate=1.0)), 1.0)
            self.assertEqual(day_frame_rate(MagicMock(inference_rate=0)), DEFAULT_DAY_FRAME_RATE)

    @patch('cat_finder.Picamera2')
    def test_create_camera_uses_day_frame_rate(self, mock_picam):
        imx500 = MagicMock(camera_num=1)
        intrinsics = MagicMock(inference_rate=30)
        with patch.dict("os.environ", {}, clear=True):
            picam2, config = create_camera(imx500, intrinsics)
        mock_picam.assert_called_once_with(1)
        picam2.create_preview_configuration.assert_called_once_with(
            controls={"FrameRate": DEFAULT_DAY_FRAME_RATE}, buffer_count=CAMERA_BUFFER_COUNT
        )
        self.assertIs(config, picam2.create_preview_configuration.return_value)

    @patch('cat_finder.Picamera2')
    def test_create_camera_honors_day_frame_rate_env(self, mock_picam):
        imx500 = MagicMock(camera_num=1)
        intrinsics = MagicMock(inference_rate=30)
        with patch.dict("os.environ", {"DAY_FRAME_RATE": "5"}, clear=True):
            picam2, _ = create_camera(imx500, intrinsics)
        picam2.create_preview_configuration.assert_called_once_with(
            controls={"FrameRate": 5.0}, buffer_count=CAMERA_BUFFER_COUNT
        )
        mock_picam.reset_mock()
        with patch.dict("os.environ", {"DAY_FRAME_RATE": "60"}, clear=True):
            picam2, _ = create_camera(imx500, intrinsics)
        picam2.create_preview_configuration.assert_called_once_with(
            controls={"FrameRate": 30.0}, buffer_count=CAMERA_BUFFER_COUNT
        )

    def test_start_camera_sets_aspect_ratio_only_when_asked(self):
        for preserve in (True, False):
            picam2, imx500 = MagicMock(), MagicMock()
            start_camera(picam2, "config", imx500, MagicMock(preserve_aspect_ratio=preserve))
            picam2.start.assert_called_once_with("config")
            imx500.show_network_fw_progress_bar.assert_called_once()
            self.assertEqual(imx500.set_auto_aspect_ratio.called, preserve)


class TestRegisterButton(unittest.TestCase):
    @patch('cat_finder.pigpio')
    def test_falling_edge_sets_the_event(self, mock_pigpio):
        pi, event = MagicMock(), threading.Event()
        register_button(pi, event, button_pin=17)
        pin, edge, callback = pi.callback.call_args[0]
        self.assertEqual((pin, edge), (17, mock_pigpio.FALLING_EDGE))
        callback(17, 1, 0)
        self.assertFalse(event.is_set())
        callback(17, 0, 0)
        self.assertTrue(event.is_set())


class TestRunButtonCapture(unittest.TestCase):
    @patch('cat_finder.process_detection', return_value="checo")
    def test_captures_with_button_flag_and_releases(self, mock_detect):
        picam2 = MagicMock()
        request = picam2.capture_request.return_value
        result = run_button_capture(
            picam2, "imx", "intr", "data", "urls", "s3", ["neither", "checo"], "bucket"
        )
        self.assertEqual(result, "checo")
        mock_detect.assert_called_once_with(
            request, "imx", "intr", "data", "urls", "s3", ["neither", "checo"],
            s3_bucket="bucket", is_button_triggered=True,
            previous_label=None, darkness_threshold=DARKNESS_THRESHOLD, imgs_dir=IMGS_DIR,
        )
        request.release.assert_called_once()

    @patch('cat_finder.process_detection', side_effect=RuntimeError("boom"))
    def test_releases_request_on_error(self, mock_detect):
        picam2 = MagicMock()
        with self.assertRaises(RuntimeError):
            run_button_capture(picam2, "imx", "intr", "data", "urls", "s3", ["neither"], "bucket")
        picam2.capture_request.return_value.release.assert_called_once()


class TestRunDetectionCycle(unittest.TestCase):
    def setUp(self):
        self.picam2 = MagicMock()
        self.req1 = MagicMock(name="req1")
        self.req2 = MagicMock(name="req2")
        self.picam2.capture_request.side_effect = [self.req1, self.req2]

    @patch('cat_finder.time.sleep')
    @patch('cat_finder.process_detection', return_value="checo")
    @patch('cat_finder.classify_request', return_value=("checo", 0.92))
    def test_confident_cat_triggers_quick_confirmation(self, mock_classify, mock_detect, mock_sleep):
        result = run_detection_cycle(
            self.picam2, "imx", "intr", "data", "urls", "s3", ["neither", "checo"], "bucket",
            duration_seconds=43, confirm_delay=1.5,
        )
        self.assertEqual(result, "checo")
        mock_classify.assert_called_once_with(self.req1, "imx", "intr", ["neither", "checo"], DARKNESS_THRESHOLD)
        self.req1.release.assert_called_once()
        mock_sleep.assert_called_once_with(1.5)
        mock_detect.assert_called_once_with(
            self.req2, "imx", "intr", "data", "urls", "s3", ["neither", "checo"],
            s3_bucket="bucket", is_button_triggered=False,
            previous_label="checo", darkness_threshold=DARKNESS_THRESHOLD,
            duration_seconds=43, imgs_dir=IMGS_DIR,
        )
        self.req2.release.assert_called_once()

    @patch('cat_finder.time.sleep')
    @patch('cat_finder.process_detection')
    @patch('cat_finder.classify_request')
    def test_non_cat_or_low_confidence_skips_second_frame(self, mock_classify, mock_detect, mock_sleep):
        for outcome in [("none", 1.0), ("neither", 0.99), (None, 0.0), ("checo", 0.75)]:
            with self.subTest(outcome=outcome):
                self.picam2.reset_mock()
                self.req1.reset_mock()
                self.picam2.capture_request.side_effect = [self.req1]
                mock_classify.return_value = outcome
                mock_detect.reset_mock()
                mock_sleep.reset_mock()

                result = run_detection_cycle(
                    self.picam2, "imx", "intr", "data", "urls", "s3", ["neither", "checo"], "bucket"
                )
                self.assertEqual(result, outcome[0])
                self.req1.release.assert_called_once()
                mock_sleep.assert_not_called()
                mock_detect.assert_not_called()

    @patch('cat_finder.time.sleep')
    @patch('cat_finder.process_detection', side_effect=RuntimeError("boom"))
    @patch('cat_finder.classify_request', return_value=("checo", 0.95))
    def test_releases_confirm_request_on_error(self, mock_classify, mock_detect, mock_sleep):
        with self.assertRaises(RuntimeError):
            run_detection_cycle(
                self.picam2, "imx", "intr", "data", "urls", "s3", ["neither", "checo"], "bucket"
            )
        self.req1.release.assert_called_once()
        self.req2.release.assert_called_once()


class TestSignalHandlers(unittest.TestCase):
    @patch('cat_finder.signal.signal')
    def test_sigterm_raises_keyboard_interrupt(self, mock_signal):
        install_signal_handlers()
        sig, handler = mock_signal.call_args.args
        self.assertEqual(sig, signal.SIGTERM)
        with self.assertRaises(KeyboardInterrupt):
            handler(signal.SIGTERM, None)


class TestNightSampleCollection(unittest.TestCase):
    def test_night_sample_collection_enabled_env_parsing(self):
        for val, expected in [("1", True), ("true", True), ("YES", True), ("0", False), ("", False)]:
            with self.subTest(val=val):
                with patch.dict("os.environ", {"COLLECT_NIGHT_SAMPLES": val}, clear=True):
                    self.assertIs(night_sample_collection_enabled(), expected)

    @patch('cat_finder.datetime')
    def test_capture_night_sample_switches_exposure_saves_and_restores_day_mode(self, mock_dt):
        mock_dt.now.return_value = datetime(2026, 12, 21, 18, 0, 0)
        picam2 = MagicMock()
        intrinsics = MagicMock(inference_rate=30.0)

        unsettled = MagicMock()
        unsettled.get_metadata.return_value = {"ExposureTime": 33_000, "AnalogueGain": 6.0}
        settled = MagicMock()
        settled.get_metadata.return_value = {"ExposureTime": 4_000_000, "AnalogueGain": 16.0}
        final_req = MagicMock()
        final_req.make_array.return_value = np.full((16, 16, 4), 40, dtype=np.uint8)
        drain_reqs = [MagicMock() for _ in range(CAMERA_BUFFER_COUNT)]
        picam2.capture_request.side_effect = [unsettled, settled, final_req, *drain_reqs]

        with tempfile.TemporaryDirectory() as tmp:
            path = capture_night_sample(picam2, intrinsics, samples_dir=tmp, max_files=5)

            expected_path = os.path.join(tmp, "2026-12-21_18-00-00_exp4s_g16.jpg")
            self.assertEqual(path, expected_path)
            final_req.save.assert_called_once_with("main", expected_path)
            self.assertEqual(picam2.set_controls.call_args_list, [
                call({
                    "AeEnable": False,
                    "FrameDurationLimits": (4_020_000, 4_020_000),
                    "ExposureTime": 4_000_000,
                    "AnalogueGain": 16.0,
                }),
                call({
                    "AeEnable": True,
                    "FrameDurationLimits": (500_000, 500_000),
                }),
            ])
            for req in (unsettled, settled, final_req, *drain_reqs):
                req.release.assert_called_once()

    def test_capture_night_sample_skips_when_cap_reached(self):
        picam2 = MagicMock()
        intrinsics = MagicMock(inference_rate=30.0)
        with tempfile.TemporaryDirectory() as tmp:
            open(os.path.join(tmp, "a.jpg"), "wb").close()
            open(os.path.join(tmp, "b.jpg"), "wb").close()
            self.assertIsNone(capture_night_sample(picam2, intrinsics, samples_dir=tmp, max_files=2))
        picam2.set_controls.assert_not_called()

    def test_capture_night_sample_skips_when_exposure_never_settles(self):
        picam2 = MagicMock()
        intrinsics = MagicMock(inference_rate=30.0)
        unsettled = [MagicMock() for _ in range(2)]
        for req in unsettled:
            req.get_metadata.return_value = {"ExposureTime": 33_000, "AnalogueGain": 6.0}
        drain_reqs = [MagicMock() for _ in range(CAMERA_BUFFER_COUNT)]
        picam2.capture_request.side_effect = [*unsettled, *drain_reqs]

        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(capture_night_sample(picam2, intrinsics, samples_dir=tmp, max_settle=2))
            self.assertEqual(os.listdir(tmp), [])
        self.assertEqual(picam2.set_controls.call_args_list[-1], call({
            "AeEnable": True,
            "FrameDurationLimits": (500_000, 500_000),
        }))

    def test_capture_night_sample_restores_day_mode_on_error(self):
        picam2 = MagicMock()
        intrinsics = MagicMock(inference_rate=30.0)
        drain_reqs = [MagicMock() for _ in range(CAMERA_BUFFER_COUNT)]
        picam2.capture_request.side_effect = [RuntimeError("boom"), *drain_reqs]

        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(capture_night_sample(picam2, intrinsics, samples_dir=tmp))
        self.assertEqual(picam2.set_controls.call_args_list[-1], call({
            "AeEnable": True,
            "FrameDurationLimits": (500_000, 500_000),
        }))


class TestDayNeitherSampleCollection(unittest.TestCase):
    def test_day_neither_sample_collection_enabled_env_parsing(self):
        for val, expected in [("1", True), ("true", True), ("YES", True), ("0", False), ("", False)]:
            with self.subTest(val=val):
                with patch.dict("os.environ", {"COLLECT_DAY_NEITHER_SAMPLES": val}, clear=True):
                    self.assertIs(day_neither_sample_collection_enabled(), expected)

    @patch('cat_finder.datetime')
    def test_capture_day_neither_sample_saves_and_releases(self, mock_dt):
        mock_dt.now.return_value = datetime(2026, 12, 22, 11, 30, 0)
        picam2 = MagicMock()
        req = picam2.capture_request.return_value
        with tempfile.TemporaryDirectory() as tmp:
            path = capture_day_neither_sample(picam2, samples_dir=tmp, max_files=5)
            expected = os.path.join(tmp, "2026-12-22_11-30-00_neither.jpg")
            self.assertEqual(path, expected)
            req.save.assert_called_once_with("main", expected)
            req.release.assert_called_once()

    def test_capture_day_neither_sample_skips_when_cap_reached(self):
        picam2 = MagicMock()
        with tempfile.TemporaryDirectory() as tmp:
            open(os.path.join(tmp, "a.jpg"), "wb").close()
            self.assertIsNone(capture_day_neither_sample(picam2, samples_dir=tmp, max_files=1))
        picam2.capture_request.assert_not_called()

    def test_capture_day_neither_sample_releases_on_save_error(self):
        picam2 = MagicMock()
        req = picam2.capture_request.return_value
        req.save.side_effect = RuntimeError("disk error")
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(capture_day_neither_sample(picam2, samples_dir=tmp))
        req.release.assert_called_once()


class TestMainWiring(unittest.TestCase):
    def test_wires_setup_monotonic_timing_and_instant_button(self):
        import cat_finder

        picam2, pi = MagicMock(), MagicMock()
        # Simulate:
        #   t=100.0 -> scheduled cycle 1 (duration=41, next_tick=141.0)
        #   t=102.0 -> wait(timeout=39.0) wakes early because button pressed at t=112.0
        #   t=112.0 -> button capture runs (does not alter last_cycle_time/next_tick)
        #   t=114.0 -> wait(timeout=27.0) finishes at t=141.0
        #   t=141.0 -> scheduled cycle 2 (elapsed=41.0 -> duration=41)
        #   t=143.0 -> wait(timeout=39.0) raises KeyboardInterrupt
        times = iter([100.0, 100.0, 102.0, 112.0, 114.0, 141.0, 143.0])

        event = threading.Event()
        wait_timeouts = []

        def fake_wait(timeout=None):
            wait_timeouts.append(timeout)
            if len(wait_timeouts) == 1:
                event.set()
                return True
            if len(wait_timeouts) == 2:
                return False
            raise KeyboardInterrupt()

        event.wait = fake_wait

        with patch.multiple(
            cat_finder,
            setup_output_streams=DEFAULT, install_signal_handlers=DEFAULT,
            load_settings=DEFAULT, create_aws_clients=DEFAULT,
            night_sample_collection_enabled=DEFAULT,
            day_neither_sample_collection_enabled=DEFAULT,
            connect_gpio=DEFAULT, load_model=DEFAULT, create_camera=DEFAULT,
            register_button=DEFAULT, start_camera=DEFAULT,
            retry_pending_uploads=DEFAULT, run_detection_cycle=DEFAULT,
            run_button_capture=DEFAULT,
        ) as mocks, patch('cat_finder.threading.Event', return_value=event), \
                patch('cat_finder.time.monotonic', side_effect=lambda: next(times)):
            mocks['load_settings'].return_value = FULL_ENV
            mocks['night_sample_collection_enabled'].return_value = False
            mocks['day_neither_sample_collection_enabled'].return_value = False
            mocks['create_aws_clients'].return_value = ("data", "urls", "s3")
            mocks['connect_gpio'].return_value = pi
            mocks['load_model'].return_value = ("imx", "intr", ["neither", "checo"])
            mocks['create_camera'].return_value = (picam2, "config")
            cat_finder.main()

        mocks['setup_output_streams'].assert_called_once_with()
        mocks['install_signal_handlers'].assert_called_once_with()
        mocks['create_aws_clients'].assert_called_once_with(FULL_ENV)
        mocks['create_camera'].assert_called_once_with("imx", "intr")
        mocks['start_camera'].assert_called_once_with(picam2, "config", "imx", "intr")
        mocks['register_button'].assert_called_once_with(pi, event)
        mocks['run_button_capture'].assert_called_once_with(
            picam2, "imx", "intr", "data", "urls", "s3", ["neither", "checo"], "bucket"
        )
        self.assertEqual(mocks['run_detection_cycle'].call_args_list, [
            call(picam2, "imx", "intr", "data", "urls", "s3", ["neither", "checo"], "bucket", duration_seconds=41),
            call(picam2, "imx", "intr", "data", "urls", "s3", ["neither", "checo"], "bucket", duration_seconds=41),
        ])
        self.assertEqual(mocks['retry_pending_uploads'].call_args_list, [call("s3", "bucket"), call("s3", "bucket")])
        self.assertEqual(wait_timeouts, [39.0, 27.0, 39.0])
        picam2.stop.assert_called_once()
        pi.stop.assert_called_once()

    def test_jitter_preserves_phase_and_handles_subsecond_and_zero_remaining(self):
        import cat_finder

        picam2, pi = MagicMock(), MagicMock()
        # t=100.0 -> cycle 1 (next_tick=141.0), finishes at 140.5 -> wait(0.5)
        # t=142.0 (1s jitter) -> cycle 2 (elapsed=42.0, next_tick=182.0, NOT 183.0), finishes at 182.0 -> remaining=0.0 (no wait)
        # t=182.0 -> cycle 3 (elapsed=40.0, next_tick=223.0), finishes at 183.0 -> wait(40.0) raises KeyboardInterrupt
        times = iter([100.0, 100.0, 140.5, 142.0, 182.0, 182.0, 183.0])

        event = threading.Event()
        wait_timeouts = []

        def fake_wait(timeout=None):
            wait_timeouts.append(timeout)
            if len(wait_timeouts) >= 2:
                raise KeyboardInterrupt()
            return False

        event.wait = fake_wait

        with patch.multiple(
            cat_finder,
            setup_output_streams=DEFAULT, install_signal_handlers=DEFAULT,
            load_settings=DEFAULT, create_aws_clients=DEFAULT,
            night_sample_collection_enabled=DEFAULT,
            day_neither_sample_collection_enabled=DEFAULT,
            connect_gpio=DEFAULT, load_model=DEFAULT, create_camera=DEFAULT,
            register_button=DEFAULT, start_camera=DEFAULT,
            retry_pending_uploads=DEFAULT, run_detection_cycle=DEFAULT,
            run_button_capture=DEFAULT,
        ) as mocks, patch('cat_finder.threading.Event', return_value=event), \
                patch('cat_finder.time.monotonic', side_effect=lambda: next(times)):
            mocks['load_settings'].return_value = FULL_ENV
            mocks['night_sample_collection_enabled'].return_value = False
            mocks['day_neither_sample_collection_enabled'].return_value = False
            mocks['create_aws_clients'].return_value = ("data", "urls", "s3")
            mocks['connect_gpio'].return_value = pi
            mocks['load_model'].return_value = ("imx", "intr", ["neither", "checo"])
            mocks['create_camera'].return_value = (picam2, "config")
            cat_finder.main()

        self.assertEqual(mocks['run_detection_cycle'].call_args_list, [
            call(picam2, "imx", "intr", "data", "urls", "s3", ["neither", "checo"], "bucket", duration_seconds=41),
            call(picam2, "imx", "intr", "data", "urls", "s3", ["neither", "checo"], "bucket", duration_seconds=42),
            call(picam2, "imx", "intr", "data", "urls", "s3", ["neither", "checo"], "bucket", duration_seconds=40),
        ])
        self.assertEqual(wait_timeouts, [0.5, 40.0])

    def test_slow_cycle_records_actual_elapsed_and_resets_schedule(self):
        import cat_finder

        picam2, pi = MagicMock(), MagicMock()
        # Cycle 1 at t=100 finishes at t=182 (exact boundary: next_tick+41 == 182 == now) ->
        # cycle 2 runs at t=182 with duration_seconds=82 and resets next_tick=223.
        times = iter([100.0, 100.0, 182.0, 182.0, 184.0])

        event = threading.Event()
        wait_timeouts = []

        def fake_wait(timeout=None):
            wait_timeouts.append(timeout)
            raise KeyboardInterrupt()

        event.wait = fake_wait

        with patch.multiple(
            cat_finder,
            setup_output_streams=DEFAULT, install_signal_handlers=DEFAULT,
            load_settings=DEFAULT, create_aws_clients=DEFAULT,
            night_sample_collection_enabled=DEFAULT,
            day_neither_sample_collection_enabled=DEFAULT,
            connect_gpio=DEFAULT, load_model=DEFAULT, create_camera=DEFAULT,
            register_button=DEFAULT, start_camera=DEFAULT,
            retry_pending_uploads=DEFAULT, run_detection_cycle=DEFAULT,
            run_button_capture=DEFAULT,
        ) as mocks, patch('cat_finder.threading.Event', return_value=event), \
                patch('cat_finder.time.monotonic', side_effect=lambda: next(times)):
            mocks['load_settings'].return_value = FULL_ENV
            mocks['night_sample_collection_enabled'].return_value = False
            mocks['day_neither_sample_collection_enabled'].return_value = False
            mocks['create_aws_clients'].return_value = ("data", "urls", "s3")
            mocks['connect_gpio'].return_value = pi
            mocks['load_model'].return_value = ("imx", "intr", ["neither", "checo"])
            mocks['create_camera'].return_value = (picam2, "config")
            cat_finder.main()

        self.assertEqual(mocks['run_detection_cycle'].call_args_list, [
            call(picam2, "imx", "intr", "data", "urls", "s3", ["neither", "checo"], "bucket", duration_seconds=41),
            call(picam2, "imx", "intr", "data", "urls", "s3", ["neither", "checo"], "bucket", duration_seconds=82),
        ])
        self.assertEqual(wait_timeouts, [39.0])

    def test_collects_night_sample_on_dark_cycle_with_interval_throttle(self):
        import cat_finder

        picam2, pi = MagicMock(), MagicMock()
        # Cycle 1 at t=100 returns "none" -> triggers capture_night_sample (t=101, finishes t=120)
        # Cycle 2 at t=141 returns "none" -> only 21s since last sample (<300s), skips capture
        times = iter([100.0, 100.0, 101.0, 120.0, 121.0, 141.0, 142.0, 143.0])

        event = threading.Event()
        waits = []

        def fake_wait(timeout=None):
            waits.append(timeout)
            if len(waits) >= 2:
                raise KeyboardInterrupt()
            return False

        event.wait = fake_wait

        with patch.multiple(
            cat_finder,
            setup_output_streams=DEFAULT, install_signal_handlers=DEFAULT,
            load_settings=DEFAULT, create_aws_clients=DEFAULT,
            night_sample_collection_enabled=DEFAULT, capture_night_sample=DEFAULT,
            connect_gpio=DEFAULT, load_model=DEFAULT, create_camera=DEFAULT,
            register_button=DEFAULT, start_camera=DEFAULT,
            retry_pending_uploads=DEFAULT, run_detection_cycle=DEFAULT,
            run_button_capture=DEFAULT,
        ) as mocks, patch('cat_finder.threading.Event', return_value=event), \
                patch('cat_finder.time.monotonic', side_effect=lambda: next(times)):
            mocks['load_settings'].return_value = FULL_ENV
            mocks['night_sample_collection_enabled'].return_value = True
            mocks['create_aws_clients'].return_value = ("data", "urls", "s3")
            mocks['connect_gpio'].return_value = pi
            mocks['load_model'].return_value = ("imx", "intr", ["neither", "checo"])
            mocks['create_camera'].return_value = (picam2, "config")
            mocks['run_detection_cycle'].return_value = "none"
            cat_finder.main()

        mocks['capture_night_sample'].assert_called_once_with(picam2, "intr")

    def test_collects_day_neither_sample_with_interval_throttle(self):
        import cat_finder

        picam2, pi = MagicMock(), MagicMock()
        # Cycle 1 at t=100 returns "neither" -> captures sample (t=101, done t=102)
        # Cycle 2 at t=141 returns "neither" -> only 40s since last sample (<900s), skips
        times = iter([100.0, 100.0, 101.0, 102.0, 103.0, 141.0, 142.0, 143.0])

        event = threading.Event()
        waits = []

        def fake_wait(timeout=None):
            waits.append(timeout)
            if len(waits) >= 2:
                raise KeyboardInterrupt()
            return False

        event.wait = fake_wait

        with patch.multiple(
            cat_finder,
            setup_output_streams=DEFAULT, install_signal_handlers=DEFAULT,
            load_settings=DEFAULT, create_aws_clients=DEFAULT,
            night_sample_collection_enabled=DEFAULT,
            day_neither_sample_collection_enabled=DEFAULT,
            capture_day_neither_sample=DEFAULT,
            connect_gpio=DEFAULT, load_model=DEFAULT, create_camera=DEFAULT,
            register_button=DEFAULT, start_camera=DEFAULT,
            retry_pending_uploads=DEFAULT, run_detection_cycle=DEFAULT,
            run_button_capture=DEFAULT,
        ) as mocks, patch('cat_finder.threading.Event', return_value=event), \
                patch('cat_finder.time.monotonic', side_effect=lambda: next(times)):
            mocks['load_settings'].return_value = FULL_ENV
            mocks['night_sample_collection_enabled'].return_value = False
            mocks['day_neither_sample_collection_enabled'].return_value = True
            mocks['create_aws_clients'].return_value = ("data", "urls", "s3")
            mocks['connect_gpio'].return_value = pi
            mocks['load_model'].return_value = ("imx", "intr", ["neither", "checo"])
            mocks['create_camera'].return_value = (picam2, "config")
            mocks['run_detection_cycle'].return_value = "neither"
            cat_finder.main()

        mocks['capture_day_neither_sample'].assert_called_once_with(picam2)

    def test_sd_notify_noop_without_socket_env(self):
        import cat_finder

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NOTIFY_SOCKET", None)
            self.assertFalse(cat_finder.sd_notify("READY=1"))

    def test_sd_notify_sends_to_unix_datagram_socket(self):
        import socket
        import cat_finder

        with tempfile.TemporaryDirectory() as tmpdir:
            sock_path = os.path.join(tmpdir, "notify.sock")
            with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as server:
                server.bind(sock_path)
                server.settimeout(1.0)
                with patch.dict(os.environ, {"NOTIFY_SOCKET": sock_path}):
                    self.assertTrue(cat_finder.sd_notify("WATCHDOG=1"))
                self.assertEqual(server.recv(64), b"WATCHDOG=1")

    def test_sd_notify_handles_abstract_socket_and_oserror(self):
        import cat_finder

        mock_sock = MagicMock()
        mock_sock.__enter__.return_value = mock_sock
        with patch.dict(os.environ, {"NOTIFY_SOCKET": "@systemd-test"}), \
                patch("cat_finder.socket.socket", return_value=mock_sock):
            self.assertTrue(cat_finder.sd_notify("READY=1"))
            mock_sock.connect.assert_called_once_with("\0systemd-test")
            mock_sock.sendall.assert_called_once_with(b"READY=1")

        mock_sock.connect.side_effect = OSError("boom")
        with patch.dict(os.environ, {"NOTIFY_SOCKET": "/nonexistent/notify.sock"}), \
                patch("cat_finder.socket.socket", return_value=mock_sock):
            self.assertFalse(cat_finder.sd_notify("WATCHDOG=1"))

    def test_main_emits_systemd_ready_watchdog_and_stopping(self):
        import cat_finder

        picam2, pi = MagicMock(), MagicMock()
        times = iter([100.0, 100.0, 101.0])
        event = threading.Event()
        event.wait = MagicMock(side_effect=KeyboardInterrupt())

        with patch.multiple(
            cat_finder,
            setup_output_streams=DEFAULT, install_signal_handlers=DEFAULT,
            load_settings=DEFAULT, create_aws_clients=DEFAULT,
            night_sample_collection_enabled=DEFAULT,
            day_neither_sample_collection_enabled=DEFAULT,
            connect_gpio=DEFAULT, load_model=DEFAULT, create_camera=DEFAULT,
            register_button=DEFAULT, start_camera=DEFAULT,
            retry_pending_uploads=DEFAULT, run_detection_cycle=DEFAULT,
            run_button_capture=DEFAULT, sd_notify=DEFAULT,
        ) as mocks, patch('cat_finder.threading.Event', return_value=event), \
                patch('cat_finder.time.monotonic', side_effect=lambda: next(times)):
            mocks['load_settings'].return_value = FULL_ENV
            mocks['night_sample_collection_enabled'].return_value = False
            mocks['day_neither_sample_collection_enabled'].return_value = False
            mocks['create_aws_clients'].return_value = ("data", "urls", "s3")
            mocks['connect_gpio'].return_value = pi
            mocks['load_model'].return_value = ("imx", "intr", ["neither", "checo"])
            mocks['create_camera'].return_value = (picam2, "config")
            mocks['run_detection_cycle'].return_value = "neither"
            cat_finder.main()

        self.assertEqual(
            mocks['sd_notify'].call_args_list,
            [call("READY=1"), call("WATCHDOG=1"), call("STOPPING=1")],
        )


class TestFrameRgbStats(unittest.TestCase):
    def test_strips_xbgr_alpha_channel_and_computes_stats(self):
        request = MagicMock()
        # 4-channel XBGR8888: RGB=10, alpha=255 -> 4-ch mean would be 71.25, true RGB mean must be 10.0
        img = np.zeros((32, 32, 4), dtype=np.uint8)
        img[..., :3] = 10
        img[..., 3] = 255
        request.make_array.return_value = img
        rgb_mean, rgb_p95 = frame_rgb_stats(request)
        self.assertAlmostEqual(rgb_mean, 10.0, places=5)
        self.assertAlmostEqual(rgb_p95, 10.0, places=5)

    def test_handles_camera_error(self):
        request = MagicMock()
        request.make_array.side_effect = RuntimeError("camera failure")
        self.assertEqual(frame_rgb_stats(request), (None, None))


class TestExposureController(unittest.TestCase):
    def test_env_flag_parsing(self):
        for val, expected in [("1", True), ("true", True), ("YES", True), ("0", False), ("", False)]:
            with self.subTest(val=val):
                with patch.dict("os.environ", {"ADAPTIVE_NIGHT_MODE": val}, clear=True):
                    self.assertIs(adaptive_night_mode_enabled(), expected)

    def test_day_to_night_hysteresis_and_ladder_stepping(self):
        ctrl = ExposureController()
        self.assertEqual((ctrl.mode, ctrl.exp_step), ("day", 0))
        self.assertIsNone(ctrl.current_exposure())

        # Single dark frame does NOT enter night mode yet (hysteresis = 2)
        self.assertEqual(ctrl.update(5.0, 12.0), "stay")
        self.assertEqual((ctrl.mode, ctrl.exp_step, ctrl.dark_streak), ("day", 0, 1))

        # Second consecutive dark frame enters night mode at enter_step (rung 2 = 500ms @ 12x)
        self.assertEqual(ctrl.update(5.0, 12.0), "enter_night")
        self.assertEqual((ctrl.mode, ctrl.exp_step, ctrl.cooldown), ("night", NIGHT_ENTER_STEP, NIGHT_MODE_COOLDOWN))
        self.assertEqual(ctrl.current_exposure(), NIGHT_EXPOSURE_LADDER[NIGHT_ENTER_STEP - 1])

        # Dim night frame steps up rung by rung until max rung
        self.assertEqual(ctrl.update(10.0, 25.0), "step_up")
        self.assertEqual(ctrl.exp_step, NIGHT_ENTER_STEP + 1)
        while not ctrl.is_at_max_step:
            self.assertEqual(ctrl.update(10.0, 25.0), "step_up")
        self.assertEqual(ctrl.exp_step, len(NIGHT_EXPOSURE_LADDER))
        # At max rung, dim frame stays put
        self.assertEqual(ctrl.update(2.0, 5.0), "stay")

        # Bright dawn steps down to rung 1, then exits to day auto when still bright after cooldown
        for _ in range(len(NIGHT_EXPOSURE_LADDER) - 1):
            self.assertEqual(ctrl.update(90.0, 180.0), "step_down")
        self.assertEqual(ctrl.exp_step, 1)
        self.assertEqual(ctrl.update(90.0, 180.0), "exit_day_bright")
        self.assertEqual((ctrl.mode, ctrl.exp_step), ("day", 0))

    def test_blowout_exits_night_immediately_ignoring_cooldown(self):
        ctrl = ExposureController()
        ctrl.update(5.0, 10.0)
        self.assertEqual(ctrl.update(5.0, 10.0), "enter_night")
        self.assertEqual(ctrl.cooldown, NIGHT_MODE_COOLDOWN)
        # Lights switched on right after entering night mode -> instant exit!
        self.assertEqual(ctrl.update(180.0, 255.0), "exit_day_blowout")
        self.assertEqual((ctrl.mode, ctrl.exp_step, ctrl.cooldown), ("day", 0, NIGHT_MODE_COOLDOWN))

    def test_bright_day_resets_dark_streak(self):
        ctrl = ExposureController()
        self.assertEqual(ctrl.update(4.0, 10.0), "stay")
        self.assertEqual(ctrl.dark_streak, 1)
        self.assertEqual(ctrl.update(50.0, 120.0), "stay")
        self.assertEqual(ctrl.dark_streak, 0)

    def test_apply_controls_day_and_night_with_watchdog(self):
        ctrl = ExposureController()
        picam2 = MagicMock()
        intrinsics = MagicMock(inference_rate=30.0)

        # Enter night mode and verify set_controls + settle + watchdog pings
        ctrl.update(3.0, 8.0)
        ctrl.update(3.0, 8.0)
        exp_us, gain = ctrl.current_exposure()
        unsettled = MagicMock()
        unsettled.get_metadata.return_value = {"ExposureTime": 33_000, "AnalogueGain": 6.0}
        settled = MagicMock()
        settled.get_metadata.return_value = {"ExposureTime": exp_us, "AnalogueGain": gain}
        picam2.capture_request.side_effect = [unsettled, settled]

        with patch("cat_finder.sd_notify") as mock_notify:
            self.assertTrue(ctrl.apply_controls(picam2, intrinsics, max_settle=5))
        picam2.set_controls.assert_called_once_with({
            "AeEnable": False,
            "FrameDurationLimits": (exp_us + 20_000, exp_us + 20_000),
            "ExposureTime": exp_us,
            "AnalogueGain": gain,
        })
        self.assertEqual(mock_notify.call_count, 2)
        unsettled.release.assert_called_once()
        settled.release.assert_called_once()

        # Switch back to day mode and verify drain
        ctrl.update(200.0, 255.0)
        picam2.reset_mock()
        drain = [MagicMock() for _ in range(CAMERA_BUFFER_COUNT)]
        picam2.capture_request.side_effect = drain
        with patch("cat_finder.sd_notify") as mock_notify:
            self.assertTrue(ctrl.apply_controls(picam2, intrinsics))
        picam2.set_controls.assert_called_once_with({
            "AeEnable": True,
            "FrameDurationLimits": (500_000, 500_000),
        })
        for req in drain:
            req.release.assert_called_once()
        mock_notify.assert_called_once_with("WATCHDOG=1")

        # Verify DAY_FRAME_RATE env var overrides the day FrameDurationLimits
        picam2.reset_mock()
        picam2.capture_request.side_effect = [MagicMock() for _ in range(CAMERA_BUFFER_COUNT)]
        with patch.dict("os.environ", {"DAY_FRAME_RATE": "5"}, clear=True), patch("cat_finder.sd_notify"):
            self.assertTrue(ctrl.apply_controls(picam2, intrinsics))
        picam2.set_controls.assert_called_once_with({
            "AeEnable": True,
            "FrameDurationLimits": (200_000, 200_000),
        })

    @settings(max_examples=80, deadline=None)
    @given(
        ambient=st.floats(min_value=0.0, max_value=200.0, allow_nan=False, allow_infinity=False),
        steps=st.integers(min_value=1, max_value=25),
    )
    def test_no_oscillation_under_constant_ambient_light(self, ambient, steps):
        """Property mirror of specs/DayNightExposure.tla NoOscillation invariant."""
        ctrl = ExposureController()
        # Exposure gain factor per rung: 1.0 in day, monotonically increasing with rung
        gains = (1.0, 4.0, 8.0, 14.0, 24.0, 42.0, 64.0, 90.0)
        flips = 0
        for _ in range(steps):
            prev_mode = ctrl.mode
            rgb = min(255.0, ambient * gains[ctrl.exp_step])
            p95 = min(255.0, rgb * 1.4)
            ctrl.update(rgb, p95)
            # TypeOK invariants
            self.assertIn(ctrl.mode, ("day", "night"))
            if ctrl.mode == "day":
                self.assertEqual(ctrl.exp_step, 0)
            else:
                self.assertGreaterEqual(ctrl.exp_step, 1)
                self.assertLessEqual(ctrl.exp_step, len(ctrl.ladder))
            if ctrl.mode != prev_mode:
                flips += 1
        self.assertLessEqual(flips, 1)


class TestAdaptiveDetectionCycle(unittest.TestCase):
    @patch("cat_finder.time.sleep")
    @patch("cat_finder.process_detection", return_value="tuni")
    @patch("cat_finder.classify_request", return_value=("tuni", 0.94))
    def test_night_mode_skips_confirm_sleep_when_exposure_exceeds_delay(self, mock_classify, mock_detect, mock_sleep):
        ctrl = ExposureController()
        ctrl.mode = "night"
        ctrl.exp_step = 5  # 4s @ 16x (> 1.5s confirm_delay)

        req1, req2 = MagicMock(), MagicMock()
        req1.make_array.return_value = np.full((16, 16, 4), 40, dtype=np.uint8)
        picam2 = MagicMock()
        picam2.capture_request.side_effect = [req1, req2]

        result = run_detection_cycle(
            picam2, "imx", MagicMock(inference_rate=30.0), "data", "urls", "s3",
            ["neither", "checo", "tuni"], "bucket",
            duration_seconds=41, exposure_controller=ctrl,
        )
        self.assertEqual(result, "tuni")
        mock_sleep.assert_not_called()
        mock_classify.assert_called_once_with(req1, "imx", unittest.mock.ANY, ["neither", "checo", "tuni"], darkness_threshold=0)
        mock_detect.assert_called_once_with(
            req2, "imx", unittest.mock.ANY, "data", "urls", "s3", ["neither", "checo", "tuni"],
            s3_bucket="bucket", is_button_triggered=False,
            previous_label="tuni", darkness_threshold=0,
            duration_seconds=41, imgs_dir=IMGS_DIR,
        )
        req1.release.assert_called_once()
        req2.release.assert_called_once()

    def test_capture_day_neither_sample_skips_dark_frame(self):
        picam2 = MagicMock()
        req = picam2.capture_request.return_value
        img = np.zeros((16, 16, 4), dtype=np.uint8)
        img[..., :3] = 2  # pitch black RGB
        img[..., 3] = 255
        req.make_array.return_value = img
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(capture_day_neither_sample(picam2, samples_dir=tmp))
            self.assertEqual(os.listdir(tmp), [])
        req.release.assert_called_once()

    @patch("cat_finder.datetime")
    def test_capture_adaptive_night_sample_saves_current_rung(self, mock_dt):
        mock_dt.now.return_value = datetime(2026, 12, 26, 22, 15, 0)
        ctrl = ExposureController()
        ctrl.mode = "night"
        ctrl.exp_step = 5  # 4s @ 16x
        picam2 = MagicMock()
        req = picam2.capture_request.return_value
        img = np.full((16, 16, 3), 35, dtype=np.uint8)
        req.make_array.return_value = img
        with tempfile.TemporaryDirectory() as tmp:
            path = capture_adaptive_night_sample(picam2, ctrl, samples_dir=tmp)
            expected = os.path.join(tmp, "2026-12-26_22-15-00_exp4s_g16.jpg")
            self.assertEqual(path, expected)
            req.save.assert_called_once_with("main", expected)
        req.release.assert_called_once()

    def test_capture_adaptive_night_sample_skips_in_day_mode_or_blowout(self):
        ctrl = ExposureController()
        picam2 = MagicMock()
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(capture_adaptive_night_sample(picam2, ctrl, samples_dir=tmp))
        picam2.capture_request.assert_not_called()

        ctrl.mode = "night"
        ctrl.exp_step = 2  # 500ms
        req = picam2.capture_request.return_value
        req.make_array.return_value = np.full((16, 16, 3), 250, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(capture_adaptive_night_sample(picam2, ctrl, samples_dir=tmp))
            self.assertEqual(os.listdir(tmp), [])
        req.release.assert_called_once()

    @patch("cat_finder.classify_request")
    def test_day_mode_dark_streak_returns_none_then_enters_night(self, mock_classify):
        ctrl = ExposureController()
        picam2 = MagicMock()
        intrinsics = MagicMock(inference_rate=30.0)

        # Cycle 1: dark day frame (streak 1 -> stay in day, return 'none')
        req1 = MagicMock()
        req1.make_array.return_value = np.full((16, 16, 3), 3, dtype=np.uint8)
        picam2.capture_request.side_effect = [req1]
        res1 = run_detection_cycle(
            picam2, "imx", intrinsics, "data", "urls", "s3",
            ["neither", "checo", "tuni"], "bucket", exposure_controller=ctrl,
        )
        self.assertEqual(res1, "none")
        self.assertEqual(ctrl.mode, "day")
        mock_classify.assert_not_called()
        req1.release.assert_called_once()

        # Cycle 2: second dark frame -> enters night, applies controls, recaptures settled frame
        req2_dark = MagicMock()
        req2_dark.make_array.return_value = np.full((16, 16, 3), 3, dtype=np.uint8)
        req2_night = MagicMock()
        req2_night.make_array.return_value = np.full((16, 16, 3), 40, dtype=np.uint8)
        picam2.capture_request.side_effect = [req2_dark, req2_night]
        mock_classify.return_value = ("neither", 0.99)
        with patch.object(ctrl, "apply_controls", return_value=True) as mock_apply:
            res2 = run_detection_cycle(
                picam2, "imx", intrinsics, "data", "urls", "s3",
                ["neither", "checo", "tuni"], "bucket", exposure_controller=ctrl,
            )
        self.assertEqual(res2, "neither")
        self.assertEqual(ctrl.mode, "night")
        mock_apply.assert_called_once_with(picam2, intrinsics)
        req2_dark.release.assert_called_once()
        req2_night.release.assert_called_once()

    @patch("cat_finder.classify_request")
    def test_night_mode_pitch_black_at_max_rung_returns_none(self, mock_classify):
        ctrl = ExposureController()
        ctrl.mode = "night"
        ctrl.exp_step = len(NIGHT_EXPOSURE_LADDER)
        req = MagicMock()
        req.make_array.return_value = np.full((16, 16, 3), 2, dtype=np.uint8)
        picam2 = MagicMock()
        picam2.capture_request.side_effect = [req]
        res = run_detection_cycle(
            picam2, "imx", MagicMock(inference_rate=30.0), "data", "urls", "s3",
            ["neither", "checo", "tuni"], "bucket", exposure_controller=ctrl,
        )
        self.assertEqual(res, "none")
        mock_classify.assert_not_called()
        req.release.assert_called_once()

    @patch("cat_finder.time.sleep")
    @patch("cat_finder.process_detection", return_value="checo")
    @patch("cat_finder.classify_request", return_value=("checo", 0.95))
    def test_night_mode_short_rung_sleeps_remaining_confirm_delay(self, mock_classify, mock_detect, mock_sleep):
        ctrl = ExposureController()
        ctrl.mode = "night"
        ctrl.exp_step = 2  # 500ms -> sleep 1.5 - 0.5 = 1.0s
        req1, req2 = MagicMock(), MagicMock()
        req1.make_array.return_value = np.full((16, 16, 3), 40, dtype=np.uint8)
        picam2 = MagicMock()
        picam2.capture_request.side_effect = [req1, req2]
        res = run_detection_cycle(
            picam2, "imx", MagicMock(inference_rate=30.0), "data", "urls", "s3",
            ["neither", "checo", "tuni"], "bucket", confirm_delay=1.5, exposure_controller=ctrl,
        )
        self.assertEqual(res, "checo")
        mock_sleep.assert_called_once_with(1.0)


if __name__ == "__main__":
    unittest.main()
