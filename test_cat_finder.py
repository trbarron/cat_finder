import io
import os
import sys
import threading
import unittest
from datetime import datetime
from unittest.mock import DEFAULT, MagicMock, PropertyMock, call, patch

import numpy as np
from botocore.exceptions import ClientError, EndpointConnectionError

# Mock hardware modules before importing cat_finder
sys.modules['pigpio'] = MagicMock()
sys.modules['picamera2'] = MagicMock()
sys.modules['picamera2.devices'] = MagicMock()
sys.modules['picamera2.devices.imx500'] = MagicMock()
sys.modules['picamera2.devices.imx500.postprocess'] = MagicMock()

# Mock softmax to just return its input
sys.modules['picamera2.devices.imx500.postprocess'].softmax = lambda x: x

from cat_finder import (
    Classification,
    get_label,
    is_image_too_dark,
    parse_classification_results,
    add_to_data_dynamodb,
    add_to_url_dynamodb,
    upload_to_s3,
    process_detection,
    button_pressed,
    REQUIRED_ENV_VARS,
    TimestampedStream,
    setup_output_streams,
    load_settings,
    create_aws_clients,
    connect_gpio,
    load_model,
    create_camera,
    register_button,
    start_camera,
    run_cycle,
    AWS_CONFIG,
    DARKNESS_THRESHOLD,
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
        """Test that get_label returns 'unknown' when index is equal to the length of labels."""
        self.assertEqual(get_label(self.labels, len(self.labels)), 'unknown')


class TestIsImageTooDark(unittest.TestCase):
    def test_dark_image(self):
        request = MagicMock()
        # Create a dark image (mean brightness = 10)
        request.make_array.return_value = np.full((100, 100, 3), 10, dtype=np.uint8)
        self.assertTrue(is_image_too_dark(request, darkness_threshold=30))
        request.make_array.assert_called_once_with("main")

    def test_bright_image(self):
        request = MagicMock()
        # Create a bright image (mean brightness = 150)
        request.make_array.return_value = np.full((100, 100, 3), 150, dtype=np.uint8)
        self.assertFalse(is_image_too_dark(request, darkness_threshold=30))

    def test_error_handling(self):
        request = MagicMock()
        request.make_array.side_effect = RuntimeError("camera error")
        # Should return False (not dark) on error
        self.assertIs(is_image_too_dark(request), False)

    def test_image_at_darkness_threshold(self):
        """Test that an image with average brightness equal to the darkness threshold is not considered too dark."""
        request = MagicMock()
        # Create an image with mean brightness equal to the threshold (30)
        request.make_array.return_value = np.full((100, 100, 3), 30, dtype=np.uint8)
        self.assertFalse(is_image_too_dark(request))

    def test_image_just_below_threshold(self):
        """Test that an image with average brightness just below the threshold is considered too dark.

        This uses a constant image with mean brightness 25 and darkness_threshold=30.
        The original implementation returns True for mean < threshold. A mutant that adds +10
        to the mean would compute 35 and therefore return False, so this test will kill that mutant.
        """
        request = MagicMock()
        # Create an image with mean brightness = 25 (just below threshold 30)
        request.make_array.return_value = np.full((100, 100, 3), 25, dtype=np.uint8)
        self.assertTrue(is_image_too_dark(request, darkness_threshold=30))



class TestParseClassificationResults(unittest.TestCase):
    def test_valid_output(self):
        imx500 = MagicMock()
        request = MagicMock()
        intrinsics = MagicMock()
        intrinsics.softmax = False

        # Simulate model output: 3 classes, class 1 has highest score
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

    def test_with_softmax_enabled(self):
        imx500 = MagicMock()
        request = MagicMock()
        intrinsics = MagicMock()
        intrinsics.softmax = True

        output = np.array([[0.1, 0.8, 0.1]])
        imx500.get_outputs.return_value = [output]

        results = parse_classification_results(imx500, request, intrinsics, [])
        self.assertEqual(len(results), 3)
        # softmax mock is identity, so results should be the same
        self.assertEqual(results[0].idx, 1)
        self.assertAlmostEqual(results[0].score, 0.8)

    def test_parse_classification_results_returns_last_detections_when_np_outputs_is_none(self):
        """Test that parse_classification_results returns last_detections when imx500.get_outputs returns None."""
        imx500 = MagicMock()
        request = MagicMock()
        intrinsics = MagicMock()
        last_detections = [Classification(1, 0.9), Classification(2, 0.8)]
        imx500.get_outputs.return_value = None

        results = parse_classification_results(imx500, request, intrinsics, last_detections)
        self.assertEqual(results, last_detections)

    def test_softmax_applied_scores_sum_to_one(self):
        """Ensure that when intrinsics.softmax is True the softmax function is applied
        and the returned classification scores sum to 1 (probabilities).
        This should pass for the original code (which applies softmax) and fail for
        the mutant that inverts the condition and skips softmax when intrinsics.softmax is True.
        """
        imx500 = MagicMock()
        request = MagicMock()
        intrinsics = MagicMock()
        intrinsics.softmax = True

        # Use 3-class logits where softmax will produce probabilities summing to 1
        output = np.array([[2.0, 1.0, 0.1]])
        imx500.get_outputs.return_value = [output]

        # Patch cat_finder.softmax to a real softmax implementation for this test
        with patch('cat_finder.softmax', new=lambda x: np.exp(x) / np.sum(np.exp(x))):
            results = parse_classification_results(imx500, request, intrinsics, [])

        self.assertEqual(len(results), 3)
        total_score = sum(r.score for r in results)
        # With softmax applied, the scores for all 3 classes should sum to 1.0
        self.assertAlmostEqual(total_score, 1.0, places=6)

class TestAddToDataDynamodb(unittest.TestCase):
    def test_correct_item_structure(self):
        table = MagicMock()
        self.assertIs(add_to_data_dynamodb(table, "2025-01-15_12-30-00", "img.jpg", "checo", 95), True)

        table.put_item.assert_called_once_with(
            Item={
                'Date': '2025-01-15',
                'Timestamp': '2025-01-15_12-30-00',
                'image_name': 'img.jpg',
                'label': 'checo',
                'confidence': 95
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
        # The URL table holds a single "latest image" row, overwritten
        # on each upload under the fixed key 'url'.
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

        keys = [call[1]['Item']['URL'] for call in table.put_item.call_args_list]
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
        # Make image dark
        self.request.make_array.return_value = np.full((100, 100, 3), 5, dtype=np.uint8)

        result = process_detection(
            self.request, self.imx500, self.intrinsics,
            self.data_table, self.url_table, self.s3_client,
            self.labels, s3_bucket="bucket", darkness_threshold=30
        )
        self.assertEqual(result, "none")
        # Not button triggered, so no DynamoDB write
        self.data_table.put_item.assert_not_called()

    @patch('cat_finder.os.path.exists', return_value=True)
    @patch('cat_finder.os.remove')
    @patch('cat_finder.os.makedirs')
    def test_dark_image_button_triggered(self, mock_makedirs, mock_remove, mock_exists):
        self.request.make_array.return_value = np.full((100, 100, 3), 5, dtype=np.uint8)
        self.s3_client.upload_file.return_value = None  # success (no exception)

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

    def test_consecutive_match(self):
        # Bright image
        self.request.make_array.return_value = np.full((100, 100, 3), 150, dtype=np.uint8)
        # A perfect classification is recorded as 100 percent.
        output = np.array([[0., 1., 0.]])
        self.imx500.get_outputs.return_value = [output]

        result = process_detection(
            self.request, self.imx500, self.intrinsics,
            self.data_table, self.url_table, self.s3_client,
            self.labels, s3_bucket="bucket",
            previous_label="checo", darkness_threshold=30
        )
        self.assertEqual(result, "checo")
        # Consecutive match with >75% confidence should log to DynamoDB
        self.data_table.put_item.assert_called_once()
        self.assertEqual(self.data_table.put_item.call_args.kwargs["Item"]["confidence"], 100)

    def test_no_match_below_confidence(self):
        self.request.make_array.return_value = np.full((100, 100, 3), 150, dtype=np.uint8)
        # Low confidence
        output = np.array([[0.4, 0.5, 0.1]])
        self.imx500.get_outputs.return_value = [output]

        result = process_detection(
            self.request, self.imx500, self.intrinsics,
            self.data_table, self.url_table, self.s3_client,
            self.labels, s3_bucket="bucket",
            previous_label="checo", darkness_threshold=30
        )
        self.assertEqual(result, "checo")
        # Below 75% threshold, no DynamoDB write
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
        # Different from previous_label, no DynamoDB write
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
        # Image should NOT be deleted when upload fails
        mock_remove.assert_not_called()
        self.s3_client.upload_file.assert_called_once()
        self.url_table.put_item.assert_not_called()

    def test_exactly_75_percent_does_not_confirm_a_detection(self):
        self.request.make_array.return_value = np.array([30])  # default darkness boundary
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
        # The same frame is dark at the device threshold, bright at the default.
        self.request.make_array.return_value = np.array([50])
        self.imx500.get_outputs.return_value = [np.array([[0.03, 0.91, 0.06]])]
        for threshold, label, confidence in [(69, "none", 100), (30, "checo", 91)]:
            with self.subTest(threshold=threshold):
                for mock in (self.request, self.data_table, self.url_table, self.s3_client, makedirs, remove, exists):
                    mock.reset_mock()
                result = process_detection(
                    self.request, self.imx500, self.intrinsics, self.data_table, self.url_table,
                    self.s3_client, self.labels, s3_bucket="bucket", previous_label="checo",
                    is_button_triggered=True, darkness_threshold=threshold,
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
    def test_sets_flag_on_falling_edge(self):
        flag = [False]
        lock = threading.Lock()
        button_pressed(flag, lock, gpio=17, level=0, tick=0)
        self.assertTrue(flag[0])

    def test_ignores_non_zero_level(self):
        flag = [False]
        lock = threading.Lock()
        button_pressed(flag, lock, gpio=17, level=1, tick=0)
        self.assertFalse(flag[0])

    def test_thread_safety(self):
        flag = [False]
        lock = MagicMock()
        button_pressed(flag, lock, gpio=17, level=0, tick=0)
        lock.__enter__.assert_called()

    def test_press_triggers_just_one_capture(self):
        import cat_finder

        pi, camera = MagicMock(), MagicMock()
        pi.callback.side_effect = lambda pin, edge, callback: callback(pin, 0, 0)
        with patch('cat_finder.setup_output_streams'), patch('cat_finder.load_settings', return_value=FULL_ENV), \
             patch('cat_finder.boto3'), patch('cat_finder.pigpio.pi', return_value=pi), \
             patch('cat_finder.load_model', return_value=(MagicMock(), MagicMock(), ["neither"])), \
             patch('cat_finder.Picamera2', return_value=camera), \
             patch('cat_finder.process_detection', return_value="neither") as detect, \
             patch('cat_finder.time.sleep', side_effect=[None, KeyboardInterrupt]):
            cat_finder.main()
        self.assertEqual([c.kwargs['is_button_triggered'] for c in detect.call_args_list], [True, False])
        self.assertEqual(camera.capture_request.return_value.release.call_count, 2)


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
        """Even with consecutive match and high confidence, 'neither' should not be logged."""
        self.request.make_array.return_value = np.full((100, 100, 3), 150, dtype=np.uint8)
        # Model returns high confidence for "neither" (index 0)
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
        """When classification returns no results, previous_label is preserved."""
        self.request.make_array.return_value = np.full((100, 100, 3), 150, dtype=np.uint8)
        # get_outputs returns None -> parse returns empty last_detections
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
        """Consecutive match without button press should log to DynamoDB but not upload to S3."""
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
        # Should log to data table
        self.data_table.put_item.assert_called_once()
        # Should NOT upload or log URL
        self.s3_client.upload_file.assert_not_called()
        self.url_table.put_item.assert_not_called()


class TestMainEnvValidation(unittest.TestCase):
    def _env_with_mutmut(self, env_dict):
        """Preserve MUTANT_UNDER_TEST if set (needed for mutation testing)."""
        mutant = os.environ.get('MUTANT_UNDER_TEST')
        if mutant is not None:
            env_dict['MUTANT_UNDER_TEST'] = mutant
        return env_dict

    @patch('cat_finder.load_dotenv')
    @patch('cat_finder.boto3')
    def test_missing_env_vars_exits(self, mock_boto3, mock_dotenv):
        """main() should sys.exit when required env vars are missing."""
        from cat_finder import main
        with patch.dict('os.environ', self._env_with_mutmut({}), clear=True):
            with self.assertRaises(SystemExit) as ctx:
                main()
            error_msg = str(ctx.exception)
            for var in REQUIRED_ENV_VARS:
                self.assertIn(var, error_msg)

    @patch('cat_finder.load_dotenv')
    @patch('cat_finder.boto3')
    def test_partial_env_vars_exits(self, mock_boto3, mock_dotenv):
        """main() should exit listing only the missing vars."""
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


FULL_ENV = {
    'AWS_ACCESS_KEY_ID': 'key',
    'AWS_SECRET_ACCESS_KEY': 'secret',
    'AWS_REGION': 'us-east-1',
    'DYNAMODB_DATA_TABLE_NAME': 'data',
    'DYNAMODB_URL_TABLE_NAME': 'urls',
    'S3_BUCKET_NAME': 'bucket',
}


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
        # A line written in pieces gets one prefix, like print() writing "text" then "\n".
        self.assertRegex(self.write("ab", "cd", "\n"), rf"^{self.TIME}abcd\n$")

    def test_empty_lines_get_no_prefix(self):
        self.assertEqual(self.write("\n\n"), "\n\n")

    def test_progress_bar_redraw_stays_on_one_line(self):
        out = self.write("10%\r", "20%\r")
        self.assertEqual(out.count(":"), 2)  # one timestamp (HH:MM:SS) only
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
    def test_sets_up_button_pin_with_pull_up(self, mock_pigpio):
        pi = mock_pigpio.pi.return_value
        pi.connected = True
        self.assertIs(connect_gpio(17), pi)
        pi.set_mode.assert_called_once_with(17, mock_pigpio.INPUT)
        pi.set_pull_up_down.assert_called_once_with(17, mock_pigpio.PUD_UP)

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
        import tempfile
        mock_imx.return_value.network_intrinsics = MagicMock(task="classification", labels=None)
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write("neither\ncheco\ntuni\n")
        try:
            _, _, labels = load_model(labels_path=f.name)
        finally:
            os.remove(f.name)
        self.assertEqual(labels, ["neither", "checo", "tuni"])


class TestCamera(unittest.TestCase):
    @patch('cat_finder.Picamera2')
    def test_create_camera_uses_network_frame_rate(self, mock_picam):
        imx500 = MagicMock(camera_num=1)
        intrinsics = MagicMock(inference_rate=30)
        picam2, config = create_camera(imx500, intrinsics)
        mock_picam.assert_called_once_with(1)
        picam2.create_preview_configuration.assert_called_once_with(controls={"FrameRate": 30}, buffer_count=12)
        self.assertIs(config, picam2.create_preview_configuration.return_value)

    def test_start_camera_sets_aspect_ratio_only_when_asked(self):
        for preserve in (True, False):
            picam2, imx500 = MagicMock(), MagicMock()
            start_camera(picam2, "config", imx500, MagicMock(preserve_aspect_ratio=preserve))
            picam2.start.assert_called_once_with("config")
            imx500.show_network_fw_progress_bar.assert_called_once()
            self.assertEqual(imx500.set_auto_aspect_ratio.called, preserve)


class TestRegisterButton(unittest.TestCase):
    @patch('cat_finder.pigpio')
    def test_falling_edge_sets_the_flag(self, mock_pigpio):
        pi, flag = MagicMock(), [False]
        register_button(pi, flag, threading.Lock(), button_pin=17)
        pin, edge, callback = pi.callback.call_args[0]
        self.assertEqual((pin, edge), (17, mock_pigpio.FALLING_EDGE))
        callback(17, 1, 0)
        self.assertFalse(flag[0])
        callback(17, 0, 0)
        self.assertTrue(flag[0])


class TestRunCycle(unittest.TestCase):
    def setUp(self):
        self.picam2 = MagicMock()
        self.request = self.picam2.capture_request.return_value
        self.lock = threading.Lock()
        self.args = dict(imx500="imx", intrinsics="intr", data_table="data", url_table="urls",
                         s3_client="s3", labels=["neither", "checo"], s3_bucket="bucket")

    def call(self, flag, previous="tuni"):
        a = self.args
        return run_cycle(self.picam2, a["imx500"], a["intrinsics"], a["data_table"], a["url_table"], a["s3_client"],
                         a["labels"], a["s3_bucket"], flag, self.lock, previous)

    @patch('cat_finder.process_detection', return_value="checo")
    def test_regular_cycle(self, mock_detect):
        flag = [False]
        self.assertEqual(self.call(flag), "checo")
        mock_detect.assert_called_once_with(
            self.request, "imx", "intr", "data", "urls", "s3", ["neither", "checo"],
            s3_bucket="bucket", is_button_triggered=False, previous_label="tuni", darkness_threshold=DARKNESS_THRESHOLD)
        self.request.release.assert_called_once()
        self.assertFalse(flag[0])

    @patch('cat_finder.process_detection', return_value="checo")
    def test_button_press_triggers_upload_and_clears_flag(self, mock_detect):
        flag = [True]
        self.assertEqual(self.call(flag), "checo")
        mock_detect.assert_called_once_with(
            self.request, "imx", "intr", "data", "urls", "s3", ["neither", "checo"],
            s3_bucket="bucket", is_button_triggered=True, previous_label="tuni", darkness_threshold=69)
        self.assertIs(flag[0], False)

    @patch('cat_finder.process_detection', side_effect=RuntimeError("boom"))
    def test_request_is_released_even_on_error(self, mock_detect):
        flag = [True]
        with self.assertRaises(RuntimeError):
            self.call(flag)
        self.assertTrue(flag[0])
        self.assertFalse(self.lock.locked())
        self.request.release.assert_called_once()

    @patch('cat_finder.process_detection', return_value="checo")
    def test_holds_the_lock_while_processing(self, mock_detect):
        held = []
        mock_detect.side_effect = lambda *a, **k: held.append(self.lock.locked()) or "checo"
        self.call([False])
        self.assertEqual(held, [True])
        self.assertFalse(self.lock.locked())


class TestMainWiring(unittest.TestCase):
    def test_wires_setup_into_the_loop(self):
        import cat_finder

        picam2, pi = MagicMock(), MagicMock()
        with patch.multiple(
            cat_finder,
            setup_output_streams=DEFAULT, load_settings=DEFAULT, create_aws_clients=DEFAULT,
            connect_gpio=DEFAULT, load_model=DEFAULT, create_camera=DEFAULT,
            register_button=DEFAULT, start_camera=DEFAULT, run_cycle=DEFAULT,
        ) as mocks, patch('cat_finder.time.sleep', side_effect=[None, KeyboardInterrupt]) as sleep:
            mocks['load_settings'].return_value = FULL_ENV
            mocks['create_aws_clients'].return_value = ("data", "urls", "s3")
            mocks['connect_gpio'].return_value = pi
            mocks['load_model'].return_value = ("imx", "intr", ["neither"])
            mocks['create_camera'].return_value = (picam2, "config")
            mocks['run_cycle'].side_effect = ["checo", "tuni"]
            cat_finder.main()

        mocks['setup_output_streams'].assert_called_once_with()
        mocks['create_aws_clients'].assert_called_once_with(FULL_ENV)
        mocks['create_camera'].assert_called_once_with("imx", "intr")
        mocks['start_camera'].assert_called_once_with(picam2, "config", "imx", "intr")
        pi_arg, flag, lock = mocks['register_button'].call_args.args
        self.assertIs(pi_arg, pi)
        self.assertEqual(flag, [False])
        args = (picam2, "imx", "intr", "data", "urls", "s3", ["neither"], "bucket", flag, lock)
        self.assertEqual(mocks['run_cycle'].call_args_list, [call(*args, None), call(*args, "checo")])
        self.assertEqual(sleep.call_args_list, [call(41), call(41)])
        picam2.stop.assert_called_once()
        pi.stop.assert_called_once()


if __name__ == "__main__":
    unittest.main()
