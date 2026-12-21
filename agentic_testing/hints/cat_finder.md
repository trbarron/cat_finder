- The Pi hardware libraries (picamera2, pigpio) do not exist off the Pi. The top of
  test_cat_finder.py replaces them with MagicMock in sys.modules before importing
  cat_finder. Never import them for real; use the names cat_finder already imported.
- Never touch AWS. Pass MagicMock objects as DynamoDB tables and the S3 client. For
  failures, use the real botocore classes, for example
  `ClientError({"Error": {"Code": "500", "Message": "x"}}, "PutItem")` or
  `EndpointConnectionError(endpoint_url="https://x")`.
- save_and_upload_image / process_detection save images under IMGS_DIR (or imgs_dir).
  Patch `cat_finder.os.makedirs`, `cat_finder.os.remove` and `cat_finder.os.path.exists`
  as TestProcessDetection does. Its setUp provides request, imx500, intrinsics, the
  tables, the S3 client and labels.
- To control timestamps or file names, patch `cat_finder.datetime` and `cat_finder.uuid`.
- main() loops forever and talks to hardware. Prefer testing the helpers it calls
  (run_detection_cycle, run_button_capture, compute_duration_seconds, retry_pending_uploads).
  If main() itself must run, mock threading.Event.wait to raise KeyboardInterrupt and patch
  cat_finder.time.monotonic along with the camera, model, GPIO, AWS, settings and streams.
