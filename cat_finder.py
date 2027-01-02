import numpy as np
import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
import math
import os
from datetime import datetime
import signal
import socket
import sys
import time
import uuid
import threading
from dotenv import load_dotenv
import pigpio
from picamera2 import Picamera2
from picamera2.devices import IMX500
from picamera2.devices.imx500 import NetworkIntrinsics
from picamera2.devices.imx500.postprocess import softmax

# Transient DNS failures used to propagate out of the main loop and kill the script.
AWS_CONFIG = Config(
    connect_timeout=10,
    read_timeout=10,
    retries={"max_attempts": 3, "mode": "standard"},
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

REQUIRED_ENV_VARS = [
    'AWS_ACCESS_KEY_ID',
    'AWS_SECRET_ACCESS_KEY',
    'AWS_REGION',
    'DYNAMODB_DATA_TABLE_NAME',
    'DYNAMODB_URL_TABLE_NAME',
    'S3_BUCKET_NAME',
]

DARKNESS_THRESHOLD = 69  # midpoint between lights on and off in the room
BUTTON_PIN = 17
BUTTON_GLITCH_FILTER_US = 50000  # 50 ms debounce in pigpiod
MODEL_PATH = os.path.join(BASE_DIR, "network.rpk")
LABELS_PATH = os.path.join(BASE_DIR, "labels.txt")
IMGS_DIR = os.path.join(BASE_DIR, "imgs")
NIGHT_SAMPLES_DIR = os.path.join(BASE_DIR, "night_samples")
DAY_NEITHER_SAMPLES_DIR = os.path.join(BASE_DIR, "day_neither_samples")
CYCLE_SECONDS = 41
MAX_ENTRY_SECONDS = 120
CONFIRM_DELAY_SECONDS = 1.5
CONFIDENCE_THRESHOLD = 0.75
CAMERA_BUFFER_COUNT = 4
DEFAULT_DAY_FRAME_RATE = 2.0
NIGHT_SAMPLE_INTERVAL_SECONDS = 300
NIGHT_SAMPLE_MAX_FILES = 1000
NIGHT_EXPOSURE_US = 4_000_000
NIGHT_GAIN = 16.0
NIGHT_SETTLE_MAX_FRAMES = 24
DAY_NEITHER_SAMPLE_INTERVAL_SECONDS = 900
DAY_NEITHER_SAMPLE_MAX_FILES = 500
DAY_NEITHER_MIN_RGB = 12.0

# Adaptive Day/Night Exposure Controller (formally verified in specs/DayNightExposure.tla)
NIGHT_EXPOSURE_LADDER = (
    (250_000, 8.0),
    (500_000, 12.0),
    (1_000_000, 12.0),
    (2_000_000, 16.0),
    (4_000_000, 16.0),
    (8_000_000, 12.0),
    (12_000_000, 12.0),
)
NIGHT_ENTER_STEP = 2          # 1-indexed rung (500 ms @ 12x) to avoid dusk blowout
NIGHT_ENTER_DARK_STREAK = 2   # consecutive dark day cycles before entering Night Mode
NIGHT_MODE_COOLDOWN = 2       # cycles after mode flip before opposite flip (except blowout)
DAY_RGB_DARK_THRESHOLD = 10.0
NIGHT_TARGET_RGB_LOW = 22.0
NIGHT_TARGET_RGB_HIGH = 75.0
NIGHT_BLOWOUT_RGB_MEAN = 150.0
NIGHT_BLOWOUT_RGB_P95 = 245.0
NIGHT_MIN_USABLE_RGB = 4.0


class TimestampedStream:
    """Prefix each output line with the local time.

    Wrapping the stream leaves the print() calls unchanged. The prefix is only
    added after a newline, so the \\r-redrawing progress bar stays on one line.
    """

    def __init__(self, stream):
        self._stream = stream
        self._at_line_start = True

    def write(self, text):
        lines = text.split("\n")
        for i, line in enumerate(lines):
            if line and self._at_line_start:
                self._stream.write(datetime.now().strftime("%Y-%m-%d %H:%M:%S "))
                self._at_line_start = False
            if line:
                self._stream.write(line)
            if i < len(lines) - 1:
                self._stream.write("\n")
                self._at_line_start = True

    def flush(self):
        self._stream.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


class Classification:
    def __init__(self, idx: int, score: float):
        self.idx = idx
        self.score = score


def get_label(labels, idx: int) -> str:
    """Retrieve the label corresponding to the classification index."""
    if idx < 0 or idx >= len(labels):
        print(f"Warning: label index {idx} out of range (0-{len(labels) - 1})")
        return "unknown"
    return labels[idx]


def frame_rgb_stats(request):
    """Return (rgb_mean, rgb_p95) from a strided 3-channel RGB view (ignoring XBGR alpha=255)."""
    try:
        arr = request.make_array("main")
        sample = arr[::8, ::8] if arr.ndim >= 2 else arr
        rgb = sample[..., :3] if sample.ndim == 3 and sample.shape[2] >= 3 else sample
        return float(np.mean(rgb)), float(np.percentile(rgb, 95))
    except Exception as e:
        print(f"Error computing RGB stats: {e}")
        return None, None


class ExposureController:
    """Adaptive Day/Night exposure state machine (verified in specs/DayNightExposure.tla)."""

    def __init__(
        self,
        ladder=NIGHT_EXPOSURE_LADDER,
        enter_step=NIGHT_ENTER_STEP,
        enter_dark_streak=NIGHT_ENTER_DARK_STREAK,
        mode_cooldown=NIGHT_MODE_COOLDOWN,
    ):
        self.ladder = tuple(ladder)
        self.enter_step = max(1, min(enter_step, len(self.ladder)))
        self.enter_dark_streak = enter_dark_streak
        self.mode_cooldown = mode_cooldown
        self.mode = "day"
        self.exp_step = 0
        self.dark_streak = 0
        self.cooldown = 0

    @property
    def is_at_max_step(self) -> bool:
        return self.mode == "night" and self.exp_step >= len(self.ladder)

    def current_exposure(self):
        """Return (exposure_us, gain) for current night rung, or None in day auto mode."""
        if self.mode != "night" or self.exp_step <= 0:
            return None
        return self.ladder[self.exp_step - 1]

    def update(self, rgb_mean: float, rgb_p95: float) -> str:
        """Advance state machine for one cycle and return transition action name."""
        next_cd = self.cooldown - 1 if self.cooldown > 0 else 0

        if self.mode == "day":
            if rgb_mean < DAY_RGB_DARK_THRESHOLD:
                if self.dark_streak + 1 >= self.enter_dark_streak and self.cooldown == 0:
                    self.mode = "night"
                    self.exp_step = self.enter_step
                    self.dark_streak = 0
                    self.cooldown = self.mode_cooldown
                    return "enter_night"
                self.dark_streak = min(self.dark_streak + 1, self.enter_dark_streak)
                self.cooldown = next_cd
                return "stay"
            self.dark_streak = 0
            self.cooldown = next_cd
            return "stay"

        # Night mode transitions
        if rgb_mean >= NIGHT_BLOWOUT_RGB_MEAN or rgb_p95 >= NIGHT_BLOWOUT_RGB_P95:
            self.mode = "day"
            self.exp_step = 0
            self.dark_streak = 0
            self.cooldown = self.mode_cooldown
            return "exit_day_blowout"

        if rgb_mean < NIGHT_TARGET_RGB_LOW and self.exp_step < len(self.ladder):
            self.exp_step += 1
            self.cooldown = next_cd
            return "step_up"

        if rgb_mean > NIGHT_TARGET_RGB_HIGH and self.exp_step > 1:
            self.exp_step -= 1
            self.cooldown = next_cd
            return "step_down"

        if rgb_mean > NIGHT_TARGET_RGB_HIGH and self.exp_step == 1 and self.cooldown == 0:
            self.mode = "day"
            self.exp_step = 0
            self.dark_streak = 0
            self.cooldown = self.mode_cooldown
            return "exit_day_bright"

        self.cooldown = next_cd
        return "stay"

    def apply_controls(self, picam2, intrinsics, max_settle=NIGHT_SETTLE_MAX_FRAMES) -> bool:
        """Push the current mode/rung to Picamera2 and wait for exposure to settle."""
        if self.mode == "day":
            fps = day_frame_rate(intrinsics)
            day_us = round(1_000_000 / fps)
            print(f"ExposureController: switching to Day auto mode ({fps:g} fps)")
            picam2.set_controls({
                "AeEnable": True,
                "FrameDurationLimits": (day_us, day_us),
            })
            for _ in range(CAMERA_BUFFER_COUNT):
                req = picam2.capture_request()
                req.release()
            sd_notify("WATCHDOG=1")
            return True

        exp_us, gain = self.current_exposure()
        frame_us = exp_us + 20_000
        print(f"ExposureController: switching to Night rung {self.exp_step}/{len(self.ladder)} ({exp_us / 1_000_000:.2f}s @ {gain:.1f}x)")
        picam2.set_controls({
            "AeEnable": False,
            "FrameDurationLimits": (frame_us, frame_us),
            "ExposureTime": exp_us,
            "AnalogueGain": gain,
        })
        settled = False
        for _ in range(max_settle):
            req = picam2.capture_request()
            try:
                meta = req.get_metadata()
            finally:
                req.release()
            sd_notify("WATCHDOG=1")
            if _exposure_settled(meta, exp_us, gain):
                settled = True
                break
        if not settled:
            print(f"Warning: Night rung {self.exp_step} did not settle within {max_settle} frames")
        return settled


def is_image_too_dark(request, darkness_threshold=30):
    """
    Check if an image is too dark based on average pixel intensity.

    Args:
        request: The camera request object containing the image
        darkness_threshold: Threshold below which the image is considered dark (0-255)

    Returns:
        bool: True if the image is too dark, False otherwise
    """
    try:
        arr = request.make_array("main")
        sample = arr[::8, ::8] if arr.ndim >= 2 else arr
        avg_brightness = np.mean(sample)
        print(f"Average image brightness: {avg_brightness:.2f}")
        return avg_brightness < darkness_threshold
    except Exception as e:
        print(f"Error checking image brightness: {e}")
        return False


def parse_classification_results(imx500, request, intrinsics, last_detections):
    """Parse the output tensor into classification results."""
    np_outputs = imx500.get_outputs(request.get_metadata())
    if np_outputs is None:
        return last_detections

    np_output = np_outputs[0].flatten()

    if intrinsics.softmax:
        np_output = softmax(np_output)

    array_size = np_output.size
    if array_size == 0:
        print("Warning: Empty output array")
        return last_detections

    print(f"Original output shape: {np_outputs[0].shape}")
    print(f"Flattened output size: {array_size}")

    num_top = min(3, array_size)
    top_indices = np.argsort(-np_output)[:num_top]
    print(f"Top indices: {top_indices}")

    last_detections = [Classification(int(index), float(np_output[index])) for index in top_indices]

    print(f"Number of top results: {num_top}")
    print(f"Top scores: {[float(np_output[i]) for i in top_indices]}")

    return last_detections


def compute_duration_seconds(elapsed, default=CYCLE_SECONDS, max_seconds=MAX_ENTRY_SECONDS):
    """Clamp elapsed seconds to [1, max_seconds], falling back to default on the first cycle."""
    if elapsed is None:
        return default
    return min(max(1, round(elapsed)), max_seconds)


def add_to_data_dynamodb(dynamodb_table, timestamp, image_name, cat_label, cat_confidence, duration_seconds=None):
    date = timestamp.split('_')[0]
    item = {
        'Date': date,
        'Timestamp': timestamp,
        'image_name': image_name,
        'label': cat_label,
        'confidence': cat_confidence,
    }
    if duration_seconds is not None:
        item['duration_seconds'] = int(duration_seconds)
    try:
        dynamodb_table.put_item(Item=item)
    except (BotoCoreError, ClientError) as e:
        print(f"Error writing detection to DynamoDB: {e}")
        return False
    print(f"Added entry to data DynamoDB: {timestamp}, {image_name}, {cat_label}, {cat_confidence}, duration={duration_seconds}s")
    return True


def add_to_url_dynamodb(dynamodb_table, s3_url):
    try:
        dynamodb_table.put_item(
            Item={
                'URL': 'url',
                'URL_value': s3_url
            }
        )
    except (BotoCoreError, ClientError) as e:
        print(f"Error writing URL to DynamoDB: {e}")
        return False
    print(f"Added entry to URL DynamoDB: {s3_url}")
    return True


def upload_to_s3(s3_client, file_name, bucket, object_name=None):
    if object_name is None:
        object_name = os.path.basename(file_name)

    try:
        s3_client.upload_file(file_name, bucket, object_name)
    except (BotoCoreError, ClientError) as e:
        # BotoCoreError covers the DNS/connection failures ClientError misses.
        print(f"Error uploading to S3: {e}")
        return None

    s3_url = f"https://{bucket}.s3.amazonaws.com/{object_name}"
    return s3_url


def save_and_upload_image(request, s3_client, url_table, s3_bucket, image_name, imgs_dir=IMGS_DIR):
    """Save frame locally, upload to S3, update URL table, and remove local copy on success."""
    dir_path = os.path.join(imgs_dir, image_name)
    os.makedirs(os.path.dirname(dir_path), exist_ok=True)
    request.save("main", dir_path)

    s3_url = upload_to_s3(s3_client, dir_path, s3_bucket)
    if s3_url:
        add_to_url_dynamodb(url_table, s3_url)
        if os.path.exists(dir_path):
            os.remove(dir_path)
            print(f"Image {dir_path} deleted.")
    else:
        print(f"S3 upload failed, keeping local image: {dir_path}")
    return s3_url


def retry_pending_uploads(s3_client, s3_bucket, imgs_dir=IMGS_DIR):
    """Retry uploading any leftover local .jpg images from earlier S3 failures."""
    if not os.path.isdir(imgs_dir):
        return 0
    uploaded = 0
    for name in sorted(os.listdir(imgs_dir)):
        if not name.endswith(".jpg"):
            continue
        file_path = os.path.join(imgs_dir, name)
        if not os.path.isfile(file_path):
            continue
        if upload_to_s3(s3_client, file_path, s3_bucket):
            if os.path.exists(file_path):
                os.remove(file_path)
            uploaded += 1
        else:
            break
    return uploaded


def button_pressed(button_event, gpio, level, tick):
    if level == 0:
        button_event.set()
        print("Button press detected")


def classify_request(request, imx500, intrinsics, labels, darkness_threshold=DARKNESS_THRESHOLD):
    """Return (label, confidence). Dark frames return ('none', 1.0); empty outputs return (None, 0.0)."""
    if is_image_too_dark(request, darkness_threshold):
        print("Image is too dark - classifying as 'none'")
        return "none", 1.0

    results = parse_classification_results(imx500, request, intrinsics, [])
    if not results:
        return None, 0.0

    top_result = results[0]
    label = get_label(labels, top_result.idx)
    confidence = top_result.score
    print(f'Predicted class: {label} with confidence: {confidence:.2%}')
    return label, confidence


def process_detection(request, imx500, intrinsics, data_table, url_table, s3_client, labels,
                      s3_bucket=None, is_button_triggered=False, previous_label=None,
                      darkness_threshold=30, duration_seconds=None, imgs_dir=IMGS_DIR):
    label, confidence = classify_request(request, imx500, intrinsics, labels, darkness_threshold)

    current_datetime = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    image_name = f"{current_datetime}_{uuid.uuid4()}.jpg"

    if label == "none":
        if is_button_triggered:
            add_to_data_dynamodb(data_table, current_datetime, image_name, "none", 100)
            save_and_upload_image(request, s3_client, url_table, s3_bucket, image_name, imgs_dir=imgs_dir)
        return "none"

    if label is not None:
        if label == previous_label and confidence > CONFIDENCE_THRESHOLD and label != 'neither':
            print(f"Consecutive detection confirmed: {label}")
            add_to_data_dynamodb(
                data_table, current_datetime, image_name, label, int(confidence * 100),
                duration_seconds=duration_seconds,
            )

        if is_button_triggered and label != 'neither':
            print(f"Button-triggered upload: {label}")
            save_and_upload_image(request, s3_client, url_table, s3_bucket, image_name, imgs_dir=imgs_dir)

        return label
    return previous_label


def setup_output_streams():
    """Line-buffer stdout/stderr and prefix every line with the time."""
    # Redirected to a file, Python block-buffers stdout: that delayed the log by
    # ~9 minutes and made a healthy run look hung to the watchdog.
    if hasattr(sys.stdout, "reconfigure"):  # a captured StringIO has none
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)
    sys.stdout = TimestampedStream(sys.stdout)
    sys.stderr = TimestampedStream(sys.stderr)


def load_settings():
    """Read .env and return the required settings, or exit naming the missing ones."""
    load_dotenv()

    missing = [var for var in REQUIRED_ENV_VARS if not os.getenv(var)]
    if missing:
        sys.exit(f"Missing required environment variables: {', '.join(missing)}")

    return {var: os.getenv(var) for var in REQUIRED_ENV_VARS}


def create_aws_clients(settings):
    """Return (data_table, url_table, s3_client)."""
    credentials = dict(
        aws_access_key_id=settings['AWS_ACCESS_KEY_ID'],
        aws_secret_access_key=settings['AWS_SECRET_ACCESS_KEY'],
        region_name=settings['AWS_REGION'],
        config=AWS_CONFIG,
    )
    dynamodb = boto3.resource('dynamodb', **credentials)
    data_table = dynamodb.Table(settings['DYNAMODB_DATA_TABLE_NAME'])
    url_table = dynamodb.Table(settings['DYNAMODB_URL_TABLE_NAME'])
    s3_client = boto3.client('s3', **credentials)
    return data_table, url_table, s3_client


def connect_gpio(button_pin=BUTTON_PIN):
    """Connect to the pigpio daemon and set the button pin up as a pulled-up input."""
    pi = pigpio.pi()
    if not pi.connected:
        exit("Failed to connect to pigpio daemon")

    pi.set_mode(button_pin, pigpio.INPUT)
    pi.set_pull_up_down(button_pin, pigpio.PUD_UP)
    pi.set_glitch_filter(button_pin, BUTTON_GLITCH_FILTER_US)
    return pi


def load_model(model_path=MODEL_PATH, labels_path=LABELS_PATH):
    """Load the classification network. Return (imx500, intrinsics, labels)."""
    imx500 = IMX500(model_path)

    intrinsics = imx500.network_intrinsics
    if not intrinsics:
        intrinsics = NetworkIntrinsics()
        intrinsics.task = "classification"
    elif intrinsics.task != "classification":
        print("Network is not a classification task")
        exit()

    labels = intrinsics.labels
    if labels is None:
        with open(labels_path, "r") as f:
            labels = f.read().splitlines()
    intrinsics.update_with_defaults()
    return imx500, intrinsics, labels


def create_camera(imx500, intrinsics):
    """Return (picam2, config) for the camera the network runs on."""
    picam2 = Picamera2(imx500.camera_num)
    config = picam2.create_preview_configuration(
        controls={"FrameRate": day_frame_rate(intrinsics)},
        buffer_count=CAMERA_BUFFER_COUNT,
    )
    return picam2, config


def register_button(pi, button_event, button_pin=BUTTON_PIN):
    """Signal button_event when the button is pressed (falling edge)."""
    pi.callback(
        button_pin,
        pigpio.FALLING_EDGE,
        lambda gpio, level, tick: button_pressed(button_event, gpio, level, tick),
    )


def start_camera(picam2, config, imx500, intrinsics):
    imx500.show_network_fw_progress_bar()
    picam2.start(config)
    if intrinsics.preserve_aspect_ratio:
        imx500.set_auto_aspect_ratio()


def run_button_capture(picam2, imx500, intrinsics, data_table, url_table, s3_client, labels, s3_bucket,
                       darkness_threshold=DARKNESS_THRESHOLD, imgs_dir=IMGS_DIR):
    """Capture and upload a frame immediately in response to a button press."""
    print("Processing button-triggered image")
    request = picam2.capture_request()
    try:
        return process_detection(
            request, imx500, intrinsics, data_table, url_table, s3_client, labels,
            s3_bucket=s3_bucket, is_button_triggered=True,
            previous_label=None, darkness_threshold=darkness_threshold, imgs_dir=imgs_dir,
        )
    finally:
        request.release()


def run_detection_cycle(picam2, imx500, intrinsics, data_table, url_table, s3_client, labels, s3_bucket,
                        duration_seconds=CYCLE_SECONDS, darkness_threshold=DARKNESS_THRESHOLD,
                        confirm_delay=CONFIRM_DELAY_SECONDS, imgs_dir=IMGS_DIR,
                        exposure_controller=None):
    """Capture and classify one frame; on a confident cat hit, confirm with a quick second frame."""
    print("Processing regular cycle image")
    request = picam2.capture_request()
    effective_threshold = darkness_threshold

    if exposure_controller is not None:
        action = "stay"
        released = False
        try:
            rgb_mean, rgb_p95 = frame_rgb_stats(request)
            action = exposure_controller.update(rgb_mean, rgb_p95) if rgb_mean is not None else "stay"
            if action != "stay":
                print(
                    f"ExposureController action={action} mode={exposure_controller.mode} "
                    f"step={exposure_controller.exp_step} (rgb_mean={rgb_mean:.1f}, p95={rgb_p95:.1f})"
                )
        except Exception:
            request.release()
            released = True
            raise
        if action != "stay" and not released:
            request.release()
            exposure_controller.apply_controls(picam2, intrinsics)
            request = picam2.capture_request()
            rgb_mean, rgb_p95 = frame_rgb_stats(request)

        try:
            if exposure_controller.mode == "day":
                if rgb_mean is not None and rgb_mean < DAY_RGB_DARK_THRESHOLD:
                    print(f"Day frame dark (rgb_mean={rgb_mean:.1f}, streak={exposure_controller.dark_streak}) - classifying 'none'")
                    return "none"
                label, confidence = classify_request(request, imx500, intrinsics, labels, darkness_threshold=0)
                effective_threshold = 0
            else:
                if rgb_mean is not None and (rgb_mean >= NIGHT_BLOWOUT_RGB_MEAN or rgb_p95 >= NIGHT_BLOWOUT_RGB_P95):
                    print(f"Night frame blown out (rgb_mean={rgb_mean:.1f}, p95={rgb_p95:.1f}) - classifying 'none'")
                    return "none"
                if exposure_controller.is_at_max_step and rgb_mean is not None and rgb_mean < NIGHT_MIN_USABLE_RGB:
                    print(f"Night frame pitch black at max rung (rgb_mean={rgb_mean:.1f}) - classifying 'none'")
                    return "none"
                label, confidence = classify_request(request, imx500, intrinsics, labels, darkness_threshold=0)
                effective_threshold = 0
        finally:
            request.release()
    else:
        try:
            label, confidence = classify_request(request, imx500, intrinsics, labels, darkness_threshold)
        finally:
            request.release()

    if label is None or label in ("none", "neither") or confidence <= CONFIDENCE_THRESHOLD:
        return label

    sleep_sec = confirm_delay
    if exposure_controller is not None and exposure_controller.mode == "night":
        exp_us, _ = exposure_controller.current_exposure()
        sleep_sec = max(0.0, confirm_delay - (exp_us / 1_000_000))
    if sleep_sec > 0:
        time.sleep(sleep_sec)

    confirm_request = picam2.capture_request()
    try:
        return process_detection(
            confirm_request, imx500, intrinsics, data_table, url_table, s3_client, labels,
            s3_bucket=s3_bucket, is_button_triggered=False,
            previous_label=label, darkness_threshold=effective_threshold,
            duration_seconds=duration_seconds, imgs_dir=imgs_dir,
        )
    finally:
        confirm_request.release()


def install_signal_handlers():
    """Convert SIGTERM into KeyboardInterrupt so the camera and GPIO stop cleanly."""
    def _handle_sigterm(signum, frame):
        raise KeyboardInterrupt()

    signal.signal(signal.SIGTERM, _handle_sigterm)


def sd_notify(message: str) -> bool:
    """Send a systemd sd_notify message if NOTIFY_SOCKET is set."""
    addr = os.getenv("NOTIFY_SOCKET")
    if not addr:
        return False
    if addr.startswith("@"):
        addr = "\0" + addr[1:]
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
            sock.connect(addr)
            sock.sendall(message.encode("utf-8"))
        return True
    except OSError as e:
        print(f"Warning: systemd notify failed: {e}")
        return False


def _exposure_settled(meta, target_exp, target_gain):
    actual_exp = meta.get("ExposureTime")
    actual_gain = meta.get("AnalogueGain")
    if actual_exp is None or actual_gain is None:
        return False
    exp_ok = abs(actual_exp - target_exp) <= max(5_000, 0.10 * target_exp)
    gain_ok = abs(actual_gain - target_gain) <= max(0.5, 0.15 * target_gain)
    return exp_ok and gain_ok


def capture_night_sample(picam2, intrinsics, samples_dir=NIGHT_SAMPLES_DIR,
                         max_files=NIGHT_SAMPLE_MAX_FILES, exposure_us=NIGHT_EXPOSURE_US,
                         gain=NIGHT_GAIN, max_settle=NIGHT_SETTLE_MAX_FRAMES):
    """Capture one long-exposure training frame while dark without writing to AWS."""
    os.makedirs(samples_dir, exist_ok=True)
    existing = sum(1 for name in os.listdir(samples_dir) if name.endswith(".jpg"))
    if existing >= max_files:
        return None

    frame_us = exposure_us + 20_000
    day_us = round(1_000_000 / day_frame_rate(intrinsics))
    print(f"Capturing night training sample ({exposure_us // 1_000_000}s @ {gain}x)...")
    try:
        picam2.set_controls({
            "AeEnable": False,
            "FrameDurationLimits": (frame_us, frame_us),
            "ExposureTime": exposure_us,
            "AnalogueGain": gain,
        })
        settled = False
        for _ in range(max_settle):
            req = picam2.capture_request()
            try:
                meta = req.get_metadata()
            finally:
                req.release()
            if _exposure_settled(meta, exposure_us, gain):
                settled = True
                break

        if not settled:
            print("Night training sample skipped: exposure did not settle in time")
            return None

        req = picam2.capture_request()
        try:
            meta = req.get_metadata()
            stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            out_path = os.path.join(samples_dir, f"{stamp}_exp{exposure_us // 1_000_000}s_g{int(gain)}.jpg")
            req.save("main", out_path)
            arr = req.make_array("main")
            sample = arr[::8, ::8] if arr.ndim >= 2 else arr
            rgb = sample[..., :3] if sample.ndim == 3 and sample.shape[2] >= 3 else sample
            print(
                f"Saved night training sample: {out_path} "
                f"(exp={meta.get('ExposureTime')}us gain={meta.get('AnalogueGain')} rgb={float(np.mean(rgb)):.2f})"
            )
            return out_path
        finally:
            req.release()
    except Exception as e:
        print(f"Error capturing night training sample: {e}")
        return None
    finally:
        picam2.set_controls({
            "AeEnable": True,
            "FrameDurationLimits": (day_us, day_us),
        })
        for _ in range(CAMERA_BUFFER_COUNT):
            req = picam2.capture_request()
            req.release()


def day_frame_rate(intrinsics):
    """Return daytime FPS from DAY_FRAME_RATE, defaulting to DEFAULT_DAY_FRAME_RATE and capped by model rate."""
    raw = os.getenv("DAY_FRAME_RATE", "").strip()
    fps = DEFAULT_DAY_FRAME_RATE
    if raw:
        try:
            parsed = float(raw)
            if parsed > 0 and math.isfinite(parsed):
                fps = parsed
            else:
                print(f"Warning: invalid DAY_FRAME_RATE={raw!r}; using {DEFAULT_DAY_FRAME_RATE:g} fps")
        except ValueError:
            print(f"Warning: invalid DAY_FRAME_RATE={raw!r}; using {DEFAULT_DAY_FRAME_RATE:g} fps")
    max_rate = getattr(intrinsics, "inference_rate", None)
    if isinstance(max_rate, (int, float)) and max_rate > 0:
        fps = min(fps, float(max_rate))
    return fps


def adaptive_night_mode_enabled():
    return os.getenv("ADAPTIVE_NIGHT_MODE", "").strip().lower() in ("1", "true", "yes")


def night_sample_collection_enabled():
    return os.getenv("COLLECT_NIGHT_SAMPLES", "").strip().lower() in ("1", "true", "yes")


def day_neither_sample_collection_enabled():
    return os.getenv("COLLECT_DAY_NEITHER_SAMPLES", "").strip().lower() in ("1", "true", "yes")


def capture_adaptive_night_sample(picam2, exposure_controller, samples_dir=NIGHT_SAMPLES_DIR,
                                  max_files=NIGHT_SAMPLE_MAX_FILES):
    """Save one already-exposed frame while in Adaptive Night Mode without changing controls."""
    exp = exposure_controller.current_exposure()
    if exp is None:
        return None
    os.makedirs(samples_dir, exist_ok=True)
    existing = sum(1 for name in os.listdir(samples_dir) if name.endswith(".jpg"))
    if existing >= max_files:
        return None

    exp_us, gain = exp
    req = picam2.capture_request()
    try:
        rgb_mean, rgb_p95 = frame_rgb_stats(req)
        if rgb_mean is not None and (rgb_mean >= NIGHT_BLOWOUT_RGB_MEAN or rgb_p95 >= NIGHT_BLOWOUT_RGB_P95):
            return None
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        exp_tag = f"{exp_us // 1_000_000}s" if exp_us >= 1_000_000 else f"{exp_us // 1_000}ms"
        out_path = os.path.join(samples_dir, f"{stamp}_exp{exp_tag}_g{int(gain)}.jpg")
        req.save("main", out_path)
        print(f"Saved adaptive night sample: {out_path} (rgb={rgb_mean})")
        return out_path
    except Exception as e:
        print(f"Error capturing adaptive night sample: {e}")
        return None
    finally:
        req.release()


def capture_day_neither_sample(picam2, samples_dir=DAY_NEITHER_SAMPLES_DIR,
                               max_files=DAY_NEITHER_SAMPLE_MAX_FILES):
    """Capture one daytime empty-bed ('neither') training frame without writing to AWS."""
    os.makedirs(samples_dir, exist_ok=True)
    existing = sum(1 for name in os.listdir(samples_dir) if name.endswith(".jpg"))
    if existing >= max_files:
        return None

    req = picam2.capture_request()
    try:
        rgb_mean, _ = frame_rgb_stats(req)
        if rgb_mean is not None and rgb_mean < DAY_NEITHER_MIN_RGB:
            print(f"Skipped dark frame for daytime neither sample (rgb_mean={rgb_mean:.1f})")
            return None
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        out_path = os.path.join(samples_dir, f"{stamp}_neither.jpg")
        req.save("main", out_path)
        print(f"Saved daytime neither training sample: {out_path}")
        return out_path
    except Exception as e:
        print(f"Error capturing daytime neither sample: {e}")
        return None
    finally:
        req.release()


def main():
    setup_output_streams()
    install_signal_handlers()
    settings = load_settings()
    s3_bucket = settings['S3_BUCKET_NAME']
    data_table, url_table, s3_client = create_aws_clients(settings)
    adaptive_night = adaptive_night_mode_enabled()
    collect_night = night_sample_collection_enabled()
    collect_day_neither = day_neither_sample_collection_enabled()
    exposure_controller = ExposureController() if adaptive_night else None

    pi = connect_gpio()
    imx500, intrinsics, labels = load_model()
    picam2, config = create_camera(imx500, intrinsics)

    button_event = threading.Event()
    register_button(pi, button_event)
    start_camera(picam2, config, imx500, intrinsics)
    sd_notify("READY=1")

    mode_desc = "adaptive Day/Night exposure" if adaptive_night else "darkness filter"
    print(f"Starting cat detection with {mode_desc} (day {day_frame_rate(intrinsics):g} fps)...")
    last_cycle_time = None
    last_night_sample_time = None
    last_day_neither_sample_time = None
    next_tick = time.monotonic()
    try:
        while True:
            now = time.monotonic()
            if button_event.is_set():
                button_event.clear()
                run_button_capture(
                    picam2, imx500, intrinsics, data_table, url_table,
                    s3_client, labels, s3_bucket,
                )
                sd_notify("WATCHDOG=1")
            elif now >= next_tick:
                elapsed = None if last_cycle_time is None else now - last_cycle_time
                duration_seconds = compute_duration_seconds(elapsed)
                last_cycle_time = now
                next_tick += CYCLE_SECONDS
                if next_tick <= now:
                    next_tick = now + CYCLE_SECONDS
                retry_pending_uploads(s3_client, s3_bucket)
                cycle_kwargs = {"duration_seconds": duration_seconds}
                if exposure_controller is not None:
                    cycle_kwargs["exposure_controller"] = exposure_controller
                label = run_detection_cycle(
                    picam2, imx500, intrinsics, data_table, url_table,
                    s3_client, labels, s3_bucket, **cycle_kwargs,
                )
                if collect_night and exposure_controller is not None and exposure_controller.mode == "night":
                    sample_now = time.monotonic()
                    if last_night_sample_time is None or (sample_now - last_night_sample_time) >= NIGHT_SAMPLE_INTERVAL_SECONDS:
                        capture_adaptive_night_sample(picam2, exposure_controller)
                        last_night_sample_time = time.monotonic()
                elif collect_night and exposure_controller is None and label == "none":
                    sample_now = time.monotonic()
                    if last_night_sample_time is None or (sample_now - last_night_sample_time) >= NIGHT_SAMPLE_INTERVAL_SECONDS:
                        capture_night_sample(picam2, intrinsics)
                        last_night_sample_time = time.monotonic()
                elif collect_day_neither and label == "neither" and (exposure_controller is None or exposure_controller.mode == "day"):
                    sample_now = time.monotonic()
                    if last_day_neither_sample_time is None or (sample_now - last_day_neither_sample_time) >= DAY_NEITHER_SAMPLE_INTERVAL_SECONDS:
                        capture_day_neither_sample(picam2)
                        last_day_neither_sample_time = time.monotonic()
                sd_notify("WATCHDOG=1")

            remaining = next_tick - time.monotonic()
            if remaining > 0 and not button_event.is_set():
                button_event.wait(timeout=remaining)

    except KeyboardInterrupt:
        print("Program stopped by user")
    finally:
        sd_notify("STOPPING=1")
        picam2.stop()
        pi.stop()


if __name__ == "__main__":
    main()
