# Cat Finder

A Raspberry Pi IoT application that detects specific cats using the IMX500 AI accelerator camera module and logs detections to AWS.

## How It Works

The system continuously captures images using a Raspberry Pi camera with the IMX500 AI chip, which runs an on-device classification model. On each drift-free cycle (~41 s), a confident cat detection is verified with a quick 1.5 s confirmation frame and logged to DynamoDB along with the actual elapsed `duration_seconds` since the previous cycle. A physical button wakes the loop immediately to capture and upload a photo to S3.

Images that are too dark (below a configurable brightness threshold) are automatically classified as "none" to avoid false positives.

## Hardware Requirements

- Raspberry Pi (tested on Rasp Pi Zero 2 W)
- Raspberry Pi AI Camera (IMX500 sensor)
- Push button connected to GPIO 17
- pigpio daemon running (`sudo pigpiod`)

## Wiring

| Component | Pi Connection |
|-----------|--------------|
| Button leg A | GPIO 17 (Pin 11) |
| Button leg B | GND (Pin 6) |

The button uses the internal pull-up resistor; pressing it pulls GPIO 17 LOW.

## Software Dependencies

- Python 3
- numpy
- boto3
- python-dotenv
- pigpio
- picamera2

Install dependencies:

```bash
pip install numpy boto3 python-dotenv
```

`pigpio` and `picamera2` are typically pre-installed on Raspberry Pi OS.

## Setup

1. Clone the repository:

```bash
git clone https://github.com/trbarron/cat_finder.git
cd cat_finder
```

2. Copy the example environment file and fill in your AWS credentials:

```bash
cp .env_example .env
```

Required environment variables:
- `AWS_ACCESS_KEY_ID`
- `AWS_SECRET_ACCESS_KEY`
- `AWS_REGION`
- `DYNAMODB_DATA_TABLE_NAME`
- `DYNAMODB_URL_TABLE_NAME`
- `S3_BUCKET_NAME`

3. Place your trained model file as `network.rpk` in the project directory.

4. Ensure `labels.txt` contains your class labels (one per line). Default labels: `neither`, `checo`, `tuni`.

5. Start the pigpio daemon:

```bash
sudo pigpiod
```

## Usage

```bash
python cat_finder.py
```

The script will:
- Validate that all required environment variables are set
- Initialize the camera and AI model
- Run a monotonic ~41 s detection cadence and record actual elapsed `duration_seconds` per confirmed detection (verified via a 1.5 s follow-up frame, >75% confidence)
- Wake immediately on button press to capture and upload the image to S3 (and retry any leftover failed uploads in `imgs/`)

Stop with `Ctrl+C`.

## Testing

Run the detector tests on a laptop or in CI. The [standalone package](https://github.com/trbarron/mutation-agent/blob/ebfbfe53f0a99f51d6aa790b31b1332433893c2d/README.md) maintains the framework tests. The tests replace the camera, GPIO and AWS clients with mocks. The following commands work without an API key.

```bash
uv sync --locked
uv run --locked pytest -q
uv run --locked mutation-agent --no-llm
uv run --locked mutation-agent --no-llm --diff-base origin/main
```

The first mutation command measures the whole detector. The second checks functions changed since the merge base with `origin/main`, as CI does for pull requests. For model-assisted triage and test generation, the [framework](agentic_testing/README.md) defaults to the Codex CLI with ChatGPT sign-in. The OpenAI API requires explicit selection. The [hardening playbook](agentic_testing/PLAYBOOK.md) includes a worked example, the remaining survivors and setup instructions for another repository.

## AWS Backend

Detections land in two DynamoDB tables (`catData` for detection entries,
a URL table holding the latest S3 image URL). The `lambda/` directory
contains the AWS Lambda functions that serve this data to the website —
see [lambda/README.md](lambda/README.md). Deploy them with
`./lambda/deploy.sh --profile <admin>` (use `--dry-run` to preview).

### Running as a systemd service

Install `catfinder.service` so `cat_finder.py` starts after `pigpiod` on boot,
restarts on crashes, and uses systemd's native software watchdog
(`Type=notify`, `WatchdogSec=600`):

```bash
sudo install -m 644 catfinder.service /etc/systemd/system/catfinder.service
sudo systemctl daemon-reload
sudo systemctl enable --now catfinder.service
```

`cat_finder.py` sends `READY=1` after camera startup and `WATCHDOG=1` after
each detection cycle. If the camera pipeline wedges and stops emitting
heartbeats for 10 minutes, systemd kills and restarts the service automatically.

Logs go to `journald`:

```bash
journalctl -u catfinder -n 50 --no-pager
```

### Low-Light / Night Training Data Collection

See [docs/night_mode_and_retraining.md](docs/night_mode_and_retraining.md) for
IMX500 long-exposure test results, how opt-in night sample collection
(`COLLECT_NIGHT_SAMPLES=1`) works on `pi2`, and the retraining + adaptive Night
Mode rollout plan.