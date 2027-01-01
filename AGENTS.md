# Agent guide

A Raspberry Pi camera that logs which cat is at the desk, the Lambdas that serve that to the website, and the model training. Start with the [README](README.md).

| Part | Where | Guide |
| --- | --- | --- |
| Detector on the Pi | `cat_finder.py`, `catfinder.service` | [README](README.md) |
| API | `lambda/` | [lambda/README.md](lambda/README.md) |
| Model training and export | `training/` | [training/README.md](training/README.md) |
| Night mode and sample collection | `docs/` | [night_mode_and_retraining.md](docs/night_mode_and_retraining.md) |
| TLA+ models of the rollup and night mode | `specs/` | `specs/verify.sh` |

## Check your work

```bash
uv sync --locked
uv run --locked pytest -q
uv run --locked mutation-agent --no-llm --diff-base origin/main
```

CI runs the same on pull requests. If a mutation survives, add a test that catches it. After changing the daily rollup or the day and night switch, run `specs/verify.sh` too.

## Rules

- **Merging deploys nothing.** The Pi and the Lambdas are each updated by hand. Ask before either, and preview a Lambda with `./lambda/deploy.sh --dry-run`.
- **The camera is live.** Ask before stopping `catfinder.service`, or anything else that uses the camera, and start it again afterwards.
- **The API has several readers:** the website's cat tracker, a Vestaboard and a Tidbyt app. Add fields rather than renaming or removing them, and keep `duration_seconds`. The website checks responses against `app/contracts/catTracker.ts` in [tylerbarron-dot-com](https://github.com/trbarron/tylerbarron-dot-com).
- **Keep the old model** when replacing `network.rpk`, and check the new one on both day and night frames first.
- **Never commit** `.env` or captured images. They show the inside of a home.
