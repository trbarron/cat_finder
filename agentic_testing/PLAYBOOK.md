# Cat Finder mutation testing results

All runs used mutmut 3.10.0 with the same print and logging exclusions. The score is the fraction of non-skipped mutations the tests caught. The camera, GPIO and AWS clients were mocked.

| Detector and tests | Tests | Killed | Survived | No tests | Score |
|---|---:|---:|---:|---:|---:|
| [Original detector](https://github.com/trbarron/cat_finder/commit/1fde42ff0079361d5d88f3c945e0d1a9b702b89b) with original tests | 39 | 202/464 | 258 | 4 | 43.5% |
| Same detector with 38 additional Codex tests, experiment only | 77 | 460/464 | 4 | 0 | 99.1% |
| Refactored detector with reviewed tests in this branch | 70 | 456/465 | 9 | 0 | 98.1% |

The first two rows use identical production code. The third has a different set of mutations because setup and one capture cycle moved out of `main()`. The experiment and the refactor are separate approaches.

## Replay the original baseline

From this branch, copy the locked environment and hints into a fresh directory with only the original detector, labels and tests. Run the following in a subshell so the working directory stays unchanged.

```bash
(
  set -eu
  demo=$(mktemp -d)
  git archive 1fde42ff0079361d5d88f3c945e0d1a9b702b89b cat_finder.py test_cat_finder.py labels.txt | tar -x -C "$demo"
  cp pyproject.toml uv.lock .python-version .gitignore "$demo/"
  mkdir -p "$demo/agentic_testing/hints"
  cp agentic_testing/hints/cat_finder.md "$demo/agentic_testing/hints/"
  cd "$demo"
  git init -q
  git add cat_finder.py test_cat_finder.py labels.txt
  git commit -qm "Record the original detector and tests"
  uv sync --locked
  uv run --locked pytest -q
  uv run --locked mutation-agent --no-llm
  echo "Baseline directory is $demo"
)
```

For the live experiment, we used the Codex CLI with ChatGPT sign-in. The test processes ran with network access blocked, a clean environment and restricted filesystem access. A temporary directory by itself provides no isolation. Set up equivalent restrictions before running generated tests. In the isolated baseline directory, use the following commands.

```bash
uv run --locked mutation-agent --dry-run
uv run --locked mutation-agent --auto
git diff --check
git diff --stat
uv run --locked pytest -q
uv run --locked mutation-agent --no-llm
uv run --locked mutmut results
```

Rules ignored three changes and Codex ignored eight. Triage selected 251 candidates for tests and flagged no possible production bugs. Each of the 38 accepted tests passed on the original code and failed independently on its target. Earlier tests caught 213 other queued candidates. There were no generation errors. The four remaining changes affected a message separator, two flags tested for truth, and a fallback from an empty list to `None`.

Model output varies. To verify the measurement independently, we applied the saved test-only patch to a second copy of the baseline and ran the pinned [standalone package](https://github.com/trbarron/mutation-agent/blob/ebfbfe53f0a99f51d6aa790b31b1332433893c2d/README.md) offline. It reproduced both scores. The detector's Git blob stayed `512d9cf16a303516db514b927a268dd29bbeacde`. The generated test file's blob was `fd39a61fc535c614c161c31b2203922f40e3498f`. The patch is excluded from this branch.

## What to keep

Twenty generated tests exercised the old `main()`. Many repeated hardware setup or checked internal calls. For example, a mock can detect whether the caller supplied an explicit object name even if S3 receives the same key. Prefer checking the key sent to S3. The reviewed suite tests smaller functions, the exact 75% threshold, button capture, failed uploads and camera cleanup.

The reviewed suite leaves nine mutations visible in its full score.

| Location | Count | Reason to leave open under current contracts |
|---|---:|---|
| `process_detection` uploads | 4 | Omitting the object name or passing `None` falls back to the same basename. |
| `process_detection` fallback | 1 | Both `None` and an empty list preserve the previous label. |
| `register_button` | 2 | The handler uses the edge level and ignores the GPIO number and tick. |
| `load_model` | 1 | The default file mode already reads text. |
| `TimestampedStream.write` | 1 | Both `None` and `False` keep later fragments on the same line. |

Revisit these decisions when the contracts change. To adopt the workflow elsewhere, follow the [standalone playbook](https://github.com/trbarron/mutation-agent/blob/ebfbfe53f0a99f51d6aa790b31b1332433893c2d/docs/PLAYBOOK.md) or try the [age threshold example](https://github.com/trbarron/mutation-agent/blob/ebfbfe53f0a99f51d6aa790b31b1332433893c2d/examples/age_gate/README.md).
