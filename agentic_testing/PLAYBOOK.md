# How to harden a Python repository with mutation testing

Start with a passing suite. A mutation tool makes small changes to production code and checks whether the tests detect each one. For each survivor, decide whether the change is equivalent, the suite needs a test, or the original code may be wrong. The first three steps and PR checks work without a model or API key.

Use a development checkout on macOS or Linux with Python 3.12 and uv. The example below uses a package in `src/mypkg/` and pytest tests in `tests/`. Change those paths to match your project. Keep the runtime environment separate from the testing tools.

## Step 0. Check that the repo is ready

Check each item:

- [ ] The test suite passes, every time. Fix flaky tests first: mutation testing runs the suite hundreds of times and amplifies flakiness.
- [ ] The tests run in seconds to a few minutes. For each mutant, mutmut runs only the tests that call the mutated function, but a 30-minute suite is still slow. Split off slow integration tests with a pytest marker and leave them out of the mutation run.
- [ ] The code you want to harden is in functions or methods. mutmut 3 does not mutate module-level code.
- [ ] Python 3.11 or later is available for the tooling (cat_finder uses 3.12). Your app can target an older version: only the test environment needs it.
- [ ] You have `uv`, `git` and, for PRs and issues, `gh`.

## Step 1. Install

1. From the target repository, copy the tracked package files from the checkout containing the rebuilt framework. Use a clean branch and check for an existing directory with the same name first.

   ```bash
   git -C /path/to/rebuilt-checkout archive HEAD agentic_testing | tar -xf -
   ```

   Replace or remove the cat_finder hints in step 5. Keep the framework tests so you can verify the port. If the project has no `pyproject.toml`, run `uv init --bare --python 3.12` first.
2. Add the dependencies:

   ```bash
   uv add --group dev "mutmut==3.10.0" "openai>=2" python-dotenv pytest
   ```

   Pin mutmut because the wrapper uses its indexed diff reader and its result format. Use the default dev group here. If you prefer a separate group, include it in `tool.uv.default-groups` as cat_finder does. Commit the updated lockfile.
3. Merge the following settings into `pyproject.toml`. Preserve existing pytest settings and avoid duplicate TOML tables. For a flat layout, omit `pythonpath` and use the module filename in `source_paths`.

   ```toml
   [tool.pytest.ini_options]
   pythonpath = ["src"]
   testpaths = ["tests", "agentic_testing/tests"]
   norecursedirs = ["mutants", ".agentic_testing_cache"]

   [tool.mutmut]
   on_dependency_change = "rerun"
   source_paths = ["src/mypkg"]                          # what to mutate
   pytest_add_cli_args_test_selection = ["tests/"]       # which tests to run
   # Optional. Check that these calls have no side effects and their text is not part of the contract.
   do_not_mutate_patterns = ['^\s*print\(', '^\s*(logger|logging|log)\.\w+\(']

   [tool.agentic_testing]
   test_file = "tests/test_core.py"     # where new tests go
   base_branch = "main"                 # PRs target this branch
   hints_file = "agentic_testing/hints/mypkg.md"
   # Optional, with defaults:
   # triage_model = "gpt-5.4-mini"
   # generate_model = "gpt-5.4-mini"
   # max_attempts = 5        # try_test calls per mutant
   # flaky_runs = 3          # extra passes required on the original code
   # max_test_lines = 60
   ```

   `source_paths` defaults to the one in `[tool.mutmut]`. The loop writes new tests into exactly one file, `test_file`. If your tests are split into several files, choose the one where new unit tests belong, or run the loop once per file with a different setting.
4. Add these lines to `.gitignore`:

   ```
   mutants/
   .agentic_testing_cache/
   .venv/
   .env
   __pycache__/
   ```

5. Confirm that the package's own tests pass in the new repo: `uv run pytest agentic_testing/tests`. They use a scripted fake LLM and need no API key.

## Step 2. Measure the baseline

```bash
uv sync --locked
uv run --locked pytest -q
uv run --locked python -m agentic_testing --no-llm
uv run mutmut export-cicd-stats && cat mutants/mutmut-cicd-stats.json
```

Record the commit, mutmut version, exclusions and counts. The score is killed ÷ (total − skipped). Untested mutants, timeouts and crashes earn no credit. Compare full runs with the same settings. Refactors can change the denominator. Use `uv run python -m agentic_testing stats` for local history.

For a small check of the setup, try a function that returns `age >= 18` with tests for ages 5 and 30. Both `age > 18` and `age >= 19` should survive. Add a test that accepts age 18. Repeat the full run and verify both mutants are killed. Use a scratch module or a similar real boundary in your code.

Then look at where the open mutants cluster:

```bash
uv run mutmut results | sed -E 's/__mutmut_[0-9]+:.*//' | sort | uniq -c | sort -rn | head
```

Read this list before you spend any tokens:

- **Most survivors in one function?** That function is probably hard to test. For example, a 100-line `main()` that talks to hardware held 56% of cat_finder's survivors. Better tests won't fix that, but a refactor will: pull the logic out into functions that take their dependencies as arguments. Do the refactor first, then run the loop on the new pieces.
- **Many `no tests` mutants?** No test reaches that code at all, which is a coverage gap rather than a weak assertion. These mutants are fine input for the loop.
- **Survivors in string formatting or constants?** Add `do_not_mutate_patterns` for those lines, or put `# pragma: no mutate` on a single line.

## Step 3. Cut the noise

Each mutant that can't matter costs an LLM call. Remove that noise at the source:

- `do_not_mutate_patterns`: a regex per line. A statement that starts on a matching line is skipped.
- `# pragma: no mutate` on one line, or the block forms that mutmut documents.
- `disable_mutation_types`: turns off whole mutation types (for example `["string.lower", "string.upper"]`). `mutmut run` lists the available types if you give a wrong one.
- `do_not_mutate = ["src/mypkg/generated/*"]` skips whole files.

The built-in rule recognizes changes to direct message literals and docstrings. Review these decisions if exception text or log output is a public contract.

## Step 4. Decide the model and the budget

The optional model stages send source extracts, test examples, hints and failure output to the configured provider. Only use them with code you may share. Keep the local cache private. Generated Python runs during verification, before you approve keeping it. Use a disposable environment with no production credentials, no access to hardware and restricted network access. The file guard restores the test file only. It cannot undo arbitrary side effects.

Set `OPENAI_API_KEY` in the environment for model runs. Use an endpoint supporting model lookup, strict JSON schemas and tool calls. Start with `--dry-run --limit 1`, check usage and set a provider budget. The limit bounds the number of open mutants, not the total number of requests.

Both stages default to `gpt-5.4-mini`. In a first run on cat_finder, the small model sometimes chose a verdict that contradicted its own analysis. The schema now asks which behavior is *better* before it asks for the verdict, and the code makes the verdict agree. If you still see wrong `ignore` verdicts on real bugs, set `triage_model` to a stronger model. Triage is the cheaper step to upgrade.

Token use per model is printed at the end of each run and saved in the history. Triage answers are cached by content, so only new or changed mutants cost tokens on later runs.

## Step 5. Write the hints file

The prompts contain the mutated function, the diff, the tests that already reach the code, the top of the test file and the test classes with their `setUp`. That is everything the code itself can show. The hints file is for what it can't show. Keep it to five to ten bullets:

- How external systems are faked: hardware libraries replaced in `sys.modules`, cloud clients passed in as mocks, network patched at a given place.
- Which fixtures or helper classes to reuse.
- What never to do: real network calls, real file writes outside a temp dir, sleeping.
- Any entry point that loops forever, and how existing tests stop it.

[hints/cat_finder.md](hints/cat_finder.md) is an example.

## Step 6. Dry run: triage only

```bash
uv run python -m agentic_testing --dry-run --limit 30
```

Open `.agentic_testing_cache/runs/<id>/triage.json` and spot-check about ten verdicts against the code:

- An `ignore` on something that is clearly a bug means the model is too lenient. Use a stronger triage model or add a hint.
- A `report_bug` must describe a mutant that is *better* than the current code. Read these closely, because they are the most valuable output.
- A `write_test` needs a concrete distinguishing input. A vague one predicts a failed generation.

## Step 7. Write tests, with you approving each one

```bash
uv run python -m agentic_testing --limit 10
```

Each test you are shown has already passed every gate (see README.md). Approve it or reject it. Accepted tests stay in `test_file`; review them with `git diff` and commit them yourself.

When the results look right, switch to unattended mode:

```bash
uv run python -m agentic_testing --auto --pr each      # one small PR per test, easy to review
uv run python -m agentic_testing --auto --pr batch     # one PR for the whole run
```

## Step 8. Review the tests like any other code

A test that passes the gates can still be a bad test. Check:

- [ ] Does it test behavior someone relies on? Or does it pin down an accident (an exact log string, an internal call order)?
- [ ] Is it readable without the mutant? Its name and assertion should explain themselves.
- [ ] Does it mock only what it must? Heavy mocking means the code needs a refactor (see step 2).
- [ ] Would it survive a reasonable refactor of the function?

Close any PR that fails these checks. The `stats` command counts merged versus closed PRs, which is the real quality measure.

## Step 9. Answer the questions

`bug_reports.md` (or the issues, with `--file-issues`) asks one question per finding: "When X, the code does Y; a small change makes it do Z instead. Is Y intended?"

- **Not intended:** fix the code. The mutant usually shows how.
- **Intended:** write a test that documents the behavior, so the next run doesn't ask again.

## Step 10. Keep it running

Run `uv run python -m agentic_testing --no-llm --diff-base origin/main` locally after fetching the base branch. This compares tracked files to the merge base, including working tree edits. It selects whole changed functions and methods. A change to module constants or tests alone needs a full run.

Copy `.github/workflows/tests.yml` and adjust the push branch. CI tests the suite and writes the changed-function report to the job summary. A separate job updates a marked bot comment for eligible same-repository PRs. Forks and Dependabot get the job summary. Keep credentials and generated code out of PR jobs. Run model-backed triage on trusted revisions separately. To post reviewed questions, use `--dry-run --comment-pr N` with the same diff base. Each explicit CLI request posts a new comment.

Before releases, repeat a full run. Review any new gaps, compare counts, and record the reasoning for surviving equivalents. Look at merged versus closed test PRs with `stats`. A useful stopping point is when each material behavior is tested and each possible bug has a decision.

## Worked example from cat_finder

Both runs used mutmut 3.10.0 on `cat_finder.py` with the same exclusions for print and logging statements. The refactor changed the set of possible mutations, so compare the two complete runs. These scores measure the detector only. The framework has its own tests.

| Revision | Detector tests | Killed | Survived | No tests | Score |
|---|---:|---:|---:|---:|---:|
| `1fde42f` with the new configuration | 39 | 202 | 258 | 4 | 43.5% |
| `55429d3` after hardening | 70 | 456 | 9 | 0 | 98.1% |

First split the hardware setup and one capture cycle out of `main()`. Then test the behavior at boundaries. For example, a second detection at exactly 75% must not write a record. On a button press, verify that the camera, S3 object and database rows refer to the same frame. Also simulate errors. A failed upload must leave the local image intact, and a processing error must release the camera request.

All nine survivors remained in the score. Manual review found no observable difference under the current contracts.

| Location | Count | Why the change appears equivalent |
|---|---:|---|
| `process_detection` upload calls | 4 | If the object name is absent or `None`, the helper uses the basename of the saved path. That is already the object name. |
| `process_detection` fallback | 1 | Both `None` and an empty list take the branch that preserves the previous label. |
| `register_button` | 2 | The handler uses the edge level and ignores the GPIO number and tick. |
| `load_model` | 1 | Opening the labels file without a mode defaults to reading text. |
| `TimestampedStream.write` | 1 | The private flag is only tested for truth. Both `None` and `False` keep subsequent fragments on the same line. |

Revisit these decisions when the helper contracts change. Keep a record of the input and expected effect for any new gap. To reproduce the detector check locally, run `uv run --locked python -m agentic_testing --no-llm`. The camera, GPIO and AWS calls are mocked.

## Other languages

The method carries over: three-way triage, the gates, questions for mutants that are better than the code, and diff-scoped runs. The implementation relies on Python ASTs, pytest and mutmut. Port the source mapping, insertion, lint, test execution and reporting adapters to the target language. Possible runners include the following.

| Language | Mutation tool |
|---|---|
| JavaScript / TypeScript, C#, Scala | Stryker |
| Java / Kotlin (JVM) | PIT (pitest) |
| Rust | cargo-mutants |
| Go | gremlins, go-mutesting |
| PHP | Infection |
| C / C++ | Mull |

You need four things from the tool:

1. A list of open mutants with diffs.
2. A way to rerun one mutant.
3. Where each mutant is in the source.
4. Mutants that live outside your real source files, or a backup you can always restore.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| "Model ... cannot be used", or every triage call fails | Check the provider error, model access and available credit. To switch models, set `AGENTIC_TRIAGE_MODEL` and `AGENTIC_GENERATE_MODEL`. |
| `RateLimitError ... no credits remaining` | The API account is out of credit. |
| "The test suite fails before any change" | Fix the suite first. mutmut also refuses to run on a failing suite. |
| mutmut: "forced fail check" or "clean run" errors | The tests fail inside `mutants/`, usually because of a file mutmut didn't copy. Add it to `also_copy`. |
| Every mutant reported as a segfault on macOS | A fork-safety problem in a test dependency. Set `process_isolation = "forkserver"` in `[tool.mutmut]`. |
| Generated tests keep failing at `suite` | The test leaks state, such as patched modules or changed globals. Add a hint about how the existing tests clean up. |
| Generated tests keep failing at `mutant` | The triage's distinguishing input is wrong, or the mutant is equivalent. Look at the attempts in `events.jsonl`. |
| Diff mode finds no mutants | `guess_module` maps `src/pkg/mod.py` to `pkg.mod`. If mutmut names modules differently in your layout, run without `--diff-base` and use `--only`. |

## Why triage comes before test generation

An earlier cat_finder run proposed asserting that empty camera output raises `IndexError`. The mutant preserved the previous detections. A test for the crash would have prevented that potential fix. Treat cases like this as questions for a maintainer. Only encode the behavior once the contract is clear.

The approach draws on [mutation-guided test generation at Meta](https://arxiv.org/abs/2501.12862) and [just-in-time catching tests](https://arxiv.org/abs/2601.22832). Check the [mutmut release history](https://github.com/boxed/mutmut/blob/main/HISTORY.rst) and rerun the framework integration suite before updating the pin.
