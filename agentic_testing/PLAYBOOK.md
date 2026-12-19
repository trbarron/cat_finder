# Playbook: harden a repository with mutation testing

This playbook takes a repository from "has some tests" to "the tests catch the bugs that matter". You can repeat it on any Python repo. The method also works in other languages (see step 10).

The idea in one paragraph: mutation testing makes small changes to your code and reruns the tests. Each change that the tests don't notice ("an open mutant") shows a gap. Some gaps don't matter. Some need a test. A few mean the *code* is wrong, because the change is an improvement. The steps below find the gaps, sort them into those three groups, write the tests with an LLM under strict checks, and turn the third group into questions for a person.

Plan on about an hour for a small repo the first time. Most of that is reading results.

---

## Step 0. Check that the repo is ready

Check each item:

- [ ] The test suite passes, every time. Fix flaky tests first: mutation testing runs the suite hundreds of times and amplifies flakiness.
- [ ] The tests run in seconds to a few minutes. For each mutant, mutmut runs only the tests that call the mutated function, but a 30-minute suite is still slow. Split off slow integration tests with a pytest marker and leave them out of the mutation run.
- [ ] The code you want to harden is in functions or methods. mutmut 3 does not mutate module-level code.
- [ ] Python 3.11 or later is available for the tooling (cat_finder uses 3.12). Your app can target an older version: only the test environment needs it.
- [ ] You have `uv`, `git` and, for PRs and issues, `gh`.

## Step 1. Install

1. Copy the `agentic_testing/` folder into the root of the target repository. The `hints/` file is specific to cat_finder: remove it, or replace it in step 5.
2. Add the dependencies:

   ```bash
   uv add --group agentic "mutmut==3.10.0" openai python-dotenv
   uv add --group dev pytest   # if it is not there yet
   ```

   Pin mutmut. Its result format and options have changed between versions.
3. Add the configuration to `pyproject.toml`:

   ```toml
   [tool.mutmut]
   source_paths = ["src/mypkg"]                          # what to mutate
   pytest_add_cli_args_test_selection = ["tests/"]       # which tests to run
   # Lines that only produce output. Mutating them creates noise, not findings.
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
   ```

5. Confirm that the package's own tests pass in the new repo: `uv run pytest agentic_testing/tests`. They use a scripted fake LLM and need no API key.

## Step 2. Measure the baseline

```bash
uv run mutmut run
uv run mutmut export-cicd-stats && cat mutants/mutmut-cicd-stats.json
```

Write down the score: killed ÷ total.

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

The built-in rule triage already ignores mutants that change only message or docstring text. That covers print, logging, warnings, `sys.exit` and `raise` messages.

## Step 4. Decide the model and the budget

The defaults are cheap, small models for both steps. In a first run on cat_finder, the small model sometimes chose a verdict that contradicted its own analysis. The schema now asks which behavior is *better* before it asks for the verdict, and the code makes the verdict agree. If you still see wrong `ignore` verdicts on real bugs, set `triage_model` to a stronger model. Triage is the cheaper step to upgrade.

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

- **On every PR:** copy `.github/workflows/tests.yml`. It runs the suite, then mutates *only the functions the PR changed* and comments with the mutants that still get through. With `--no-llm`, the CI step needs no API key. If you add an `OPENAI_API_KEY` secret and drop `--no-llm`, the comment also includes triage and the "is this intended?" questions.
- **Now and then (weekly, or before a release):** do a full run with `--auto --pr batch`. Then run `uv run python -m agentic_testing stats` to see the score trend and the PR acceptance rate.
- **Score goal:** don't aim for 100%. Aim for no open `write_test` mutants in code that matters, and no unanswered questions.

## Other languages

The method carries over: three-way triage, the gates, questions for mutants that are better than the code, and diff-scoped runs. The tool wrapper (`mutation.py`) doesn't. Replace mutmut with the mutation tool for your language and keep the rest of the design:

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
| "Model ... cannot be used", or every triage call fails | The model is retired or misspelled. Set `AGENTIC_TRIAGE_MODEL` and `AGENTIC_GENERATE_MODEL`. |
| `RateLimitError ... no credits remaining` | The API account is out of credit. |
| "The test suite fails before any change" | Fix the suite first. mutmut also refuses to run on a failing suite. |
| mutmut: "forced fail check" or "clean run" errors | The tests fail inside `mutants/`, usually because of a file mutmut didn't copy. Add it to `also_copy`. |
| Every mutant reported as a segfault on macOS | A fork-safety problem in a test dependency. Set `process_isolation = "forkserver"` in `[tool.mutmut]`. |
| Generated tests keep failing at `suite` | The test leaks state, such as patched modules or changed globals. Add a hint about how the existing tests clean up. |
| Generated tests keep failing at `mutant` | The triage's distinguishing input is wrong, or the mutant is equivalent. Look at the attempts in `events.jsonl`. |
| Diff mode finds no mutants | `guess_module` maps `src/pkg/mod.py` to `pkg.mod`. If mutmut names modules differently in your layout, run without `--diff-base` and use `--only`. |

## Why it is built this way

- **Three outcomes, not two.** The first version only asked "test or skip". In its last run it "killed" a mutant by asserting that the original code raises `IndexError` on empty camera output. The mutant was the better behavior, so that test would have locked a crash in.
- **Gates, not trust.** A test counts only if it passes on the original, fails on the mutant, passes again (it isn't flaky), keeps the suite green and passes lint. Meta's ACH used the same kind of assured filtering.
- **The test runner is the oracle, inside the conversation.** The model calls `try_test` and reads the real pytest output. Separate one-shot "fixer" prompts lost that context.
- **Context comes from the code.** Function source, real line numbers, covering tests and fixtures are all read with `ast` at run time. The first version hard-coded function signatures into its prompts, and they went out of date within months.
- **Never write the source, and always restore the test file.** mutmut 3 keeps mutants out of your files. Every test-file change is snapshotted and restored unless a test is accepted.
- **Ask people questions, not for code review.** For findings that may be bugs, Meta's JiT catching work found that engineers answer a one-line "is this intended?" faster than they read test code.

Sources: [Mutation-Guided LLM-based Test Generation at Meta (ACH)](https://arxiv.org/abs/2501.12862), [Just-in-Time Catching Test Generation at Meta](https://arxiv.org/abs/2601.22832), [mutmut changelog](https://github.com/boxed/mutmut/blob/main/HISTORY.rst).
