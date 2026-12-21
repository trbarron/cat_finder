# Mutation testing for Cat Finder

This repository pins [Mutation Agent](https://github.com/trbarron/mutation-agent/blob/ebfbfe53f0a99f51d6aa790b31b1332433893c2d/README.md) as a development dependency in `pyproject.toml` and `uv.lock`. The Raspberry Pi runtime does not use it. Keep the [hardware and AWS hints](hints/cat_finder.md) here. Make framework changes in [mutation-agent](https://github.com/trbarron/mutation-agent) and upgrade the Git revision after review.

## Run from the repository root

```bash
uv sync --locked
uv run --locked pytest -q
uv run --locked mutation-agent --no-llm
uv run --locked mutation-agent --no-llm --diff-base origin/main
uv run --locked mutation-agent stats
```

The full check measures the detector. The diff check selects changed functions relative to the merge base. Fetch the base first. Changes confined to tests or module constants need the full check. Reports are under `.mutation_agent_cache/runs/`. Existing `python -m agentic_testing` commands forward to the installed CLI.

## Optional test generation

Use a disposable environment with restricted access to credentials, hardware, files and the network. Generated tests run before approval. Source excerpts, tests and failure output go to the selected provider. Sign in to Codex using ChatGPT and start with a small batch.

```bash
codex login status
uv run --locked mutation-agent --dry-run --limit 5
uv run --locked mutation-agent --limit 5
```

Codex uses your plan allowance. The CLI stops if access fails. The API provider requires a separate optional dependency and explicit selection. Review generated tests before committing and rerun the offline checks.

See the [detector experiment](PLAYBOOK.md), [CLI reference](https://github.com/trbarron/mutation-agent/blob/ebfbfe53f0a99f51d6aa790b31b1332433893c2d/docs/REFERENCE.md) and [adoption guide for other Python projects](https://github.com/trbarron/mutation-agent/blob/ebfbfe53f0a99f51d6aa790b31b1332433893c2d/docs/PLAYBOOK.md).
