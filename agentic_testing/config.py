"""Settings for one repository, read from ``[tool.agentic_testing]`` in pyproject.toml.

Every repo-specific fact the loop needs lives here or in the hints file, so the
package itself can be copied into another repository unchanged.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

# A small, cheap model is enough for both steps on most repos. Override per repo
# in pyproject.toml or per run with AGENTIC_TRIAGE_MODEL / AGENTIC_GENERATE_MODEL.
DEFAULT_MODEL = "gpt-5.4-mini"


@dataclass
class Config:
    root: Path
    source_paths: list[str]
    test_file: str
    base_branch: str = "main"
    hints_file: str | None = None
    triage_model: str = DEFAULT_MODEL
    generate_model: str = DEFAULT_MODEL
    # How many times the generator may call try_test for one mutant.
    max_attempts: int = 5
    # Additional passes required after the first pass on the original code.
    flaky_runs: int = 3
    # Longer generated tests are rejected: they are usually mocking the world.
    max_test_lines: int = 60
    # Parallel LLM calls during triage.
    triage_workers: int = 5
    pytest_timeout: int = 300
    pr_label: str = "agentic-test"
    issue_label: str = "agentic-bug-report"
    extra: dict = field(default_factory=dict)

    @property
    def cache_dir(self) -> Path:
        return self.root / ".agentic_testing_cache"

    @property
    def test_path(self) -> Path:
        return self.root / self.test_file

    def hints(self) -> str:
        if not self.hints_file:
            return ""
        path = self.root / self.hints_file
        return path.read_text() if path.exists() else ""


def find_root(start: Path | None = None) -> Path:
    """The nearest directory at or above ``start`` that holds a pyproject.toml."""
    here = (start or Path.cwd()).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "pyproject.toml").exists():
            return candidate
    raise SystemExit("No pyproject.toml found. Run from inside the repository you want to harden.")


def load_config(root: Path | None = None) -> Config:
    root = find_root(root)
    data = tomllib.loads((root / "pyproject.toml").read_text())
    tool = data.get("tool", {})
    section = dict(tool.get("agentic_testing", {}))
    mutmut = tool.get("mutmut", {})

    source_paths = section.pop("source_paths", None) or mutmut.get("source_paths") or mutmut.get("paths_to_mutate")
    if not source_paths:
        raise SystemExit("Set source_paths in [tool.agentic_testing] or [tool.mutmut] in pyproject.toml.")
    if isinstance(source_paths, str):
        source_paths = [source_paths]

    test_file = section.pop("test_file", None)
    if not test_file:
        raise SystemExit("Set test_file in [tool.agentic_testing]: the file new tests are added to.")

    known = {f for f in Config.__dataclass_fields__ if f not in {"root", "source_paths", "test_file", "extra"}}
    kwargs = {k: section.pop(k) for k in list(section) if k in known}

    # Environment variables win, so a run can switch models without editing the repo.
    kwargs["triage_model"] = os.getenv("AGENTIC_TRIAGE_MODEL") or kwargs.get("triage_model", DEFAULT_MODEL)
    kwargs["generate_model"] = os.getenv("AGENTIC_GENERATE_MODEL") or kwargs.get("generate_model", DEFAULT_MODEL)

    return Config(root=root, source_paths=list(source_paths), test_file=test_file, extra=section, **kwargs)


def subprocess_env() -> dict[str, str]:
    """Do not forward credentials used by the loop to pytest or mutmut."""
    env = os.environ.copy()
    for name in ("OPENAI_API_KEY", "GH_TOKEN", "GITHUB_TOKEN", "MUTANT_UNDER_TEST"):
        env.pop(name, None)
    return env
