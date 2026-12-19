"""Run a candidate test against the original code and the mutant.

The test file is the only file this module writes. Every change is undone by
``FileGuard`` unless the caller accepts it, including on Ctrl-C.
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from . import lint, mutation
from .config import Config
from .mutation import Mutant
from .edit import EditError, insert_test

_MAX_OUTPUT = 4000


def run_pytest(cfg: Config, *targets: str, root: Path | None = None) -> tuple[bool, str]:
    root = root or cfg.root
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--tb=short", *targets],
            cwd=root, capture_output=True, text=True, timeout=cfg.pytest_timeout,
        )
    except subprocess.TimeoutExpired:
        return False, f"pytest timed out after {cfg.pytest_timeout}s"
    return proc.returncode == 0, proc.stdout + proc.stderr


def trim(output: str, limit: int = _MAX_OUTPUT) -> str:
    """Keep the end of pytest output, where the failure summary is."""
    return output if len(output) <= limit else "...\n" + output[-limit:]


class FileGuard:
    """Snapshot the test file and put it back on exit unless ``accept()`` was called."""

    def __init__(self, path: Path):
        self.path = path
        self.original = path.read_text()
        self.accepted = False

    def write(self, text: str) -> None:
        self.path.write_text(text)

    def accept(self) -> None:
        self.accepted = True

    def restore(self) -> None:
        self.path.write_text(self.original)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if not self.accepted:
            self.restore()
        return False


@dataclass
class Verdict:
    accepted: bool
    stage: str  # lint, insert, original, mutant, flaky, suite, accepted
    message: str
    node_id: str = ""
    checks: list[str] = field(default_factory=list)

    def feedback(self) -> str:
        """What the LLM sees after a try."""
        done = "".join(f"\n  PASSED: {c}" for c in self.checks)
        return f"RESULT: {'ACCEPTED' if self.accepted else 'REJECTED at ' + self.stage}{done}\n{self.message}"


def check_candidate(
    cfg: Config, mutant: Mutant, class_name: str | None, test_code: str, guard: FileGuard, log_path: Path | None = None
) -> Verdict:
    """Apply every gate to one candidate test. On success the test stays in the file.

    Gates, cheapest first:
      1. static lint (lint.py)
      2. inserts cleanly into the test file
      3. passes on the original code
      4. fails on the mutant (mutmut reports it killed)
      5. passes ``cfg.flaky_runs`` more times on the original
      6. the whole test file still passes
    """
    problems = lint.lint_test(test_code, mutant.function, mutant.class_name, cfg.max_test_lines)
    if problems:
        return Verdict(False, "lint", "Fix these problems:\n- " + "\n- ".join(problems))

    try:
        new_source, suffix = insert_test(guard.original, test_code, class_name or None)
    except EditError as e:
        return Verdict(False, "insert", str(e))
    node_id = f"{cfg.test_file}::{suffix}"
    guard.write(new_source)
    checks = []

    try:
        ok, out = run_pytest(cfg, node_id)
        if not ok:
            return Verdict(False, "original", "The test FAILS on the original code. It must pass there.\n" + trim(out), node_id)
        checks.append("passes on the original code")

        status = mutation.recheck(cfg, mutant.name, log_path=log_path)
        if status not in mutation.KILLED_STATUSES:
            return Verdict(
                False, "mutant",
                f"The test also PASSES on the mutant (mutmut status: {status}). Pick an input where the original "
                "and the mutant give different results, and assert the original's result.",
                node_id, checks,
            )
        checks.append(f"fails on the mutant (mutmut: {status})")

        for i in range(cfg.flaky_runs):
            ok, out = run_pytest(cfg, node_id)
            if not ok:
                return Verdict(False, "flaky", f"The test failed on run {i + 2} of the original code: it is flaky.\n" + trim(out), node_id, checks)
        checks.append(f"passes {cfg.flaky_runs} more runs on the original (not flaky)")

        ok, out = run_pytest(cfg, cfg.test_file)
        if not ok:
            return Verdict(False, "suite", "The test file fails with this test added. It may leak state into other tests.\n" + trim(out), node_id, checks)
        checks.append("the whole test file passes")
    except mutation.MutmutError as e:
        return Verdict(False, "mutant", f"mutmut could not run the mutant: {e}", node_id, checks)

    guard.accept()
    return Verdict(True, "accepted", "The test kills the mutant and passes every check.", node_id, checks)
