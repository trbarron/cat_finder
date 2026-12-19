"""Sort open mutants into three outcomes: ignore, write_test, report_bug.

``report_bug`` is the outcome the first version lacked. When the mutant's
behavior is as good as or better than the original's (the original crashes,
ignores an error, mishandles an edge case), a test that kills the mutant would
lock the bug in. Those become a question for a person instead.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import threading
from dataclasses import asdict, dataclass, field

from . import source_context as sc
from .config import Config
from .llm import LLM, strict_schema
from .mutation import Mutant
from .runlog import RunLog

PROMPT_VERSION = "triage-v2.2"
VERDICTS = ("ignore", "write_test", "report_bug")

# Property order matters: strict structured output is generated in this order,
# so the model describes both behaviors and says which is better BEFORE it
# picks a verdict. consistent_verdict() then makes the verdict agree.
SCHEMA = strict_schema({
    "distinguishing_input": {
        "type": "string",
        "description": "An input or situation where the original and the mutant behave differently. Empty if none.",
    },
    "original_behavior": {"type": "string", "description": "What the original code does for that input."},
    "mutant_behavior": {"type": "string", "description": "What the mutant does for that input."},
    "better": {
        "type": "string",
        "enum": ["original", "mutant", "same"],
        "description": "original: the mutant breaks something. mutant: the mutant is safer or more correct, so "
        "the original is probably the bug. same: no observable difference, or only message text differs.",
    },
    "verdict": {"type": "string", "enum": list(VERDICTS)},
    "ignore_kind": {
        "type": "string",
        "enum": ["equivalent", "cosmetic", "not_worth_testing", "n/a"],
        "description": "Only for verdict=ignore; otherwise n/a.",
    },
    "reason": {"type": "string", "description": "One or two sentences."},
    "test_plan": {
        "type": "string",
        "description": "For write_test: which test class, inputs and assertion. Otherwise empty.",
    },
    "question": {
        "type": "string",
        "description": "For report_bug: one yes/no question for the developer. Otherwise empty.",
    },
})

SYSTEM = """You review mutation-testing results. A mutant is one small change to the code. \
"Survived" means the whole test suite still passed with the change applied; "no tests" means no \
test was associated with the changed function.

First describe an input where the two differ and what each does. Then say which behavior is \
better. Then choose the verdict, which must follow from "better":

better = original -> write_test, or ignore/not_worth_testing. The mutant is a real bug that a good \
test suite should catch: a wrong return value, a lost write, a skipped check, a crash the original \
avoids. Give a short test plan that uses an existing test class. This is the most common case.

better = mutant -> report_bug. ONLY when the mutant is safer or more correct than the original: the \
original crashes (IndexError, TypeError, KeyError...) on an input the mutant handles, or the original \
ignores an error or leaks a resource that the mutant handles. A test that kills such a mutant would \
lock the bug in, so a person is asked instead. Write the question as: "When <input>, <function> does \
<original>. The mutant does <mutant> instead. Is <original> intended?" Never use report_bug just to \
confirm that correct-looking code is intended.

better = same -> ignore: equivalent (no input can tell them apart) or cosmetic (only text a person \
reads changes).

not_worth_testing is for real but trivial differences no specification would pin down (a buffer \
size, a stream's buffering mode). Use it sparingly. "Hard to test" is not a reason to ignore: it \
is still write_test.

Judge behavior from the code, not from names or comments. Check Python semantics carefully: for \
example open(path, "R") raises ValueError, it is not the same as "r"."""


@dataclass
class TriageResult:
    mutant: Mutant
    verdict: str  # ignore | write_test | report_bug | untriaged | error
    source: str  # rule | llm | cache | none | error
    reason: str = ""
    ignore_kind: str = "n/a"
    better: str = ""
    distinguishing_input: str = ""
    original_behavior: str = ""
    mutant_behavior: str = ""
    test_plan: str = ""
    question: str = ""
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["mutant"] = self.mutant.to_dict()
        return d


def build_prompt(cfg: Config, mutant: Mutant, test_source: str) -> str:
    function = sc.function_context(cfg, mutant)
    examples = sc.extract_tests(test_source, mutant.covering_tests)
    header = sc.header_of_test_file(test_source)
    header_lines = header.splitlines()
    if len(header_lines) > 60:
        header = "\n".join(header_lines[:60] + ["# ... (truncated)"])
    parts = [
        f"Mutant: {mutant.name}",
        f"Status: {mutant.status}",
        f"Location: {mutant.source_file}:{mutant.line} in {mutant.qualname}",
        "",
        "Diff (line numbers count from the def line):",
        "```diff", mutant.diff, "```",
        "",
        f"Original {mutant.qualname} (real line numbers):",
        "```python", function, "```",
        "",
        f"Tests that run this code and still pass on the mutant ({len(mutant.covering_tests)} total):",
    ]
    parts += [f"```python\n{e}\n```" for e in examples] or ["(none)"]
    parts += ["", f"Top of {cfg.test_file} (imports and shared setup):", "```python", header, "```"]
    hints = cfg.hints()
    if hints:
        parts += ["", "Notes about this repository:", hints]
    return "\n".join(parts)


def _cache_key(cfg: Config, mutant: Mutant, prompt: str) -> str:
    h = hashlib.sha256()
    for part in (PROMPT_VERSION, cfg.triage_model, mutant.name, prompt):
        h.update(part.encode())
        h.update(b"\0")
    return h.hexdigest()


class TriageCache:
    def __init__(self, cfg: Config):
        self.path = cfg.cache_dir / "triage_cache.json"
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {}

    def get(self, key: str) -> dict | None:
        return self.data.get(key)

    def put(self, key: str, value: dict) -> None:
        self.data[key] = value

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=1))


def rule_triage(cfg: Config, mutant: Mutant) -> TriageResult | None:
    """Decide without an LLM when a simple rule can."""
    orig_fn, _ = sc.original_function(cfg, mutant)
    mut_fn = sc.mutant_function(cfg, mutant)
    if mut_fn is None:
        return None
    reason = sc.cosmetic_reason(orig_fn, mut_fn)
    if reason:
        kind = "equivalent" if reason.startswith("identical") else "cosmetic"
        return TriageResult(mutant, "ignore", "rule", reason=reason, ignore_kind=kind)
    return None


def consistent_verdict(answer: dict) -> tuple[str, str]:
    """``(verdict, ignore_kind)`` that agree with the model's own ``better`` field.

    Cheap models sometimes say the original is better and still pick report_bug
    (or the reverse). The behavior comparison is the more reliable signal.
    """
    verdict, kind, better = answer["verdict"], answer.get("ignore_kind", "n/a"), answer.get("better", "")
    if better == "original" and verdict == "report_bug":
        return "write_test", "n/a"
    if better == "mutant":
        return "report_bug", "n/a"
    if better == "same" and verdict != "ignore":
        return "ignore", "equivalent"
    if verdict == "ignore" and kind == "n/a":
        kind = "equivalent" if better == "same" else "not_worth_testing"
    return verdict, kind


def _from_answer(mutant: Mutant, answer: dict, source: str) -> TriageResult:
    fields = {k: answer.get(k, "") for k in SCHEMA["properties"] if k not in {"verdict", "ignore_kind"}}
    verdict, kind = consistent_verdict(answer)
    result = TriageResult(mutant, verdict, source, ignore_kind=kind, **fields)
    if verdict != answer["verdict"]:
        result.extra["model_verdict"] = answer["verdict"]
    return result


def triage_all(
    cfg: Config, llm: LLM | None, mutants: list[Mutant], log: RunLog, fresh: bool = False, use_llm: bool = True
) -> list[TriageResult]:
    """Rules first, then the cache, then the LLM. With ``use_llm=False`` (CI without
    an API key) whatever the rules cannot decide is returned as ``untriaged``."""
    test_source = cfg.test_path.read_text()
    cache = TriageCache(cfg) if use_llm else None
    results: dict[str, TriageResult] = {}
    pending = []

    for mutant in mutants:
        ruled = rule_triage(cfg, mutant)
        if ruled:
            results[mutant.name] = ruled
            log.event("triage", mutant=mutant.name, source="rule", verdict=ruled.verdict, reason=ruled.reason)
            continue
        if cache is None:
            results[mutant.name] = TriageResult(mutant, "untriaged", "none", reason="no LLM in this run")
            continue
        prompt = build_prompt(cfg, mutant, test_source)
        key = _cache_key(cfg, mutant, prompt)
        cached = None if fresh else cache.get(key)
        if cached:
            results[mutant.name] = _from_answer(mutant, cached, "cache")
            log.event("triage", mutant=mutant.name, source="cache", verdict=cached["verdict"])
        else:
            pending.append((mutant, prompt, key))

    if cache is None:
        return [results[m.name] for m in mutants]
    if pending and llm is None:
        raise SystemExit("Triage needs an LLM: set OPENAI_API_KEY, or pass --no-llm.")

    stopped = threading.Event()

    def ask(item):
        mutant, prompt, key = item
        if stopped.is_set():
            raise RuntimeError("Skipped after a provider authentication or quota error")
        log.event("triage_request", mutant=mutant.name, model=cfg.triage_model, prompt=prompt)
        try:
            answer = llm.structured(model=cfg.triage_model, system=SYSTEM, user=prompt, name="triage", schema=SCHEMA)
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            if status in {401, 403, 404} or (status == 429 and any(
                word in str(exc).lower() for word in ("credit", "insufficient_quota")
            )):
                stopped.set()
            raise
        return mutant, key, answer

    if pending:
        print(f"  Asking {cfg.triage_model} about {len(pending)} mutant(s), {cfg.triage_workers} at a time...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=cfg.triage_workers) as pool:
        futures = {pool.submit(ask, item): item[0] for item in pending}
        for future in concurrent.futures.as_completed(futures):
            mutant = futures[future]
            try:
                _, key, answer = future.result()
            except Exception as e:  # one bad call should not end the run
                results[mutant.name] = TriageResult(mutant, "error", "error", reason=f"{type(e).__name__}: {e}")
                log.event("triage_error", mutant=mutant.name, error=str(e))
                continue
            cache.put(key, answer)
            results[mutant.name] = _from_answer(mutant, answer, "llm")
            log.event("triage", mutant=mutant.name, source="llm", **answer)

    cache.save()
    errors = [r for r in results.values() if r.verdict == "error"]
    if pending and len(errors) == len(pending):
        cause = next((e.reason for e in errors if "Skipped after" not in e.reason), errors[0].reason)
        raise SystemExit(f"Every triage call failed. First error: {cause}")
    return [results[m.name] for m in mutants]
