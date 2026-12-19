"""The whole loop: mutate, triage, write tests, report.

    mutmut run  ->  open mutants  ->  rule + LLM triage  ->  for each write_test:
        re-check (an earlier test may already kill it)  ->  tool loop  ->  gates
    ->  bug questions, PRs, issues, score history
"""

from __future__ import annotations

import fnmatch
from dataclasses import dataclass

from . import github, mutation, reporting, verify
from . import source_context as sc
from .config import Config
from .generator import Approver, Outcome, generate
from .llm import LLM
from .mutation import Mutant
from .runlog import RunLog
from .triage import TriageResult, triage_all


@dataclass
class Options:
    diff_base: str | None = None  # only mutate functions changed since this ref
    skip_mutation: bool = False
    dry_run: bool = False  # triage only: no test generation, no file changes
    limit: int | None = None
    only: str | None = None  # glob on mutant names
    fresh_triage: bool = False
    pr: str = "none"  # none | each | batch
    keep_tests: bool = False  # with --pr, also keep accepted tests in this checkout
    file_issues: bool = False
    comment_pr: str | None = None
    final_score: bool = True
    max_children: int | None = None
    use_llm: bool = True  # False: rules only, report the rest as untriaged


def _section(title: str) -> None:
    print(f"\n== {title} " + "=" * max(0, 70 - len(title)))


def collect_open_mutants(cfg: Config, opts: Options, changed: dict[str, set[str]] | None) -> list[Mutant]:
    statuses = mutation.results(cfg)
    covering = mutation.covering_tests(cfg)
    mutants = []
    for name, status in sorted(statuses.items()):
        if status not in mutation.OPEN_STATUSES:
            continue
        if opts.only and not fnmatch.fnmatchcase(name, opts.only):
            continue
        m = mutation.parse_name(name, status)
        m.source_file = mutation.module_to_path(cfg, m.module)
        if changed is not None and m.qualname not in changed.get(m.source_file, set()):
            continue
        m.covering_tests = covering.get(m.mangled_function, [])
        mutants.append(m)
    if opts.limit:
        mutants = mutants[: opts.limit]
    for m in mutants:
        sc.enrich(cfg, m, with_tests=False)
    return mutants


def run(cfg: Config, opts: Options, llm: LLM | None, approve: Approver | None = None) -> dict:
    log = RunLog(cfg.cache_dir)
    mode = "diff" if opts.diff_base else "full"
    print(f"Run {log.run_id} ({mode}). Logs: {log.dir}")

    _section("Check: the test file passes on the current code")
    ok, out = verify.run_pytest(cfg, cfg.test_file)
    if not ok:
        print(verify.trim(out, 2000))
        raise SystemExit("The test suite fails before any change. Fix it first.")
    print("OK")

    def empty_diff(message: str) -> dict:
        print(message)
        body = f"### Mutation testing of this change\n\n{message}\n"
        log.write("comment.md", body)
        if opts.comment_pr:
            github.comment_on_pr(cfg, opts.comment_pr, body)
        return {"run_id": log.run_id, "counts": {}, "dir": str(log.dir)}

    changed = None
    patterns: list[str] = []
    if opts.diff_base:
        changed = sc.changed_functions(cfg, opts.diff_base)
        patterns = [mutation.function_pattern(sc.guess_module(f), q) for f, qs in changed.items() for q in sorted(qs)]
        print(f"Changed since {opts.diff_base}: " + (", ".join(f"{f}:{q}" for f, qs in changed.items() for q in sorted(qs)) or "nothing"))
        if not patterns:
            return empty_diff("No configured functions changed.")

    before = None
    if not opts.skip_mutation:
        _section("Mutation: mutmut run" + (f" ({len(patterns)} function(s))" if patterns else ""))
        try:
            mutation.run(cfg, patterns or None, max_children=opts.max_children, log_path=log.mutmut_log)
        except mutation.NoMatchingMutants:
            return empty_diff("No mutants matched the changed functions. Check exclusions and module paths.")
    if mode == "full":
        before = mutation.cicd_stats(cfg)
        score = reporting.mutation_score(before)
        label = "n/a" if score is None else f"{score:.1%}"
        print(f"Score: {label} — {before['killed']} killed, "
              f"{before['survived']} survived, {before['no_tests']} with no tests, of {before['total']}")

    mutants = collect_open_mutants(cfg, opts, changed)
    _section(f"Triage: {len(mutants)} open mutant(s)")
    triaged = triage_all(cfg, llm, mutants, log, fresh=opts.fresh_triage, use_llm=opts.use_llm)
    for t in triaged:
        print(f"  {t.verdict:<10} [{t.source}] {t.mutant.name}: {t.reason[:110]}")
    log.write_json("triage.json", [t.to_dict() for t in triaged])

    outcomes: list[Outcome] = []
    already_killed = 0
    snapshot = cfg.test_path.read_bytes()
    queue = [t for t in triaged if t.verdict == "write_test"]

    if not opts.dry_run and opts.use_llm and queue:
        if llm is None:
            raise SystemExit("Test generation needs an LLM: set OPENAI_API_KEY.")
        _section(f"Generate: {len(queue)} test(s) to write")
        last_error = None
        for i, t in enumerate(queue, 1):
            print(f"\n[{i}/{len(queue)}] {t.mutant.name} ({t.mutant.source_file}:{t.mutant.line})")
            if any(o.status == "accepted" for o in outcomes):
                try:
                    status = mutation.recheck(cfg, t.mutant.name, log_path=log.mutmut_log)
                except mutation.MutmutError as e:
                    status = f"unknown ({e})"
                if status in mutation.KILLED_STATUSES:
                    print("     already killed by a test written earlier in this run")
                    already_killed += 1
                    log.event("already_killed", mutant=t.mutant.name)
                    continue
            try:
                outcome = generate(cfg, llm, t, log, approve=approve)
            except Exception as e:  # keep going; the guard has restored the test file
                outcome = Outcome("error", t.mutant.name, reason=f"{type(e).__name__}: {e}")
                print(f"     error: {outcome.reason}")
            outcomes.append(outcome)
            if outcome.status == "error" and outcome.reason == last_error:
                # The same error twice in a row (no credit, bad key, model gone) will not fix itself.
                print("     The same error twice in a row: stopping test generation.")
                log.event("outcome", **outcome.to_dict())
                break
            last_error = outcome.reason if outcome.status == "error" else None
            log.event("outcome", **outcome.to_dict())
            print(f"     -> {outcome.status}" + (f": {outcome.reason}" if outcome.reason else ""))

    reports = reporting.bug_reports(triaged, outcomes)
    log.write("bug_reports.md", reporting.bug_reports_file(reports))
    log.write("accepted_tests.py", reporting.accepted_tests_file(outcomes))
    log.write_json("outcomes.json", [o.to_dict() for o in outcomes])

    accepted = [o for o in outcomes if o.status == "accepted"]
    after = None if accepted else before
    if mode == "full" and opts.final_score and accepted:
        # Measured before any PR step puts the test file back.
        _section("Final score")
        mutation.run(cfg, max_children=opts.max_children, log_path=log.mutmut_log)
        after = mutation.cicd_stats(cfg)

    by_name = {t.mutant.name: t for t in triaged}
    prs, issues = [], []
    if opts.pr != "none" and accepted:
        _section(f"Pull requests ({opts.pr})")
        prs = github.open_test_prs(cfg, outcomes, by_name, opts.pr, log.run_id)
        published = {m for pr in prs if pr.get("url") for m in pr["mutants"]}
        if not opts.keep_tests and all(o.mutant in published for o in accepted):
            cfg.test_path.write_bytes(snapshot)
        elif any(o.mutant not in published for o in accepted):
            print(f"Some PRs failed. All accepted tests remain in {cfg.test_file}.")
    if opts.file_issues and reports:
        _section("Issues")
        issues = github.file_issues(cfg, reports)
    body = reporting.diff_comment(cfg, opts.diff_base, triaged, outcomes, reports, prs)
    log.write("comment.md", body)

    usage = llm.usage.to_dict() if llm is not None and hasattr(llm, "usage") else {}
    c = reporting.counts(triaged, outcomes, already_killed)
    summary = reporting.summary_text(log.run_id, mode, before, after, c, usage)
    log.write("summary.txt", summary + "\n")
    reporting.append_history(cfg, reporting.history_record(cfg, log.run_id, mode, before, after, c, usage, prs, issues))
    _section("Summary")
    print(summary)
    print(f"\nPossible bugs: {log.dir / 'bug_reports.md'}")
    if accepted and opts.pr == "none":
        print(f"{len(accepted)} new test(s) are in {cfg.test_file}. Review them with git diff.")
    if opts.comment_pr:
        url = github.comment_on_pr(cfg, opts.comment_pr, body)
        print(f"Commented on PR {opts.comment_pr}: {url}")
    if any(r.get("error") for r in prs + issues):
        raise github.GitHubError(f"Some GitHub requests failed. See {log.dir} and the run history.")
    return {"run_id": log.run_id, "counts": c, "prs": prs, "issues": issues, "dir": str(log.dir)}
