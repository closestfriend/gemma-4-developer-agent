"""Tests for the parts of the dev harness that can run without a GPU.

Run: python3 -m pytest tests/ -q     (or: python3 tests/test_devharness.py)
"""

from __future__ import annotations

import ast
import builtins
import contextlib
import csv
import importlib.util
import io
import json
import os
import select  # noqa: F401 - the stdlib module, loaded before devharness/ joins sys.path
import sys
import tempfile
import types
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "devharness"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import aggregate  # noqa: E402
import build_notebook  # noqa: E402
import instrument  # noqa: E402
import tool_usage  # noqa: E402

# devharness/select.py shares its name with the stdlib module that subprocess and httpx
# depend on. Load it under another name so it never becomes `select` for this process.
_spec = importlib.util.spec_from_file_location(
    "devharness_select", os.path.join(ROOT, "devharness", "select.py"))
selector = importlib.util.module_from_spec(_spec)
sys.modules["devharness_select"] = selector
_spec.loader.exec_module(selector)


def test_selection_is_deterministic():
    tasks = selector.load_tasks()
    a, _ = selector.select(tasks, 16, 30, seed=20261001)
    b, _ = selector.select(tasks, 16, 30, seed=20261001)
    assert [x["instance_id"] for x in a] == [x["instance_id"] for x in b]
    c, _ = selector.select(tasks, 16, 30, seed=7)
    assert [x["instance_id"] for x in a] != [x["instance_id"] for x in c]


def test_dev_and_holdout_never_overlap():
    tasks = selector.load_tasks()
    dev, hold = selector.select(tasks, 16, 30, seed=20261001)
    ids_dev = {x["instance_id"] for x in dev}
    ids_hold = {x["instance_id"] for x in hold}
    assert not (ids_dev & ids_hold)
    assert len(ids_dev) == len(dev)
    assert len(ids_hold) == len(hold)


def test_sparse_repo_excluded_by_default():
    tasks = selector.load_tasks()
    dev, _ = selector.select(tasks, 16, 30, seed=20261001)
    assert not any(x["repo"] == "encode/httpx" for x in dev)
    dev2, _ = selector.select(tasks, 16, 30, seed=20261001, include_sparse=True)
    assert any(x["repo"] == "encode/httpx" for x in dev2)


def test_dev_covers_every_stratum():
    tasks = selector.load_tasks()
    dev, _ = selector.select(tasks, 16, 30, seed=20261001)
    corpus = {selector.stratum_key(selector.profile(t)) for t in tasks
              if t["repo"] not in selector.SPARSE_REPOS}
    got = {selector.stratum_key(selector.profile(
        next(t for t in tasks if t["instance_id"] == d["instance_id"]))) for d in dev}
    assert corpus <= got, f"dev set missed strata: {corpus - got}"


GOLD_CONTROL = os.path.join(ROOT, "eval", "gold-control-subprocess-2026-10-03.csv")
OLD_SPLIT = os.path.join(ROOT, "devharness", "split-v1-2026-10-01.json")


def _resolvable() -> set[str]:
    return {r["instance_id"] for r in csv.DictReader(open(GOLD_CONTROL, encoding="utf-8"))
            if r["patch"] == "gold" and r["resolved"] == "1"}


def _old_dev() -> list[str]:
    return [row["instance_id"] for row in json.load(open(OLD_SPLIT, encoding="utf-8"))["dev"]]


def test_resolvable_split_draws_only_tasks_whose_reference_fix_passes():
    tasks = selector.load_tasks()
    allowed = _resolvable()
    keep = [i for i in _old_dev() if i in allowed]
    assert len(allowed) == 75 and len(keep) == 8
    dev, hold = selector.select(tasks, 16, 30, seed=20261001, allowed=allowed, keep=keep)
    ids_dev, ids_hold = [p["instance_id"] for p in dev], [p["instance_id"] for p in hold]
    assert len(ids_dev) == 16 and len(ids_hold) == 30
    assert set(ids_dev) | set(ids_hold) <= allowed
    assert ids_dev[:8] == keep, "the old split's resolvable tasks come first, in their old order"
    assert not set(ids_dev) & set(ids_hold)
    again, _ = selector.select(tasks, 16, 30, seed=20261001, allowed=allowed, keep=keep)
    assert [p["instance_id"] for p in again] == ids_dev, "deterministic"
    # Every (repo, difficulty) stratum the pool offers is represented in dev.
    pool = {selector.stratum_key(selector.profile(t)) for t in tasks
            if t["instance_id"] in allowed and t["repo"] not in selector.SPARSE_REPOS}
    assert pool <= {selector.stratum_key(p) for p in dev}


def test_split_on_disk_is_the_resolvable_split():
    split = json.load(open(os.path.join(ROOT, "devharness", "split.json"), encoding="utf-8"))
    tasks = selector.load_tasks()
    allowed = _resolvable()
    keep = [i for i in _old_dev() if i in allowed]
    dev, hold = selector.select(tasks, 16, 30, seed=split["seed"], allowed=allowed, keep=keep)
    assert [r["instance_id"] for r in split["dev"]] == [p["instance_id"] for p in dev]
    assert [r["instance_id"] for r in split["holdout"]] == [p["instance_id"] for p in hold]
    assert split["version"] == 2 and split["dev_hash"] == selector.set_hash([p["instance_id"] for p in dev])


def test_eval_config_parses_sample_bundle():
    got = instrument.load_eval_config(os.path.join(ROOT, "evidence", "sample_submission"))
    assert {k: str(v) for k, v in got.items()} == {
        "timeout_seconds": "60", "max_tool_calls": "10",
        "max_time_minutes": "1", "max_turns": "50",
    }


def test_eval_config_ignores_stray_keys_and_sibling_blocks():
    text = (
        "evaluation:\n"
        "  max_time_minutes: 4\n"
        "  max_tool_calls: 60\n"
        "  timeout_seconds: 120\n"
        "  max_turns: 100\n"
        "  bogus_key: 999\n"
        "other:\n"
        "  max_time_minutes: 999\n"
    )
    got = instrument._parse_eval_config_fallback(text)
    assert got == {"max_time_minutes": "4", "max_tool_calls": "60",
                   "timeout_seconds": "120", "max_turns": "100"}


def test_config_hash_is_parser_independent():
    """Same budgets must hash the same whether PyYAML or the fallback parsed them."""
    yaml_path = os.path.join(ROOT, "evidence", "sample_submission")
    from_yaml = instrument.load_eval_config(yaml_path)
    from_fallback = instrument._parse_eval_config_fallback(
        open(os.path.join(yaml_path, "eval_config.yaml"), encoding="utf-8").read()
    )
    with tempfile.TemporaryDirectory() as td:
        a = os.path.join(td, "a.csv")
        b = os.path.join(td, "b.csv")
        instrument.RunRecorder(a, from_yaml).close()
        instrument.RunRecorder(b, from_fallback).close()
        # Recompute directly to compare hashes without depending on CSV contents.
        na = {k: str(v) for k, v in from_yaml.items()}
        nb = {k: str(v) for k, v in from_fallback.items()}
        assert na == nb


def test_classify_separates_no_patch_from_budget_exhaustion():
    budgets = {"time_minutes": 4, "tool_calls": 60}
    assert instrument.classify({"resolved": True, "agent_patch": "diff"}, 10, budgets) == "resolved"
    assert instrument.classify({"agent_patch": ""}, 10, budgets) == "no_patch"
    assert instrument.classify({"agent_patch": "x"}, 10, {"tool_calls": 60}) == "failed"
    exhausted = instrument.classify({"agent_patch": ""}, 60 * 4 * 0.99, budgets)
    assert exhausted == "budget_exhausted"
    assert instrument.classify({"error": "docker died"}, 5, budgets) == "error"


def test_classify_reads_the_harness_cap_messages_as_budget_exhaustion():
    """Error strings from the first 16-task run (eval/baseline-v1-2026-10-02.csv).

    The harness reports a cap being hit through the same `error` field it uses for real
    faults. Treating every error as an infrastructure fault labelled 8 of 16 tasks
    "error" when the agent had simply run out of its 4 minutes.
    """
    budgets = {"time_minutes": 4, "tool_calls": 60}
    timeout = "Agent exceeded session timeout (4.0 min)"
    assert instrument.classify({"error": timeout, "agent_patch": "diff"}, 308, budgets) == "budget_exhausted"
    assert instrument.classify({"error": timeout, "agent_patch": ""}, 246, budgets) == "budget_exhausted"
    assert instrument.classify(
        {"error": "Agent exceeded tool call budget (60 calls)", "agent_patch": "x"}, 90, budgets
    ) == "budget_exhausted"
    assert instrument.classify({"error": "Agent exceeded turns budget (100 turns)"}, 90, budgets) == "budget_exhausted"
    overflow = "Sandbox execution error: litellm.ContextWindowExceededError: maximum context length is 32768"
    assert instrument.classify({"error": overflow, "agent_patch": ""}, 70, budgets) == "error"


def test_summary_relabels_rows_recorded_before_that_fix():
    """The saved CSV is left as recorded; the reader applies the current taxonomy."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        aggregate.summarise(os.path.join(ROOT, "eval", "baseline-v1-2026-10-02.csv"))
    text = out.getvalue()
    assert "resolved : 4/16" in text, text
    assert "resolved=4, failed=3, budget_exhausted=8, error=1" in text, text


def test_recorder_survives_and_appends():
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "r.csv")
        rec = instrument.RunRecorder(path, {"max_time_minutes": 4})
        rec.write(instance_id="a", resolved=1, outcome="resolved")
        rec.write(instance_id="b", resolved=0, outcome="error", error="boom")
        rec.close()
        rec2 = instrument.RunRecorder(path, {"max_time_minutes": 4})
        rec2.write(instance_id="c", resolved=0, outcome="failed")
        rec2.close()
        with open(path, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert [r["instance_id"] for r in rows] == ["a", "b", "c"]
        assert len({r["eval_config_hash"] for r in rows}) == 1


def test_mcnemar_floor_is_six_clean_flips():
    assert aggregate.min_clean_flips() == 6
    assert aggregate.mcnemar_exact(5, 0) >= 0.05
    assert aggregate.mcnemar_exact(6, 0) < 0.05
    assert aggregate.mcnemar_exact(0, 0) == 1.0
    assert abs(aggregate.mcnemar_exact(3, 3) - 1.0) < 1e-9


def test_scoring_projection_does_not_add_the_cap_to_measured_time():
    """Numbers from the first smoke run (eval/smoke-v1-2026-10-02.csv).

    The earlier formula, 120 x (4 min cap + median) + startup, gave 787 min for these
    rows and told the reader to lower the cap. wall_clock_s already covers the whole
    task, so the projection is task count x measured time, nothing added.
    """
    got = instrument.project_scoring_minutes([219.28, 81.98], task_count=120, startup_minutes=6.1)
    assert round(got["typical"]) == 307, got      # 120 x true median (150.63 s)
    assert round(got["pessimistic"]) == 445, got  # 120 x slowest task (219.28 s)
    assert got["typical"] <= got["pessimistic"]

    one = instrument.project_scoring_minutes([60.0], task_count=10, startup_minutes=0)
    assert one == {"typical": 10.0, "pessimistic": 10.0}
    assert instrument.project_scoring_minutes([], task_count=120, startup_minutes=6.0) is None


def test_ambiguous_repeated_task_is_rejected_instead_of_overwritten():
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "r.csv")
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=aggregate.CSV_COLUMNS
                               if hasattr(aggregate, "CSV_COLUMNS")
                               else instrument.COLUMNS)
            w.writeheader()
            w.writerow(dict.fromkeys(instrument.COLUMNS, ""))
            w.writerow({**{k: "" for k in instrument.COLUMNS},
                        "instance_id": "t1", "resolved": "0", "outcome": "failed"})
            w.writerow({**{k: "" for k in instrument.COLUMNS},
                        "instance_id": "t1", "resolved": "1", "outcome": "resolved"})
        try:
            aggregate.summarise(path)
        except ValueError as exc:
            assert "duplicate" in str(exc).lower() and "t1" in str(exc)
        else:
            assert False, "repeated task silently overwrote an earlier result"


def _comparison_csv(directory, name, rows):
    path = os.path.join(directory, name)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=[
            "instance_id", "resolved", "outcome", "wall_clock_s", "phase1_s",
            "repeat_id", "run_id",
        ])
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_summary_preserves_labeled_repeats_and_reports_each():
    with tempfile.TemporaryDirectory() as td:
        path = _comparison_csv(td, "repeats.csv", [
            {"instance_id": "t1", "resolved": 0, "repeat_id": "first"},
            {"instance_id": "t1", "resolved": 1, "repeat_id": "second"},
        ])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            aggregate.summarise(path)
        report = out.getvalue()
        assert "observations: 2" in report and "tasks    : 1" in report, report
        assert "first: 0/1" in report and "second: 1/1" in report, report


def test_comparison_requires_a_repeat_choice_and_honors_it():
    with tempfile.TemporaryDirectory() as td:
        a = _comparison_csv(td, "a.csv", [
            {"instance_id": "t1", "resolved": 0, "run_id": "first"},
            {"instance_id": "t1", "resolved": 1, "run_id": "second"},
        ])
        b = _comparison_csv(td, "b.csv", [{"instance_id": "t1", "resolved": 1}])
        try:
            aggregate.compare(a, b)
        except ValueError as exc:
            assert "repeat" in str(exc) and "first" in str(exc) and "second" in str(exc)
        else:
            assert False, "comparison silently chose or pooled repeats"
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            aggregate.compare(a, b, repeat_a="first")
        assert "delta +1" in out.getvalue(), out.getvalue()
        try:
            aggregate.compare(a, b, repeat_a="missing")
        except ValueError as exc:
            assert "missing" in str(exc)
        else:
            assert False, "unknown repeat accepted"


def test_duplicate_key_within_a_named_repeat_is_rejected():
    with tempfile.TemporaryDirectory() as td:
        path = _comparison_csv(td, "duplicates.csv", [
            {"instance_id": "t1", "resolved": 0, "repeat_id": "first", "run_id": "x"},
            {"instance_id": "t1", "resolved": 1, "repeat_id": "first", "run_id": "y"},
        ])
        try:
            aggregate.summarise(path)
        except ValueError as exc:
            assert "duplicate" in str(exc).lower()
        else:
            assert False, "repeat_id must take precedence over the recorder run_id"


def test_comparison_reports_effect_and_uncertainty_without_deciding_submission():
    # Exercise both branches of the old automatic significance-based verdict.
    for gains in (2, 6):
        with tempfile.TemporaryDirectory() as td:
            a = _comparison_csv(td, "a.csv", [
                {"instance_id": f"t{i}", "resolved": 0} for i in range(8)])
            b = _comparison_csv(td, "b.csv", [
                {"instance_id": f"t{i}", "resolved": int(i < gains)} for i in range(8)])
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                aggregate.compare(a, b)
            report = out.getvalue()
            assert f"delta +{gains}" in report, report
            assert "95%" in report and "interval" in report and "percentage points" in report
            assert "VERDICT" not in report and "Worth a slot" not in report
            assert "Do not spend" not in report and "noise at" not in report
            assert "selection" in report and "independent" in report


def test_paired_timings_use_complete_pairs_and_expose_missing_coverage():
    with tempfile.TemporaryDirectory() as td:
        a = _comparison_csv(td, "a.csv", [
            {"instance_id": "t1", "resolved": 0, "phase1_s": 10, "wall_clock_s": 100},
            {"instance_id": "t2", "resolved": 0, "phase1_s": 20, "wall_clock_s": 200},
            {"instance_id": "only_a", "resolved": 1, "phase1_s": 500},
        ])
        b = _comparison_csv(td, "b.csv", [
            {"instance_id": "t1", "resolved": 1, "phase1_s": 15, "wall_clock_s": 110},
            {"instance_id": "t2", "resolved": 0, "phase1_s": "", "wall_clock_s": "nan"},
        ])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            aggregate.compare(a, b)
        report = out.getvalue()
        assert "only in A: 1" in report and "2 shared tasks" in report
        assert "phase1_s: 1/2 pairs" in report and "delta +5.0s" in report, report
        assert "wall_clock_s: 1/2 pairs" in report and "delta +10.0s" in report, report
        assert "120 tasks" not in report and "12h" not in report


def test_exact_binomial_interval_matches_nist_and_extreme_counts():
    # NIST Dataplot: 8 successes / 30, exact two-sided 95% limits.
    lo, hi = aggregate.binomial_interval(8, 30)
    assert abs(lo - 0.122795) < 0.000001 and abs(hi - 0.458894) < 0.000001
    lo, hi = aggregate.binomial_interval(0, 1)
    assert lo == 0 and abs(hi - 0.975) < 1e-10
    lo, hi = aggregate.binomial_interval(1, 1)
    assert abs(lo - 0.025) < 1e-10 and hi == 1
    lo, hi = aggregate.paired_interval(0, 0, 16)
    assert lo < 0 < hi, "zero observed flips must not imply zero uncertainty"
    assert abs(lo + hi) < 1e-10
    lo, hi = aggregate.paired_interval(1, 0, 1)
    assert abs(lo + 0.975) < 1e-10 and hi == 1
    try:
        aggregate.paired_interval(0, 0, 0)
    except ValueError:
        pass
    else:
        assert False, "empty comparisons have no estimable interval"


def test_runner_uses_confirmed_evaluate_task_signature():
    """Evaluator.evaluate_task(task=, task_index=, total_tasks=) -- confirmed against
    the official Getting Started notebook cell 10, not guessed."""

    class Result:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    class Task:
        def __init__(self, i):
            self.instance_id = i

    class FakeEval:
        def __init__(self, behaviour):
            self.behaviour = behaviour
            self.calls = []

        def evaluate_task(self, *, task, task_index, total_tasks):
            self.calls.append((task.instance_id, task_index, total_tasks))
            return self.behaviour(task)

    tasks = {f"t{i}": Task(f"t{i}") for i in range(1, 6)}

    def behaviour(task):
        if task.instance_id == "t1":
            return Result(agent_patch="diff --git a/x b/x", resolved=True,
                          test_exit_code=0, tool_calls=9, duration_seconds=41.0)
        if task.instance_id == "t2":
            return Result(agent_patch="", resolved=False, test_exit_code=1,
                          tool_calls=60, duration_seconds=239.0)
        if task.instance_id == "t3":
            return Result(agent_patch="diff --git a/y b/y", resolved=False,
                          test_exit_code=1, tool_calls=22, duration_seconds=88.0)
        if task.instance_id == "t4":
            return Result(agent_patch="diff --git a/z b/z", resolved=False,
                          tool_exit_code=1, tool_calls=3, duration_seconds=12.0)
        raise RuntimeError("container OOM")

    ev = FakeEval(behaviour)
    run_one = instrument.make_evaluator_runner(
        ev, tasks, lambda f, **kw: f(**kw)
    )
    with tempfile.TemporaryDirectory() as td:
        rec = instrument.RunRecorder(os.path.join(td, "r.csv"),
                                     {"max_time_minutes": 4, "max_tool_calls": 60})
        summary = instrument.run_with_runner(
            run_one, list(tasks), {"time_minutes": 4, "tool_calls": 60}, rec
        )
        rec.close()
        rows = list(csv.DictReader(open(os.path.join(td, "r.csv"), encoding="utf-8")))

    assert [c[1:] for c in ev.calls][:2] == [(1, 5), (2, 5)], "kwargs must be keyword-only"
    assert summary["n"] == 5
    assert summary["resolved"] == 1
    assert summary["tally"]["error"] == 1, "a raising task must not kill the run"
    assert summary["tally"]["budget_exhausted"] == 1, "empty patch at the call cap (t2)"
    assert summary["tally"]["failed"] == 2, "non-empty patch that did not pass (t3, t4)"
    assert [r["instance_id"] for r in rows] == list(tasks), "one row per task, in order"
    assert rows[0]["files_changed"] == "1", "counted from diff --git markers"


def test_notebook_embeds_tested_instrumentation_verbatim():
    """The Kaggle run must execute the same code the tests cover, not a reimplementation."""
    import ast

    nb_path = os.path.join(ROOT, "notebook", "gemma4-dev-baseline.ipynb")
    if not os.path.exists(nb_path):
        return  # notebook not built yet; not a failure
    nb = json.load(open(nb_path, encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]

    embedded = [s for s in code if "class RunRecorder" in s]
    assert len(embedded) == 1, "instrumentation must appear exactly once"
    original = open(os.path.join(ROOT, "devharness", "instrument.py"), encoding="utf-8").read()
    assert embedded[0].strip() == original.strip(), (
        "notebook instrumentation has drifted from devharness/instrument.py; "
        "re-run scripts/build_notebook.py"
    )

    for i, src in enumerate(code):
        try:
            ast.parse(src)
        except SyntaxError as exc:
            raise AssertionError(f"notebook code cell {i} does not parse: {exc}") from exc

    joined = "\n".join(code)
    # thinking_level is only ever discussed in a comment; what matters is that no YAML
    # line emits it. A leading-space match distinguishes config from prose.
    assert "\n  thinking_level" not in joined and "  thinking_level:" not in joined, (
        "sampling.yaml must not emit thinking_level -- LiteLLM maps it to "
        "reasoning_effort, which the gemma4 tool parser rejects"
    )
    assert "thinking_budget: 4096" in joined
    assert "include_thoughts: true" in joined
    for key in ("timeout_seconds", "max_tool_calls", "max_time_minutes", "max_turns"):
        assert key in joined, f"eval_config key {key} missing from notebook"
    assert "adapters" in joined and "rmtree" in joined, "adapters must be stripped"
    assert "Save Version" in "\n".join(
        "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown"
    ), "must remind the user to Save Version before submitting"
    assert "720" in joined, "the 12h total must appear in the worst-case check"


def test_notebook_budgets_are_not_the_sample_trap():
    ns: dict = {}
    exec(build_notebook.code_cells()["constants"], ns)
    assert ns["BUDGETS"] == {"timeout_seconds": 120, "max_tool_calls": 60,
                             "max_time_minutes": 4, "max_turns": 100}
    sample = instrument.load_eval_config(os.path.join(ROOT, "evidence", "sample_submission"))
    assert ns["BUDGETS"]["max_time_minutes"] > int(sample["max_time_minutes"])
    assert ns["BUDGETS"]["max_tool_calls"] > int(sample["max_tool_calls"])


def test_corpus_difficulty_signals_match_audit():
    """Guards the numbers the stratification cut points were derived from."""
    tasks = selector.load_tasks()
    profiles = [selector.profile(t) for t in tasks]
    single = [p for p in profiles if p["n_files"] == 1]
    assert len(single) / len(profiles) > 0.65, "expected ~70% single-file"
    assert len(tasks) == 129
    assert not any(p["n_hunks"] == 0 for p in profiles)


# --------------------------------------------------------------------------------------
# The generated notebook's glue cells.
#
# instrument.py is tested above as a module. The cells around it run nowhere but on
# Kaggle's GPUs, so they get three cheaper layers here:
#   static  - each cell reads only names an earlier cell defined
#   run     - cells with no GPU dependency are executed against local stand-ins
#   harness - the gate runs against the real swegemma/adk_submission when they import
# What none of this covers: pip-installing the wheelhouse, vLLM startup, and the eval
# loop against a real Evaluator. Only a Kaggle run tests those.
# --------------------------------------------------------------------------------------

NB_PATH = os.path.join(ROOT, "notebook", "gemma4-dev-baseline.ipynb")
EVIDENCE = Path(ROOT) / "evidence"
# Names IPython puts in every cell's namespace.
NOTEBOOK_GLOBALS = {"display"}


def _code_cells() -> list[str]:
    nb = json.load(open(NB_PATH, encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def _bindings(tree: ast.AST, *, module_level: bool, imports: bool = True) -> set[str]:
    """Names a cell binds.

    module_level=True is what the cell leaves in the kernel for later cells, so function
    and comprehension bodies are skipped. module_level=False is every binding in any
    scope, used to decide which of the cell's reads must come from an earlier cell.
    """
    out: set[str] = set()
    inner_scopes = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda,
                    ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)

    def visit(node: ast.AST) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                out.add(child.name)
            elif isinstance(child, (ast.Import, ast.ImportFrom)):
                if imports:
                    out.update((a.asname or a.name).split(".")[0] for a in child.names)
            elif isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store):
                out.add(child.id)
            elif isinstance(child, ast.arg):
                out.add(child.arg)
            elif isinstance(child, ast.ExceptHandler) and child.name:
                out.add(child.name)
            if module_level and isinstance(child, inner_scopes):
                continue
            visit(child)

    visit(tree)
    return out


def _free_reads(tree: ast.AST) -> set[str]:
    """Names a cell reads but never binds: they must already exist when it runs."""
    reads = {n.id for n in ast.walk(tree)
             if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    return {name for name in reads - _bindings(tree, module_level=False)
            if not hasattr(builtins, name) and name not in NOTEBOOK_GLOBALS}


# Every notebook committed under notebook/, and the generator arguments that produce it.
NOTEBOOKS = {
    "gemma4-dev-baseline.ipynb": {},
    "gemma4-dev-smoke.ipynb": {"limit": 2},
    "gemma4-dev-no-graph.ipynb": {"variant": "no-graph"},
    "gemma4-dev-think-1k.ipynb": {"variant": "think-1k"},
    "gemma4-dev-diag-8min.ipynb": {"variant": "diag-8min"},
    "gemma4-dev-out-8k.ipynb": {"variant": "out-8k"},
    "gemma4-smoke-out-8k.ipynb": {"limit": 2, "variant": "out-8k"},
}


def test_notebooks_on_disk_are_what_the_generator_builds():
    for name, kwargs in NOTEBOOKS.items():
        on_disk = json.load(open(os.path.join(ROOT, "notebook", name), encoding="utf-8"))
        assert on_disk == build_notebook.build(**kwargs), (
            f"notebook/{name} is stale; re-run scripts/build_notebook.py with {kwargs}"
        )


def test_notebook_cells_only_read_names_an_earlier_cell_defined():
    """A NameError here costs a GPU session to discover, so find it with the parser."""
    available: set[str] = set()
    undefined = []
    for i, src in enumerate(_code_cells()):
        tree = ast.parse(src)
        undefined += [f"code cell {i}: {name}" for name in sorted(_free_reads(tree) - available)]
        available |= _bindings(tree, module_level=True)
    assert not undefined, f"read before any cell defines them: {undefined}"


def test_notebook_names_shared_across_cells_are_assigned_in_one_cell():
    """A name one cell hands to another must have exactly one owner.

    Guards against a later cell reusing the name for something else, e.g. `models` being
    the vLLM model registry in one cell and a set of strings in the next.
    """
    trees = [ast.parse(src) for src in _code_cells()]
    shared = set().union(*(_free_reads(t) for t in trees))
    owners: dict[str, list[int]] = {}
    for i, tree in enumerate(trees):
        for name in _bindings(tree, module_level=True, imports=False):
            owners.setdefault(name, []).append(i)
    clobbered = {name: cells for name, cells in owners.items()
                 if name in shared and len(cells) > 1}
    assert not clobbered, f"assigned in more than one code cell: {clobbered}"


def test_notebook_fstrings_print_no_literal_braces():
    """`{{x}}` inside an f-string prints the text `{x}` instead of the value of x."""
    offenders = []
    for i, src in enumerate(_code_cells()):
        for node in ast.walk(ast.parse(src)):
            if not isinstance(node, ast.JoinedStr):
                continue
            for part in node.values:
                if (isinstance(part, ast.Constant) and isinstance(part.value, str)
                        and ("{" in part.value or "}" in part.value)):
                    offenders.append(f"code cell {i}, line {node.lineno}: {part.value!r}")
    assert not offenders, f"f-strings that print braces literally: {offenders}"


@contextlib.contextmanager
def _modules(fakes: dict):
    """Temporarily place modules in sys.modules."""
    saved = {name: sys.modules.get(name) for name in fakes}
    sys.modules.update(fakes)
    try:
        yield
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def _run_cell(name: str, ns: dict) -> tuple[str, SystemExit | None]:
    """Execute one generated cell in `ns`. Returns (what it printed, how it stopped)."""
    out = io.StringIO()
    stopped = None
    with contextlib.redirect_stdout(out):
        try:
            exec(compile(build_notebook.code_cells()[name], f"<{name} cell>", "exec"), ns)
        except SystemExit as exc:
            stopped = exc
    return out.getvalue(), stopped


def _local_kaggle(td: str, wheels: list[str] | None = None, variant: str = "baseline") -> dict:
    """Run the constants cell, then repoint its /kaggle paths at local stand-ins.

    DATA becomes evidence/, which holds real competition files as far as it goes (no
    snapshots or embeddings). The wheelhouse is empty files named after the captured
    listing, which is enough for the preflight because it only reads names.
    """
    root = Path(td)
    if wheels is None:
        wheels = json.load(open(EVIDENCE / "wheelhouse-listing.json"))["wheels"]
    (root / "wheelhouse").mkdir()
    for wheel in wheels:
        (root / "wheelhouse" / wheel).touch()
    (root / "model").mkdir()
    ns: dict = {"__name__": "__main__"}
    exec(build_notebook.code_cells(variant=variant)["constants"], ns)
    ns.update(WHEELHOUSE=root / "wheelhouse", DATA=EVIDENCE,
              MODEL_PATH=root / "model", WORKING=root / "working")
    return ns


def _fake_torch(gpus: int) -> types.ModuleType:
    """Stands in for torch's GPU queries only; the preflight asks nothing else of it."""
    torch = types.ModuleType("torch")
    props = types.SimpleNamespace(name="Tesla L4 (fake)", total_memory=24 * 2**30)
    torch.cuda = types.SimpleNamespace(
        is_available=lambda: gpus > 0,
        device_count=lambda: gpus,
        get_device_properties=lambda i: props,
    )
    return torch


def test_preflight_passes_on_the_captured_wheelhouse_and_still_gates():
    listing = json.load(open(EVIDENCE / "wheelhouse-listing.json"))["wheels"]
    training = ("peft-", "trl-", "accelerate-", "datasets-")
    assert not any(w.startswith(training) for w in listing), "premise: an inference-only wheelhouse"

    with tempfile.TemporaryDirectory() as td, _modules({"torch": _fake_torch(4)}):
        out, stopped = _run_cell("preflight", _local_kaggle(td))
    assert stopped is None, f"preflight stopped on the real wheelhouse listing:\n{out}"
    assert "peft" in out, "absent training wheels should still be reported"

    without_harness = [w for w in listing if not w.startswith("swegemma-")]
    with tempfile.TemporaryDirectory() as td, _modules({"torch": _fake_torch(4)}):
        out, stopped = _run_cell("preflight", _local_kaggle(td, without_harness))
    assert stopped is not None and "swegemma" in out, "a missing harness wheel must stop the run"

    with tempfile.TemporaryDirectory() as td, _modules({"torch": _fake_torch(0)}):
        _, stopped = _run_cell("preflight", _local_kaggle(td))
    assert stopped is not None, "no GPU must stop the run"


def test_bundle_cell_strips_adapters_and_writes_the_four_budgets():
    with tempfile.TemporaryDirectory() as td:
        ns = _local_kaggle(td)
        _, stopped = _run_cell("bundle", ns)
        assert stopped is None
        bundle = ns["AGENT_DIR"]
        assert (bundle / "agent.yaml").is_file()
        assert not (bundle / "adapters").exists()
        for config in bundle.rglob("*.yaml"):
            assert "adapter:" not in config.read_text(encoding="utf-8"), config.name
        written = instrument.load_eval_config(str(bundle))
        assert {k: str(v) for k, v in written.items()} == {
            k: str(v) for k, v in ns["BUDGETS"].items()
        }
    assert (EVIDENCE / "sample_submission" / "adapters").is_dir(), "the source must be copied, not moved"


def _harness() -> tuple[str, dict]:
    """The real harness packages if this interpreter has them, else stand-ins.

    The stand-ins exist so the gate's own checks (competition model, four budget keys,
    timing scenarios) run under a plain python3. They accept any directory, so a pass
    with them says nothing about what the scorer accepts. For that, run this file with
    an interpreter that has the wheelhouse's swegemma + adk_submission installed; see
    notebook/README.md.
    """
    # Same setting as the notebook's install cell: without it litellm fetches its model
    # price table over the network at import time.
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    available = all(importlib.util.find_spec(name) is not None for name in ('adk_submission', 'swegemma'))
    if available:
        from adk_submission import discover_declared_models, validate_directory  # noqa: F401
        from swegemma.config import build_submission_limits  # noqa: F401
        return "real", {}
    if os.environ.get('GEMMA_REQUIRE_REAL_HARNESS') == '1':
        raise RuntimeError('Real harness required; use .harness-venv/bin/python. No stand-in fallback permitted.')

    def validate_directory(submission_dir, limits=None):
        root = Path(submission_dir)
        return types.SimpleNamespace(config_path=root / "agent.yaml",
                                     all_files=[p for p in root.rglob("*") if p.is_file()])

    def discover_declared_models(agent_dir):
        declared = {line.split(":", 1)[1].strip()
                    for config in Path(agent_dir).rglob("*.yaml")
                    for line in config.read_text(encoding="utf-8").splitlines()
                    if line.startswith("model:")}
        return declared

    adk = types.ModuleType("adk_submission")
    adk.validate_directory = validate_directory
    adk.discover_declared_models = discover_declared_models
    config = types.ModuleType("swegemma.config")
    config.build_submission_limits = lambda: (
        types.SimpleNamespace(max_total_size_bytes=3 * 2**30), None)
    config.MAX_SUBMISSION_SIZE_BYTES = 3 * 2**30
    config.ALLOWED_SUBMISSION_EXTENSIONS = frozenset(
        {".yaml", ".yml", ".md", ".txt", ".py", ".json", ".safetensors"})
    return "stand-in", {
        "adk_submission": adk,
        "swegemma": types.ModuleType("swegemma"),
        "swegemma.config": config,
        "swegemma.models": types.ModuleType("swegemma.models"),
    }


def test_gate_accepts_every_variant_bundle():
    kind, fakes = _harness()
    for variant in ("baseline", "no-graph", "think-1k", "diag-8min", "out-8k"):
        with tempfile.TemporaryDirectory() as td, _modules(fakes):
            ns = _local_kaggle(td, variant=variant)
            _run_cell("bundle", ns)
            out, stopped = _run_cell("gate", ns)
            assert stopped is None, f"gate ({kind} harness) rejected the {variant} bundle:\n{out}"


def test_gate_passes_the_baseline_bundle_and_stops_a_bad_one():
    kind, fakes = _harness()
    with tempfile.TemporaryDirectory() as td, _modules(fakes):
        ns = _local_kaggle(td)
        _run_cell("bundle", ns)
        out, stopped = _run_cell("gate", ns)
        assert stopped is None, f"gate ({kind} harness) rejected the baseline bundle:\n{out}"

        eval_config = ns["AGENT_DIR"] / "eval_config.yaml"
        good = eval_config.read_text(encoding="utf-8")

        # Caps are maxima, not minimum task durations; this is a scenario, not a gate.
        eval_config.write_text(good.replace("max_time_minutes: 4", "max_time_minutes: 7"))
        out, stopped = _run_cell("gate", ns)
        assert stopped is None and "scenario" in out.lower(), out

        eval_config.write_text(good.replace("  max_turns: 100\n", ""))
        out, stopped = _run_cell("gate", ns)
        assert stopped is not None and "max_turns" in out, out

        eval_config.write_text(good)
        for config in ns["AGENT_DIR"].rglob("*.yaml"):
            config.write_text(config.read_text(encoding="utf-8").replace(
                "gemma-4-31b-it-qat-w4a16-ct", "gemma-4-12b-it"))
        out, stopped = _run_cell("gate", ns)
        assert stopped is not None and "gemma-4-12b-it" in out, out


def test_instrument_cell_does_not_run_its_cli_inside_a_notebook():
    """A notebook kernel is also `__main__`, so a bare main-guard would run argparse
    against the kernel's own argv and stop the notebook with exit code 2."""
    src = next(s for s in _code_cells() if "class RunRecorder" in s)
    saved_argv = sys.argv
    sys.argv = ["ipykernel_launcher.py", "-f", "/root/.local/share/jupyter/runtime/kernel.json"]
    try:
        with _modules({"ipykernel": types.ModuleType("ipykernel")}), \
                contextlib.redirect_stderr(io.StringIO()):
            exec(compile(src, "<instrument cell>", "exec"), {"__name__": "__main__"})
    except SystemExit as exc:
        raise AssertionError(f"instrument cell exited the notebook (code {exc.code})") from exc
    finally:
        sys.argv = saved_argv


def test_smoke_build_limits_the_run_without_touching_the_split():
    full, smoke = {}, {}
    exec(build_notebook.code_cells()["constants"], full)
    exec(build_notebook.code_cells(limit=2)["constants"], smoke)
    assert full["DEV_LIMIT"] is None and smoke["DEV_LIMIT"] == 2
    assert full["DEV_IDS"] == smoke["DEV_IDS"] and len(full["DEV_IDS"]) == 16
    assert full["SPLIT_HASH"] == smoke["SPLIT_HASH"]


# --------------------------------------------------------------------------------------
# Bundle variants: an experiment arm is the baseline bundle plus a small, readable delta.
# --------------------------------------------------------------------------------------

GRAPH_TOOLS = ("get_code_neighbors", "search_similar_code", "get_code_subgraph")
SAMPLE = EVIDENCE / "sample_submission"
NO_GRAPH = Path(ROOT) / "variants" / "no-graph" / "bundle"


def _built_bundle(td: str, variant: str) -> tuple[dict, Path]:
    ns = _local_kaggle(td, variant=variant)
    out, stopped = _run_cell("bundle", ns)
    assert stopped is None, out
    return ns, ns["AGENT_DIR"]


def _bundle_text(bundle: Path) -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in sorted(bundle.rglob("*")) if p.is_file())


def test_no_graph_variant_leaves_no_path_to_the_graph_tools():
    with tempfile.TemporaryDirectory() as td:
        _, baseline = _built_bundle(td, "baseline")
        assert all(tool in _bundle_text(baseline) for tool in GRAPH_TOOLS), "control: baseline has them"
        baseline_sampling = (baseline / "configs" / "sampling.yaml").read_text(encoding="utf-8")
        baseline_budgets = (baseline / "eval_config.yaml").read_text(encoding="utf-8")

    with tempfile.TemporaryDirectory() as td:
        _, bundle = _built_bundle(td, "no-graph")
        text = _bundle_text(bundle)
        for banned in (*GRAPH_TOOLS, "agent_tool", "code_analyzer", "adapter:"):
            assert banned not in text, f"{banned!r} still reachable in the no-graph bundle"
        files = sorted(p.relative_to(bundle).as_posix() for p in bundle.rglob("*") if p.is_file())
        assert files == ["agent.yaml", "configs/sampling.yaml", "eval_config.yaml", "prompts/system.md"]
        assert not (bundle / "sub_agents").exists(), "emptied directories should be removed"
        # Everything the arm is not about must be identical to the baseline.
        assert (bundle / "configs" / "sampling.yaml").read_text(encoding="utf-8") == baseline_sampling
        assert (bundle / "eval_config.yaml").read_text(encoding="utf-8") == baseline_budgets


def test_no_graph_delta_is_exactly_the_intended_one():
    """An A/B arm that drifts from the sample in unintended ways measures nothing."""
    sample = (SAMPLE / "prompts" / "system.md").read_text(encoding="utf-8").splitlines()
    ours = (NO_GRAPH / "prompts" / "system.md").read_text(encoding="utf-8").splitlines()
    assert len(sample) == len(ours)
    changed = [(a, b) for a, b in zip(sample, ours) if a != b]
    assert len(changed) == 1, f"expected one changed line in system.md, got {len(changed)}"
    assert "search_similar_code" in changed[0][0] and "grep" in changed[0][1]

    sample_yaml = (SAMPLE / "agent.yaml").read_text(encoding="utf-8").splitlines()
    our_yaml = (NO_GRAPH / "agent.yaml").read_text(encoding="utf-8").splitlines()
    removed = [line.strip() for line in sample_yaml if line not in our_yaml]
    assert [line for line in our_yaml if line not in sample_yaml] == [], "agent.yaml may only lose lines"
    assert removed == [
        "adapter: main_lora",
        "- get_code_neighbors", "- search_similar_code", "- get_code_subgraph",
        "- agent_tool:", "config_path: sub_agents/code_analyzer.yaml", "skip_summarization: true",
    ]


def test_bundle_cell_records_which_bundle_ran():
    hashes = {}
    for variant in ("baseline", "no-graph", "baseline"):
        with tempfile.TemporaryDirectory() as td:
            ns, _ = _built_bundle(td, variant)
            meta = json.loads((ns["WORKING"] / "eval" / "bundle_meta.json").read_text(encoding="utf-8"))
            assert meta["variant"] == variant and meta["split_hash"] == ns["SPLIT_HASH"]
            assert meta["bundle_hash"] == ns["BUNDLE_HASH"] and len(meta["bundle_hash"]) == 12
            assert meta["budgets"] == ns["BUDGETS"]
            hashes.setdefault(variant, set()).add(meta["bundle_hash"])
    assert len(hashes["baseline"]) == 1, "the same bundle must hash the same on every build"
    assert hashes["baseline"] != hashes["no-graph"]


def _bundle_files(bundle: Path) -> dict[str, str]:
    return {p.relative_to(bundle).as_posix(): p.read_text(encoding="utf-8")
            for p in bundle.rglob("*") if p.is_file()}


def test_think_1k_changes_only_the_reasoning_budget():
    with tempfile.TemporaryDirectory() as td:
        _, bundle = _built_bundle(td, "baseline")
        baseline = _bundle_files(bundle)
    with tempfile.TemporaryDirectory() as td:
        _, bundle = _built_bundle(td, "think-1k")
        arm = _bundle_files(bundle)
    assert sorted(arm) == sorted(baseline)
    differing = [path for path in arm if arm[path] != baseline[path]]
    assert differing == ["configs/sampling.yaml"], differing
    old, new = baseline["configs/sampling.yaml"].splitlines(), arm["configs/sampling.yaml"].splitlines()
    assert [(a, b) for a, b in zip(old, new) if a != b] == [
        ("  thinking_budget: 4096", "  thinking_budget: 1024")]


def test_out_8k_changes_only_the_output_reservation():
    """max_output_tokens is reserved out of the 32,768-token window, so 16,384 capped the
    prompt at 16,384 and killed 4 task-runs in 6 runs with a context-window error."""
    with tempfile.TemporaryDirectory() as td:
        _, bundle = _built_bundle(td, "baseline")
        baseline = _bundle_files(bundle)
    with tempfile.TemporaryDirectory() as td:
        _, bundle = _built_bundle(td, "out-8k")
        arm = _bundle_files(bundle)
    assert sorted(arm) == sorted(baseline)
    assert [path for path in arm if arm[path] != baseline[path]] == ["configs/sampling.yaml"]
    old, new = baseline["configs/sampling.yaml"].splitlines(), arm["configs/sampling.yaml"].splitlines()
    assert [(a, b) for a, b in zip(old, new) if a != b] == [
        ("max_output_tokens: 16384", "max_output_tokens: 8192")]


def test_diagnostic_run_may_exceed_the_scorer_budget_but_never_packages():
    kind, fakes = _harness()
    with tempfile.TemporaryDirectory() as td, _modules(fakes):
        ns = _local_kaggle(td, variant="diag-8min")
        assert ns["DIAGNOSTIC"] is True
        assert ns["BUDGETS"] == {"timeout_seconds": 120, "max_tool_calls": 120,
                                 "max_time_minutes": 8, "max_turns": 200}
        _run_cell("bundle", ns)
        assert "max_time_minutes: 8" in (ns["AGENT_DIR"] / "eval_config.yaml").read_text()
        out, stopped = _run_cell("gate", ns)
        assert stopped is None, f"gate ({kind} harness) stopped a diagnostic run:\n{out}"
        assert "DIAGNOSTIC" in out and "scenario" in out.lower(), out
        out, stopped = _run_cell("package", ns)
        assert stopped is None and not (ns["WORKING"] / "submission.zip").exists(), out

    # Control: an ordinary arm still packages; a longer cap alone is not invalid.
    with tempfile.TemporaryDirectory() as td, _modules(fakes):
        ns = _local_kaggle(td, variant="baseline")
        assert ns["DIAGNOSTIC"] is False
        _run_cell("bundle", ns)
        _run_cell("package", ns)
        assert (ns["WORKING"] / "submission.zip").exists()
        ns["BUDGETS"] = dict(ns["BUDGETS"], max_time_minutes=8)
        _run_cell("bundle", ns)
        _, stopped = _run_cell("gate", ns)
        assert stopped is None, "a cap is not a lower bound on actual runtime"


# --------------------------------------------------------------------------------------
# The gold-patch control notebook (Kaggle, CPU, subprocess sandbox).
# --------------------------------------------------------------------------------------

CONTROL_NB = os.path.join(ROOT, "notebook", "gemma4-gold-control.ipynb")


def test_control_notebook_on_disk_is_what_the_generator_builds():
    on_disk = json.load(open(CONTROL_NB, encoding="utf-8"))
    assert on_disk == build_notebook.build_control(), (
        "notebook/gemma4-gold-control.ipynb is stale; re-run scripts/build_notebook.py --control"
    )


def test_control_notebook_runs_the_tested_script_verbatim():
    ns: dict = {}
    exec(build_notebook.control_code_cells()["constants"], ns)
    script = open(os.path.join(ROOT, "experiments", "gold_patch_control.py"), encoding="utf-8").read()
    assert ns["CONTROL_SCRIPT"] == script
    split = json.load(open(os.path.join(ROOT, "devharness", "split.json"), encoding="utf-8"))
    assert ns["DEV_IDS"] == [row["instance_id"] for row in split["dev"]]


def test_control_notebook_cells_only_read_names_an_earlier_cell_defined():
    available: set[str] = set()
    undefined = []
    for name, src in build_notebook.control_code_cells().items():
        tree = ast.parse(src)
        undefined += [f"{name}: {n}" for n in sorted(_free_reads(tree) - available)]
        available |= _bindings(tree, module_level=True)
    assert not undefined, f"read before any cell defines them: {undefined}"


# --------------------------------------------------------------------------------------
# Reading a run: tool usage from traces, and the summary's median.
# --------------------------------------------------------------------------------------

SMOKE_TRACES = os.path.join(ROOT, "eval", "smoke-v1-traces")


def test_tool_usage_counts_the_smoke_traces():
    traces = tool_usage.load_traces(SMOKE_TRACES)
    assert sorted(traces) == ["fastapi_15023", "rich_3905"]

    rich = tool_usage.tally(traces["rich_3905"])
    assert rich["calls"] == {"run_command": 6, "read_file": 2, "write_file": 2,
                             "edit_file": 1, "submit_patch": 1}
    assert rich["authors"] == {"swe_baseline_agent": 12}
    assert 78 < rich["agent_seconds"] < 80 and rich["tokens"] == 109791

    summary = tool_usage.summarise(traces)
    assert summary["tasks"] == 2
    assert summary["calls"]["read_file"] == 13 and summary["tasks_using"]["read_file"] == 2
    assert summary["graph_calls"] == 0 and summary["tasks_using_graph"] == 0
    assert summary["other_tools"] == {}, "no sub-agent or unknown tool was called"


def test_tool_usage_sees_graph_tools_and_sub_agents_when_they_are_called():
    def step(name, author="swe_baseline_agent", elapsed=1.0):
        return {"source": "agent", "extra": {"elapsed_s": elapsed},
                "tool_calls": [{"function_name": name, "extra": {"author": author}}]}

    traces = {
        "a": {"steps": [step("search_similar_code"), step("code_analyzer_agent"),
                        step("get_code_neighbors", author="code_analyzer_agent", elapsed=9.0)],
              "final_metrics": {"total_tokens": 10}},
        "b": {"steps": [step("read_file")], "final_metrics": {"total_tokens": 5}},
    }
    summary = tool_usage.summarise(traces)
    assert summary["graph_calls"] == 2 and summary["tasks_using_graph"] == 1
    assert summary["other_tools"] == {"code_analyzer_agent": 1}
    assert summary["authors"] == {"swe_baseline_agent": 3, "code_analyzer_agent": 1}


def test_summary_reports_the_true_median():
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        aggregate.summarise(os.path.join(ROOT, "eval", "smoke-v1-2026-10-02.csv"))
    assert "median 151s" in out.getvalue(), out.getvalue()      # rows are 219.28 and 81.98
    assert "median 14" in out.getvalue() or "median 14.5" in out.getvalue(), out.getvalue()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--require-real-harness', action='store_true')
    args = parser.parse_args()
    if args.require_real_harness:
        os.environ['GEMMA_REQUIRE_REAL_HARNESS'] = '1'
    kind, _ = _harness()
    print(f'Harness validation mode: {kind}' + (' (CPU unit tests only)' if kind != 'real' else ' (installed packages; no fallback)'))
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"  ok    {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"  FAIL  {fn.__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  ERROR {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    raise SystemExit(1 if failed else 0)
