"""Per-task instrumentation for the Kaggle-side dev loop.

Runs inside the competition notebook (L4x4, internet off), immediately after vLLM is
up. Wraps the swegemma evaluation entry point, streams one CSV row per task, and
survives a crash mid-run.

Design constraints that come from the audit, not from taste:

* Results are appended and flushed per task. The 12-hour total and the history of
  infrastructure failures eating submission slots mean a run that dies at task 14 of
  16 must not lose tasks 1-13.
* The swegemma entry-point signature is discovered at runtime, not assumed. The
  README names `Evaluator` and `evaluate_task` but not their call signatures, and
  guessing produces a harness that silently records nothing.
* Budget exhaustion is recorded as a distinct outcome from "ran and failed", because
  the two call for opposite responses (raise the cap vs change the prompt).

CSV columns:
  instance_id, resolved, wall_clock_s, tool_calls, patch_bytes, files_changed,
  outcome, error, eval_config_hash, run_id, started_at

`outcome` is one of: resolved | failed | no_patch | budget_exhausted | error
"""

from __future__ import annotations

import csv
import hashlib
import inspect
import json
import os
import statistics
import sys
import time
import traceback
import uuid
from collections import Counter
from datetime import datetime, timezone

COLUMNS = [
    "instance_id",
    "resolved",
    "wall_clock_s",
    "tool_calls",
    "patch_bytes",
    "files_changed",
    "outcome",
    "error",
    "eval_config_hash",
    "run_id",
    "started_at",
]

OUTCOMES = {
    "resolved": "pytest exited 0, no failures/errors, no required test skipped",
    "failed": "ran to a verdict, tests did not pass",
    "no_patch": "finished with an empty diff; scored 0 regardless of tests",
    "budget_exhausted": "hit a tool-call/turn/time cap; any partial patch did not pass",
    "error": "harness or container fault, not an agent failure",
}


class RunRecorder:
    """Append-only CSV writer, flushed per row."""

    def __init__(self, path: str, eval_config: dict | None = None, run_id: str | None = None,
                 *, repeat_id: str | None = None, task_ids_sha256: str | None = None):
        self.path = path
        self.run_id = run_id or uuid.uuid4().hex[:8]
        self.metadata = {k: v for k, v in (
            ("repeat_id", repeat_id), ("task_ids_sha256", task_ids_sha256)) if v is not None}
        self.columns = COLUMNS + list(self.metadata)
        # Normalise to strings before hashing. The PyYAML path yields ints and the
        # fallback yields strings; without this the same bundle hashes differently
        # depending on whether PyYAML is installed, which would break the one job the
        # hash exists for -- proving two runs used identical budgets.
        normalised = {k: str(v).strip() for k, v in sorted((eval_config or {}).items())}
        self.eval_config = normalised
        self.eval_config_hash = hashlib.sha256(
            json.dumps(normalised, sort_keys=True).encode()
        ).hexdigest()[:12]
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        exists = os.path.exists(path) and os.path.getsize(path) > 0
        self._fh = open(path, "a", newline="", encoding="utf-8")
        self._w = csv.DictWriter(self._fh, fieldnames=self.columns)
        if not exists:
            self._w.writeheader()
            self._fh.flush()

    def write(self, **row) -> None:
        row.update(self.metadata)
        row.setdefault("run_id", self.run_id)
        row.setdefault("eval_config_hash", self.eval_config_hash)
        row.setdefault("started_at", datetime.now(timezone.utc).isoformat(timespec="seconds"))
        self._w.writerow({c: row.get(c, "") for c in self.columns})
        self._fh.flush()
        os.fsync(self._fh.fileno())

    def close(self) -> None:
        self._fh.close()

    def __enter__(self) -> "RunRecorder":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def classify(result: dict, wall_clock_s: float, budgets: dict | None = None) -> str:
    """Map a raw evaluation result onto one of the five outcomes.

    Kept separate from the runner so the taxonomy can be corrected without re-running
    anything, and so it is unit-testable against recorded rows offline.
    """
    if is_budget_error(result.get("error")):
        return "budget_exhausted"
    if result.get("error"):
        return "error"
    patch = result.get("agent_patch") or result.get("prediction") or ""
    if not patch.strip():
        if budgets and _hit_budget(result, budgets, wall_clock_s):
            return "budget_exhausted"
        return "no_patch"
    if result.get("resolved") or result.get("score") == 1.0:
        return "resolved"
    return "failed"


def is_budget_error(error) -> bool:
    """True for the harness's own cap messages.

    The harness reports a cap being hit through the same `error` field it uses for real
    faults: "Agent exceeded session timeout (4.0 min)", "Agent exceeded tool call budget
    (60 calls)", "Agent exceeded turns budget (100 turns)". A partial patch is still
    verified in that case, and `error` is cleared if it passes, so a row that still
    carries one of these did not resolve.
    """
    return str(error or "").startswith("Agent exceeded")


def _hit_budget(result: dict, budgets: dict, wall_clock_s: float) -> bool:
    if not budgets:
        return False
    cap = budgets.get("time_minutes")
    if cap and wall_clock_s >= float(cap) * 60 * 0.98:
        return True
    used = result.get("tool_calls_used")
    cap_calls = budgets.get("tool_calls")
    if used is not None and cap_calls and int(used) >= int(cap_calls):
        return True
    return bool(result.get("budget_exhausted"))


def find_evaluation_callable(candidates: tuple[str, ...] = (
    "evaluate_task", "evaluate_tasks", "run_evaluation", "run_eval",
)):
    """Locate the swegemma evaluation entry point without assuming its signature.

    Returns (callable, owner_module_name, signature) or raises with the list of what
    was searched, because a harness that silently records nothing is worse than one
    that refuses to start.
    """
    import importlib

    tried: list[str] = []
    for mod_name in ("swegemma.evaluate", "swegemma.harness.verification",
                     "swegemma.inference", "swegemma"):
        try:
            mod = importlib.import_module(mod_name)
        except Exception as exc:  # noqa: BLE001
            tried.append(f"{mod_name}: import failed ({type(exc).__name__})")
            continue
        for attr in candidates:
            fn = getattr(mod, attr, None)
            if callable(fn):
                return fn, mod_name, str(inspect.signature(fn))
        tried.append(f"{mod_name}: none of {candidates}")
    raise RuntimeError(
        "Could not locate a swegemma evaluation entry point. Searched:\n  "
        + "\n  ".join(tried)
        + "\n\nSet SWEGEMMA_EVAL_FN='module.path:function' to point at it explicitly, "
          "then re-check the signature this harness expects."
    )


def resolve_entry_point(spec: str):
    """Resolve 'module.path:function' and report its signature for the caller to log."""
    import importlib

    mod_name, _, attr = spec.partition(":")
    if not attr:
        mod_name, _, attr = spec.rpartition(".")
    mod = importlib.import_module(mod_name)
    fn = getattr(mod, attr)
    return fn, mod_name, str(inspect.signature(fn))


def load_split(path: str, which: str = "dev") -> list[str]:
    with open(path, encoding="utf-8") as fh:
        payload = json.load(fh)
    if which not in payload:
        raise KeyError(f"split has no {which!r}; keys={sorted(payload)}")
    return [row["instance_id"] for row in payload[which]]


def load_eval_config(bundle_dir: str) -> dict:
    """Read the four keys the scorer honours, for hashing into every row.

    The file nests them under a top-level `evaluation:` key, so a flat key: value scan
    would find the keys but lose the nesting and return the wrong dict. Prefer a real
    YAML parser; fall back to an indentation-aware scan that handles exactly this
    shape, since PyYAML is not guaranteed on the notebook image.
    """
    path = os.path.join(bundle_dir, "eval_config.yaml")
    if not os.path.exists(path):
        return {}
    text = open(path, encoding="utf-8").read()
    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(text) or {}
        if isinstance(loaded, dict):
            inner = loaded.get("evaluation")
            return dict(inner) if isinstance(inner, dict) else {
                k: v for k, v in loaded.items() if not isinstance(v, dict)
            }
    except ImportError:
        pass
    return _parse_eval_config_fallback(text)


BUDGET_KEYS = ("timeout_seconds", "max_tool_calls", "max_time_minutes", "max_turns")


def _parse_eval_config_fallback(text: str) -> dict:
    """Indentation-aware scan for the `evaluation:` block.

    Deliberately returns *only* the four scorer-read keys. Anything else in the file is
    ignored so that a stray comment or unknown key cannot silently change the hash and
    make two different bundles look identical.
    """
    out: dict = {}
    in_block = False
    block_indent = 0
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        stripped = line.strip()
        if not in_block:
            if stripped.rstrip(":") == "evaluation":
                in_block = True
                block_indent = indent
            continue
        if indent <= block_indent:
            break
        key, sep, value = stripped.partition(":")
        if sep and key.strip() in BUDGET_KEYS:
            out[key.strip()] = value.strip()
    return out


def main() -> int:
    """Entry point for the notebook cell.

    Deliberately does not import swegemma at module import time so that the
    discovery failure above surfaces as a readable message in the notebook rather
    than an ImportError traceback during collection.
    """
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", required=True, help="path to split.json from select.py")
    ap.add_argument("--which", default="dev", choices=("dev", "holdout"))
    ap.add_argument("--bundle", required=True, help="submission bundle dir (for eval_config hash)")
    ap.add_argument("--out", default="eval/results.csv")
    ap.add_argument("--entry-point", default=os.environ.get("SWEGEMMA_EVAL_FN", ""),
                    help="explicit 'module.path:function' if auto-discovery fails")
    ap.add_argument("--limit", type=int, default=0, help="cap task count for a smoke run")
    ap.add_argument("--dry-run", action="store_true",
                    help="resolve everything and print, but do not evaluate")
    args = ap.parse_args()

    ids = load_split(args.split, args.which)
    if args.limit:
        ids = ids[: args.limit]
    eval_config = load_eval_config(args.bundle)

    print(f"run       : {args.which} split, {len(ids)} tasks")
    print(f"budgets   : {eval_config or '(none found -- relying on harness defaults!)'}")
    print(f"tasks     : {', '.join(ids)}")

    if args.entry_point:
        fn, owner, sig = resolve_entry_point(args.entry_point)
    else:
        fn, owner, sig = find_evaluation_callable()
    print(f"entry     : {owner}.{getattr(fn, '__name__', '?')}{sig}")

    if args.dry_run:
        print("\ndry run: nothing evaluated. Copy the signature above into run_tasks() "
              "and confirm parameter order before a real run.")
        return 0

    budgets = {
        "time_minutes": _maybe_float(eval_config.get("max_time_minutes")),
        "tool_calls": _maybe_int(eval_config.get("max_tool_calls")),
    }
    recorder = RunRecorder(args.out, eval_config=eval_config)
    try:
        run_tasks(fn, ids, budgets, recorder)
    finally:
        recorder.close()
    print(f"\nwrote {args.out}")
    return 0


def _maybe_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _maybe_int(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def run_tasks(fn, ids, budgets, recorder: RunRecorder) -> None:
    """Drive the harness over `ids`, one row per task, never losing completed work.

    The call convention is isolated in `_invoke` so that when the real signature is
    known, exactly one function changes.
    """
    for i, instance_id in enumerate(ids, 1):
        print(f"[{i}/{len(ids)}] {instance_id}", flush=True)
        started = time.monotonic()
        try:
            result = _invoke(fn, instance_id)
            elapsed = time.monotonic() - started
            outcome = classify(result, elapsed, budgets)
            recorder.write(
                instance_id=instance_id,
                resolved=int(outcome == "resolved"),
                wall_clock_s=round(elapsed, 2),
                tool_calls=result.get("tool_calls_used", ""),
                patch_bytes=len(result.get("agent_patch") or result.get("prediction") or ""),
                files_changed=result.get("files_changed", ""),
                outcome=outcome,
                error=str(result.get("error") or "")[:400],
            )
            print(f"    -> {outcome} in {elapsed:.1f}s", flush=True)
        except Exception as exc:  # noqa: BLE001 - one bad task must not kill the run
            elapsed = time.monotonic() - started
            recorder.write(
                instance_id=instance_id,
                resolved=0,
                wall_clock_s=round(elapsed, 2),
                outcome="error",
                error=f"{type(exc).__name__}: {exc}"[:400],
            )
            print(f"    -> ERROR {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()


def _invoke(fn, instance_id: str) -> dict:
    """Single point of truth for calling the harness.

    Signature confirmed against the official Getting Started notebook
    (ryanholbrook/getting-started-gemma-4-developer-agent, cell 10):

        Evaluator(eval_config).evaluate_task(task=<Task>, task_index=<int>,
                                             total_tasks=<int>)

    and the result object exposes `agent_patch`, `resolved`, `test_exit_code`,
    `tool_calls`, `duration_seconds`. `evaluate_task` is a coroutine, so it needs
    run_sync() when driven from a notebook that already owns an event loop.
    """
    raise NotImplementedError(
        "_invoke must be bound by make_evaluator_runner() using the confirmed "
        "Evaluator.evaluate_task(task=, task_index=, total_tasks=) signature."
    )


def make_evaluator_runner(evaluator, tasks_by_id: dict, run_sync):
    """Bind a concrete single-task runner to a real Evaluator instance.

    Kept separate from _invoke so the signature knowledge lives in exactly one
    place, and so tests can substitute a fake evaluator without importing swegemma.
    """
    total = len(tasks_by_id)

    def run_one(instance_id: str, index: int = 1) -> dict:
        task = tasks_by_id[instance_id]
        result = run_sync(
            evaluator.evaluate_task,
            task=task,
            task_index=index,
            total_tasks=total,
        )
        return {
            "agent_patch": getattr(result, "agent_patch", "") or "",
            "resolved": bool(getattr(result, "resolved", False)),
            "test_exit_code": getattr(result, "test_exit_code", None),
            "tool_calls_used": getattr(result, "tool_calls", None),
            "files_changed": (result.agent_patch or "").count("diff --git"),
            "duration_seconds": getattr(result, "duration_seconds", None),
            "error": getattr(result, "error", None),
        }

    return run_one


def run_with_runner(run_one, ids, budgets, recorder: "RunRecorder") -> dict:
    """Drive `ids` through a bound runner, one flushed row per task, never losing work.

    Returns a summary dict. `error` counts harness faults, which should be near zero;
    a high count means the environment is broken, not that the agent is bad.
    """
    tally = Counter()
    for i, instance_id in enumerate(ids, 1):
        print(f"[{i}/{len(ids)}] {instance_id}", flush=True)
        started = time.monotonic()
        try:
            result = run_one(instance_id, i)
            elapsed = time.monotonic() - started
            outcome = classify(result, elapsed, budgets)
            row = dict(
                instance_id=instance_id,
                resolved=int(outcome == "resolved"),
                wall_clock_s=round(elapsed, 2),
                tool_calls=result.get("tool_calls_used", ""),
                patch_bytes=len(result.get("agent_patch") or ""),
                files_changed=result.get("files_changed", ""),
                outcome=outcome,
                error=str(result.get("error") or "")[:400],
            )
        except Exception as exc:  # noqa: BLE001 - one bad task must not kill the run
            elapsed = time.monotonic() - started
            outcome = "error"
            row = dict(
                instance_id=instance_id,
                resolved=0,
                wall_clock_s=round(elapsed, 2),
                outcome="error",
                error=f"{type(exc).__name__}: {exc}"[:400],
            )
        # Storage/checkpoint failures must abort. Retrying as an inference error
        # would append a contradictory second row after a successful durable write.
        recorder.write(**row)
        tally[outcome] += 1
        print(f"    -> {outcome} in {elapsed:.1f}s", flush=True)
    total = sum(tally.values())
    return {
        "n": total,
        "tally": dict(tally),
        "resolved": tally["resolved"],
        "resolve_rate": tally["resolved"] / total if total else 0.0,
    }



def project_scoring_minutes(wall_clock_seconds, task_count: int, startup_minutes: float) -> dict | None:
    """Project the scoring run's total minutes from measured per-task wall clock.

    Each measurement already covers the whole task: sandbox setup, the agent's turn and
    verification. So the projection is task count x measured time plus one model
    startup, with nothing added per task. Adding the time cap on top counts the agent's
    time twice.

    `typical` assumes every scorer task takes our median; `pessimistic` assumes every one
    takes as long as our slowest. Returns None when nothing was measured.
    """
    seconds = [float(s) for s in wall_clock_seconds]
    if not seconds:
        return None
    return {
        "typical": task_count * statistics.median(seconds) / 60 + startup_minutes,
        "pessimistic": task_count * max(seconds) / 60 + startup_minutes,
    }


# This file is pasted verbatim into a notebook cell, and a notebook kernel is also
# "__main__". Without the ipykernel check the cell would run the CLI against the
# kernel's own argv and stop the notebook on argparse's missing-argument error.
if __name__ == "__main__" and "ipykernel" not in sys.modules:
    raise SystemExit(main())
