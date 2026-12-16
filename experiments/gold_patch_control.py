#!/usr/bin/env python3
"""Gold-patch control: put each task's reference fix through the harness's own verifier.

The question it answers: which tasks can be resolved at all in a given sandbox? If the
reference `patch` fails, no agent can resolve that task there, and a failure in a dev run
says nothing about the agent. The empty patch is the negative control: it must fail
wherever the hidden tests actually test the fix.

This calls swegemma's `verify_task` (Phase 2, "Container B") directly, with no model. It
needs the real harness packages, so run it with the interpreter that has them installed
(see notebook/README.md for the venv recipe):

    <harness-python> experiments/gold_patch_control.py --data <dir> [--sandbox docker]

`--data` must contain `snapshots/<instance_id>.tgz` and `wheels/` from the competition data.
`--sandbox docker` uses the image `swebench-sandbox:latest`, built from the competition's
`docker/Dockerfile.public` (for linux/amd64; see notes/decisions.md, 2026-10-03), with the
network off, 4 GiB and 2 CPUs, as the harness README documents. `--sandbox subprocess` is
the backend our Kaggle dev runs use.

Writes <out-dir>/gold-control-<sandbox>-<date>.csv and a JSON file with each run's test
output. The path flags default to this repo's layout; the Kaggle control notebook
(notebook/gemma4-gold-control.ipynb) passes the competition-data paths instead.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import os
import re
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")  # no network at import

COLUMNS = ["instance_id", "repo", "patch", "resolved", "test_exit_code", "seconds",
           "n_failed", "failing_tests", "error"]


def failing_tests(test_output: str) -> list[str]:
    """Test ids from pytest's short summary lines (`FAILED x::y` / `ERROR x::y`)."""
    found = re.findall(r"^(?:FAILED|ERROR)\s+(\S+)", test_output or "", re.M)
    return list(dict.fromkeys(found))


def select_tasks(tasks: dict, which: list[str], split_path: Path) -> list[str]:
    if which == ["dev"]:
        split = json.load(open(split_path, encoding="utf-8"))
        return [row["instance_id"] for row in split["dev"]]
    if which == ["all"]:
        return sorted(tasks)
    unknown = [t for t in which if t not in tasks]
    if unknown:
        raise SystemExit(f"unknown task ids: {unknown}")
    return which


async def run(args: argparse.Namespace) -> int:
    from adk_submission import ModelRegistry
    from swegemma.config import EvalConfig
    from swegemma.deduplication import resolve_task_snapshot_paths
    from swegemma.evaluate import Evaluator
    from swegemma.harness.verification import verify_task
    from swegemma.models import load_tasks

    data = Path(args.data).resolve()
    tasks_path = Path(args.tasks_path).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = {t.instance_id: t for t in load_tasks(tasks_path)}
    ids = select_tasks(tasks, args.tasks, Path(args.split))
    patches = ["gold", "empty"] if args.patch == "both" else [args.patch]

    config = EvalConfig(
        tasks_path=tasks_path,
        snapshots_dir=data / "snapshots",
        results_dir=out_dir / "results",
        submission_dir=Path(args.submission_dir).resolve(),
        models=ModelRegistry(),
        sandbox=args.sandbox,
        image=args.image,
        wheels_dir=data / "wheels",
        timeout_seconds=args.timeout,
        verbose=False,
    )
    evaluator = Evaluator(config)

    stamp = date.today().isoformat()
    out_csv = out_dir / f"gold-control-{args.sandbox}-{stamp}.csv"
    out_json = out_dir / f"gold-control-{args.sandbox}-{stamp}-output.json"
    outputs = json.loads(out_json.read_text()) if out_json.exists() else {}
    done = set()
    if out_csv.exists():
        done = {(r["instance_id"], r["patch"]) for r in csv.DictReader(open(out_csv))}
    new_file = not out_csv.exists()
    fh = open(out_csv, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(fh, fieldnames=COLUMNS)
    if new_file:
        writer.writeheader()

    print(f"sandbox={args.sandbox} timeout={args.timeout}s tasks={len(ids)} patches={patches}")
    try:
        for kind in patches:
            for i, instance_id in enumerate(ids, 1):
                if (instance_id, kind) in done:
                    continue
                task = tasks[instance_id]
                snapshot, base, patch_file = resolve_task_snapshot_paths(
                    config.snapshots_dir, task.instance_id, task.repo)
                if not snapshot.exists():
                    print(f"[{kind} {i}/{len(ids)}] {instance_id}: no snapshot at {snapshot}, skipped")
                    continue
                started = time.perf_counter()
                try:
                    result = await verify_task(
                        evaluator.docker, config, task, snapshot,
                        base_snapshot_path=base, patch_path=patch_file,
                        agent_patch=task.patch if kind == "gold" else "",
                        start_time=started,
                    )
                    resolved, exit_code = bool(result.resolved), result.test_exit_code
                    test_output, error = result.test_output or "", result.error or ""
                except Exception as exc:  # noqa: BLE001 - record and move on
                    resolved, exit_code, test_output = False, None, ""
                    error = f"{type(exc).__name__}: {exc}"
                seconds = time.perf_counter() - started
                failing = failing_tests(test_output)
                writer.writerow({
                    "instance_id": instance_id, "repo": task.repo, "patch": kind,
                    "resolved": int(resolved), "test_exit_code": exit_code,
                    "seconds": round(seconds, 1), "n_failed": len(failing),
                    "failing_tests": ";".join(failing[:15]), "error": error[:300],
                })
                fh.flush()
                outputs[f"{instance_id}:{kind}"] = test_output[-20000:]
                out_json.write_text(json.dumps(outputs, indent=1))
                print(f"[{kind} {i}/{len(ids)}] {instance_id}: resolved={resolved} exit={exit_code} "
                      f"{seconds:.0f}s failing={len(failing)} {error[:120]}", flush=True)
    finally:
        fh.close()
        if hasattr(evaluator.docker, "cleanup_all"):
            evaluator.docker.cleanup_all()
    print(f"wrote {out_csv}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="directory with snapshots/ and wheels/")
    ap.add_argument("--sandbox", default="docker", choices=("docker", "subprocess"))
    ap.add_argument("--image", default="swebench-sandbox:latest",
                    help="Docker image tag or digest; record the resolved image ID with results")
    ap.add_argument("--tasks", nargs="+", default=["dev"], help="'dev', 'all', or instance ids")
    ap.add_argument("--patch", default="both", choices=("gold", "empty", "both"))
    ap.add_argument("--tasks-path", default=str(ROOT / "evidence" / "tasks.jsonl"))
    ap.add_argument("--split", default=str(ROOT / "devharness" / "split.json"),
                    help="split.json used by --tasks dev")
    ap.add_argument("--submission-dir", default=str(ROOT / "evidence" / "sample_submission"),
                    help="any valid bundle; EvalConfig requires one, verification does not use it")
    ap.add_argument("--out-dir", default=str(ROOT / "eval"))
    ap.add_argument("--timeout", type=int, default=120,
                    help="per-command timeout, including the verification pytest run; "
                         "120 matches our bundles' eval_config")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())
