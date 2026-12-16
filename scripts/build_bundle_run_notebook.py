#!/usr/bin/env python3
"""Build a notebook that runs an already-packaged bundle on dev tasks with the real model.

Why this exists beside scripts/build_notebook.py: that generator builds its own bundle from
the sample submission and writes its own budgets, so it cannot run a bundle that came from
somewhere else (the public 0.18 configuration) byte for byte. This one takes the bundle
cells from a packaging notebook and the run cells from the organisers' notebook, and adds
as little as possible.

Where each cell comes from:

* install, vLLM startup, evaluator settings: `evidence/official-getting-started.ipynb`,
  copied by code. The edits are listed in OFFICIAL_EDITS and each must apply exactly once.
* the bundle and its fingerprint check: the packaging notebook's code cells, copied by code.
* ours: the constants, the task selection, the per-task loop (timing and a CSV row per
  task) and the summary.

Usage:
    python3 scripts/build_bundle_run_notebook.py                       # all 16 dev tasks
    python3 scripts/build_bundle_run_notebook.py --limit 2 \
        --out notebook/gemma4-run-budget-fit-smoke.ipynb               # first 2 only
    python3 scripts/build_bundle_run_notebook.py --set unassigned \
        --out notebook/gemma4-run-budget-fit-unassigned.ipynb          # 29 tasks outside both splits
    python3 scripts/build_bundle_run_notebook.py --variant calls-40 --ids rich_3061,fastapi_14306 \
        --out notebook/gemma4-run-calls-40-capped.ipynb                # one named change, chosen tasks
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import os
from pathlib import Path

import notebook_provenance

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OFFICIAL = os.path.join(ROOT, "evidence", "official-getting-started.ipynb")
PACKAGE = os.path.join(ROOT, "notebook", "gemma4-package-budget-fit.ipynb")
SPLIT = os.path.join(ROOT, "devharness", "split.json")
DEFAULT_OUT = os.path.join(ROOT, "notebook", "gemma4-run-budget-fit.ipynb")

# Official cell indices (code cells of the saved official notebook).
OFFICIAL_INSTALL, OFFICIAL_VLLM, OFFICIAL_EVAL = 2, 8, 10

# Compatibility/task edits: (cell, old text, new text, why).
# build() also inserts checked provenance hooks for startup and result paths.
OFFICIAL_EDITS = [
    (OFFICIAL_VLLM,
     "from swegemma.models.discovery import validate_single_declared_model\n",
     "from adk_submission import discover_declared_models\n",
     "swegemma 0.2.11 has no swegemma.models.discovery"),
    (OFFICIAL_VLLM,
     "declared_model = validate_single_declared_model(AGENT_DIR)\n",
     "_declared = discover_declared_models(AGENT_DIR)\n"
     "assert _declared == {TARGET_MODEL_NAME}, f'bundle declares {sorted(_declared)}'\n"
     "declared_model = TARGET_MODEL_NAME\n",
     "same check with the function the current harness ships"),
    (OFFICIAL_EVAL,
     "SAMPLE_TASKS = tasks[:2]\n",
     "SAMPLE_TASKS = RUN_TASKS\n",
     "run the dev tasks chosen in the constants cell"),
]

# The official eval cell is kept up to this line; the loop after it is replaced by ours.
EVAL_SPLIT_AT = "evaluator = Evaluator(eval_config)\n"

# Named single changes to the packaged bundle: (file, exact old text, new text). Each must match
# exactly once, so a variant cannot silently apply to a bundle it was not written for.
VARIANTS = {
    # More tool calls, prompt untouched (it still says 28). The harness's own low-budget
    # warning fires at 10 calls left, so it moves from call 18 to call 30.
    "calls-40": [("eval_config.yaml", "  max_tool_calls: 28\n", "  max_tool_calls: 40\n")],
}

VARIANT_CELL = """\
# Ours: one named change on top of the fingerprinted bundle. Each replacement must match once.
VARIANT = {name!r}
_edits = {edits!r}
BASE_BUNDLE_HASH = BUNDLE_HASH
for _file, _old, _new in _edits:
    assert FILES[_file].count(_old) == 1, f'{{_file}}: expected exactly one {{_old!r}}'
    FILES[_file] = FILES[_file].replace(_old, _new)
with zipfile.ZipFile(_zip, 'w', zipfile.ZIP_DEFLATED) as _z:
    for _name, _text in FILES.items():
        _z.writestr(_name, _text)
_digest = hashlib.sha256()
with zipfile.ZipFile(_zip) as _z:
    for _name in sorted(n for n in _z.namelist() if not n.endswith('/')):
        _digest.update(_name.encode() + b'\\0' + _z.read(_name) + b'\\0')
BUNDLE_HASH = _digest.hexdigest()[:12]
print(f'variant {{VARIANT}}: base bundle {{BASE_BUNDLE_HASH}} -> {{BUNDLE_HASH}}')
print(FILES['eval_config.yaml'])
"""

PROVENANCE = """\
**What this notebook is.** It runs an already-packaged submission bundle, byte for byte, on \
development tasks with the competition model, on the scorer's machine type. It measures \
whether the bundle runs under the current harness and how long each task takes. It is not a \
submission notebook.

**Where the cells come from.** Install, vLLM startup and evaluator settings are the \
organisers' cells from `ryanholbrook/getting-started-gemma-4-developer-agent`, copied by \
`scripts/build_bundle_run_notebook.py` with the edits listed there. The bundle cell is \
version 5 of the public notebook `verracodeguacas/gemma-4-agent-budget-fit-single-agent`, \
unedited. Constants, task selection, the per-task loop and the summary are ours.

**What it cannot tell you.** These are public training tasks, not the hidden ones; the \
sandbox is the subprocess backend, not the scorer's Docker one; and it is one run.
"""

VERSIONS_CELL = """\
# Ours: which harness versions did this session install, and on what hardware?
import subprocess
from importlib.metadata import PackageNotFoundError, version

for _pkg in ('swegemma', 'adk-submission', 'adk-eval-core', 'google-adk', 'google-genai',
             'litellm', 'vllm', 'transformers', 'torch'):
    try:
        print(f'{_pkg:16s} {version(_pkg)}')
    except PackageNotFoundError:
        print(f'{_pkg:16s} not installed')
print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],
                     capture_output=True, text=True).stdout.strip())
"""

TASKS_CELL = """\
# Ours: unpack the fingerprinted archive the way the scorer does, then pick the dev tasks.
# Paths are the official notebook's (its cells 4 and 6).
from swegemma.models import load_tasks

DATA_DIR = Path('/kaggle/input/competitions/gemma-4-developer-agent')
WORKING_DIR = Path('/kaggle/working')
TASKS_PATH = DATA_DIR / 'tasks.jsonl'
GRAPH_DIR = str(DATA_DIR / 'graphs')
EMBEDDINGS_DIR = str(DATA_DIR / 'embeddings')

AGENT_DIR = WORKING_DIR / 'bundle'
if AGENT_DIR.exists():
    shutil.rmtree(AGENT_DIR)
with zipfile.ZipFile(WORKING_DIR / 'submission.zip') as _z:
    _z.extractall(AGENT_DIR)
print('bundle files:', sorted(str(p.relative_to(AGENT_DIR)) for p in AGENT_DIR.rglob('*') if p.is_file()))
print((AGENT_DIR / 'eval_config.yaml').read_text(encoding='utf-8'))

tasks = load_tasks(TASKS_PATH)
_by_id = {t.instance_id: t for t in tasks}
_missing = [i for i in RUN_IDS if i not in _by_id]
assert not _missing, f'tasks missing from tasks.jsonl: {_missing}'
RUN_TASKS = [_by_id[i] for i in (RUN_IDS[:RUN_LIMIT] if RUN_LIMIT else RUN_IDS)]
print(f'Loaded {len(tasks)} tasks; running {len(RUN_TASKS)}: {[t.instance_id for t in RUN_TASKS]}')
"""

VLLM_PREFIX = """\
# Official cell 8, with the edits listed in scripts/build_bundle_run_notebook.py.
import time
_vllm_t0 = time.perf_counter()
"""

VLLM_SUFFIX = """
# Ours: how long the model server took to come up.
VLLM_STARTUP_S = RUN_MANIFEST.data['server_startup_seconds']
print(f'vLLM startup: {VLLM_STARTUP_S:.0f}s')
"""

EVAL_PREFIX = "# Official cell 10 up to the evaluator; the loop below it is ours.\n"

LOOP = """\
RUN_MANIFEST.checkpoint('running', evaluation=evaluation_record(eval_config))
evaluator = Evaluator(eval_config)

# Ours from here. One CSV row per task, flushed as it finishes, and a timer on phase 1
# (sandbox setup + agent), which is the part the scorer's 12-hour limit counts.
import csv

_phase1 = {}
_official_phase1 = getattr(evaluator, '_run_agent_sandbox', None)
if _official_phase1 is not None:
    async def _timed_phase1(*args, **kwargs):
        _t0 = time.perf_counter()
        try:
            return await _official_phase1(*args, **kwargs)
        finally:
            _phase1['seconds'] = time.perf_counter() - _t0
    evaluator._run_agent_sandbox = _timed_phase1


def _count(value):
    return len(value) if isinstance(value, (list, tuple, dict)) else value


FIELDS = ['instance_id', 'repo', 'resolved', 'status', 'test_exit_code', 'patch_chars',
          'tool_calls', 'llm_calls', 'total_tokens', 'phase1_s', 'wall_clock_s', 'error', 'run_id', 'repeat_id', 'task_ids_sha256']
rows = []
with open(EVAL_DIR / 'results.csv', 'x', newline='', encoding='utf-8') as _fh:
    _writer = csv.DictWriter(_fh, fieldnames=FIELDS)
    _writer.writeheader()
    _fh.flush()
    for idx, task in enumerate(SAMPLE_TASKS, start=1):
        print(f'[{idx}/{len(SAMPLE_TASKS)}] Evaluating {task.instance_id} ({task.repo})...')
        _phase1.clear()
        _t0 = time.perf_counter()
        result = run_sync(
            evaluator.evaluate_task,
            task=task,
            task_index=idx,
            total_tasks=len(SAMPLE_TASKS),
        )
        _wall = time.perf_counter() - _t0
        row = {
            'run_id': RUN_MANIFEST.data['run_id'],
            'repeat_id': RUN_MANIFEST.data['repeat_id'],
            'task_ids_sha256': RUN_MANIFEST.data['task_ids_sha256'],
            'instance_id': task.instance_id,
            'repo': task.repo,
            'resolved': bool(result.resolved),
            'status': str(getattr(result, 'status', '')),
            'test_exit_code': result.test_exit_code,
            'patch_chars': len(result.agent_patch or ''),
            'tool_calls': _count(result.tool_calls),
            'llm_calls': getattr(result, 'total_llm_calls', None),
            'total_tokens': getattr(result, 'total_tokens', None),
            'phase1_s': round(_phase1['seconds'], 1) if 'seconds' in _phase1 else '',
            'wall_clock_s': round(_wall, 1),
            'error': (str(getattr(result, 'error_message', '') or '')[:300]).replace('\\n', ' '),
        }
        _writer.writerow(row)
        _fh.flush()
        os.fsync(_fh.fileno())
        rows.append(row)
        RUN_MANIFEST.checkpoint('running', completed_task=task.instance_id)
        print('  -> ' + ', '.join(f'{k}={row[k]}' for k in FIELDS[2:]))
        if idx == 2 and not any(r['llm_calls'] or r['tool_calls'] for r in rows):
            raise RuntimeError('The first two tasks made no model or tool calls. The bundle or '
                               'the server is broken; stopping instead of spending GPU time.')

display(pd.DataFrame(rows, columns=FIELDS))
"""

SUMMARY_CELL = """\
# Ours: measured local timings; these public tasks do not predict scorer runtime.
import statistics

SCORER_TASKS = 120
SCORER_LIMIT_MIN = 12 * 60
_cap_s = max_time_minutes * 60
_p1 = [r['phase1_s'] for r in rows if r['phase1_s'] != '']
_wall = [r['wall_clock_s'] for r in rows]
_resolved = sum(r['resolved'] for r in rows)
print(f'bundle {BUNDLE_HASH}   resolved {_resolved}/{len(rows)}   '
      f'budgets: {max_time_minutes:g} min, {max_tool_calls} tool calls, {timeout_seconds}s commands')
print(f'tool-call cap reached: {sum(1 for r in rows if (r["tool_calls"] or 0) >= max_tool_calls)}   '
      f'time cap reached: {sum(1 for r in rows if r["phase1_s"] != "" and r["phase1_s"] >= _cap_s - 5)}   '
      f'errors: {sum(1 for r in rows if r["error"])}')
for _label, _values in (('phase 1 (setup + agent; counted by the scorer)', _p1),
                        ('whole task (also grading; not counted)', _wall)):
    if _values:
        print(f'{_label}: mean {statistics.mean(_values):.0f}s  median {statistics.median(_values):.0f}s  '
              f'max {max(_values):.0f}s  n={len(_values)}')
print(f'Measured server startup: {RUN_MANIFEST.data["server_startup_seconds"]:.1f}s')
print('Selected public tasks and local timings do not establish a hidden-set runtime margin.')

"""


def _cells(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        nb = json.load(fh)
    for cell in nb["cells"]:
        if isinstance(cell.get("source"), list):
            cell["source"] = "".join(cell["source"])
    return nb["cells"]


def official_cells() -> dict[int, str]:
    """The three official code cells, with OFFICIAL_EDITS applied (each exactly once)."""
    cells = _cells(OFFICIAL)
    out = {i: cells[i]["source"] for i in (OFFICIAL_INSTALL, OFFICIAL_VLLM, OFFICIAL_EVAL)}
    for index, old, new, why in OFFICIAL_EDITS:
        if out[index].count(old) != 1:
            raise ValueError(f"official cell {index}: expected exactly one {old!r} ({why})")
        out[index] = out[index].replace(old, new)
    return out


def bundle_cells() -> list[str]:
    """The packaging notebook's code cells: the public bundle cell and our fingerprint check."""
    code = [c["source"] for c in _cells(PACKAGE) if c["cell_type"] == "code"]
    if len(code) != 2 or "BUNDLE_HASH" not in code[1]:
        raise ValueError("packaging notebook no longer has the two expected code cells")
    return code


def unassigned_ids(split: dict) -> list[str]:
    """Tasks whose reference fix passes in our dev sandbox and that are in neither split.

    The holdout is reserved for confirming a chosen arm, so timing runs that need more
    than the 16 dev tasks draw from here instead.
    """
    taken = {task["instance_id"] for part in ("dev", "holdout") for task in split[part]}
    with open(os.path.join(ROOT, split["pool"]), encoding="utf-8", newline="") as fh:
        return [row["instance_id"] for row in csv.DictReader(fh)
                if row["patch"] == "gold" and row["resolved"] == "1"
                and row["repo"] not in split["excluded_repos"] and row["instance_id"] not in taken]


def constants_cell(limit: int | None, task_set: str = "dev", ids: list[str] | None = None, repeat_id: str | None = None) -> str:
    with open(SPLIT, encoding="utf-8") as fh:
        split = json.load(fh)
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    if ids is not None:
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("chosen task IDs must be nonempty and unique")
        with open(os.path.join(ROOT, "evidence", "tasks.jsonl")) as fh:
            known = {json.loads(line)["instance_id"] for line in fh if line.strip()}
        if set(ids) - known:
            raise ValueError(f"unknown task IDs: {sorted(set(ids) - known)}")
        held = sorted(set(ids) & {task["instance_id"] for task in split["holdout"]})
        if held:
            raise ValueError(f"these ids are in the holdout, which is reserved: {held}")
        task_set = "chosen"
        what = "chosen by hand on the command line (none from the holdout), in the order given"
    elif task_set == "dev":
        ids = [task["instance_id"] for task in split["dev"]]
        what = "the project's dev split, in its order"
    else:
        ids = unassigned_ids(split)
        what = "the solvable tasks in neither the dev split nor the holdout, in pool order"
    return "\n".join([
        f"# Ours: which tasks to run. The ids are {what}.",
        f"RUN_SET = {task_set!r}",
        f"SOURCE_DEV_SPLIT_HASH = {split['dev_hash']!r}",
        f"RUN_IDS = {ids!r}",
        "# None runs all of them; a number runs the first few.",
        f"RUN_LIMIT = {limit!r}",
        f"REPEAT_ID = {repeat_id!r}",
        "",
    ])


def variant_cells(variant: str | None) -> list[dict]:
    """Nothing for the bundle as packaged; otherwise a note and the cell that applies the change."""
    if variant is None:
        return []
    edits = VARIANTS[variant]
    note = "\n".join(f"- `{file}`: `{old.strip()}` becomes `{new.strip()}`" for file, old, new in edits)
    return [_markdown(f"## 2b. Variant `{variant}`: not the bundle as packaged\n\n{note}"),
            _code(VARIANT_CELL.format(name=variant, edits=edits))]


def _markdown(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def _code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text}


def build(limit: int | None = None, task_set: str = "dev", ids: list[str] | None = None,
          variant: str | None = None, repeat_id: str | None = None) -> dict:
    official = official_cells()
    head, sep, _official_loop = official[OFFICIAL_EVAL].partition(EVAL_SPLIT_AT)
    head = notebook_provenance.replace_once(head, "results_dir=WORKING_DIR / 'results'", "results_dir=EVAL_DIR / 'harness-results'")
    if not sep:
        raise ValueError("official eval cell no longer contains the evaluator line")
    bundle, fingerprint = bundle_cells()
    server_cell = notebook_provenance.replace_once(official[OFFICIAL_VLLM], 'server_instance.start()', notebook_provenance.before_server(
        working='WORKING_DIR', data='DATA_DIR', wheelhouse='WHEELHOUSE_DIR',
        task_ids='[t.instance_id for t in RUN_TASKS]', server='server_instance',
        budgets="__import__('yaml').safe_load((AGENT_DIR / 'eval_config.yaml').read_text())"))
    cells = [
        _markdown(PROVENANCE),
        _code(constants_cell(limit, task_set, ids, repeat_id)),
        _markdown("## 1. Install (official cell 2, unedited)"),
        _code(official[OFFICIAL_INSTALL]),
        _code(VERSIONS_CELL),
        _markdown("## 2. The bundle (public notebook cell, unedited) and its fingerprint"),
        _code(bundle),
        _code(fingerprint),
        *variant_cells(variant),
        _markdown("## 3. Tasks"),
        _code(TASKS_CELL),
        _markdown("## 4. Start vLLM (official cell 8)"),
        _code(notebook_provenance.module_cell()),
        _code(VLLM_PREFIX + server_cell + VLLM_SUFFIX),
        _markdown("## 5. Run (official cell 10 settings, our loop)"),
        _code(EVAL_PREFIX + notebook_provenance.guarded_eval(head + LOOP)),
        _markdown("## 6. Timing summary"),
        _code(SUMMARY_CELL),
    ]
    cells[1]['source'] += '\nSOURCE_PROVENANCE = ' + repr(notebook_provenance.source_record(
        [Path(__file__), Path(OFFICIAL), Path(PACKAGE), Path(SPLIT)],
        [c['source'] for c in cells if c['cell_type'] == 'code']))
    for cell in cells:
        if cell["cell_type"] == "code":
            ast.parse(cell["source"])
    return {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repeat-id", default=None, help="trial label; defaults to a unique runtime ID")
    ap.add_argument("--limit", type=int, default=None, help="run only the first N tasks of the set")
    ap.add_argument("--set", dest="task_set", choices=("dev", "unassigned"), default="dev",
                    help="dev: the 16-task dev split. unassigned: solvable tasks in neither split")
    ap.add_argument("--ids", default=None,
                    help="comma-separated task ids to run instead of a set; holdout ids are refused")
    ap.add_argument("--variant", choices=sorted(VARIANTS), default=None,
                    help="apply one named change to the bundle; default runs it as packaged")
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()
    ids = [i.strip() for i in args.ids.split(",") if i.strip()] if args.ids is not None else None
    nb = build(args.limit, args.task_set, ids, args.variant, args.repeat_id)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(nb, fh, indent=1)
        fh.write("\n")
    print(f"wrote {os.path.relpath(args.out, ROOT)}  "
          f"({len(nb['cells'])} cells, set {'chosen' if ids else args.task_set}, limit {args.limit}, "
          f"variant {args.variant})")


if __name__ == "__main__":
    main()
