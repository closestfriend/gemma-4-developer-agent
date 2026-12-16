#!/usr/bin/env python3
"""Build private 4xL4 Kaggle evaluation notebooks on the 16-task split-v2 dev set.

Arms locked before GPU execution:
1. calls40-ref: Exact frozen eval/submission-2026-10-22/submission.zip (content hash 4d79be90ffd0,
   scored 0.20 in submission 57497335; 8 min / 40 calls / 80 turns / 240 s).
2. v6r-31b: Repaired 31B v6 candidate (6.0 min / 34 calls / 80 turns / 240 s) fixing the three
   trace-verified failure mechanisms found in review:
   - /tmp write_file path-traversal loop (fastapi_13537, 12B rich_3905): clarify read_file,
     edit_file, and write_file only accept /workspace paths; forbid scratch files and use inline
     python3 -c via run_command when needed.
   - Post-BudgetExceeded spin / missing submit_patch (fastapi_14306 & 57973136 12h timeout):
     submit_patch is free; if <= 1 tool calls remain or BudgetExceeded occurs, call submit_patch
     immediately (even if patch_size == 0) without running git status or drafting code.
   - Protected config list & concise thoughts: add pyproject.toml, setup.cfg, tox.ini to
     protected paths; forbid drafting code blocks in thoughts; note that a passing pre-edit repro
     is not reproducing the bug.
3. v6-31b-frozen: Exact frozen eval/paired-model-preflight-20261125/v6-31b-submission.zip
   (content hash 0a2eb7f2e567; 4.5 min / 28 calls / 80 turns / 240 s), preserved for reference.

Quota optimization:
The Nov 25 preflight spent 571s (9.5 min of 4xL4 wall clock = 19 min of 2x quota) hashing 40 GB
of read-only /kaggle/input weights and tarballs before starting vLLM. Here RunManifest hashes
tasks.jsonl, the full wheelhouse, and model/config.json in ~3s, and records a fast file-size
inventory of MODEL_PATH and DATA_DIR (<0.5s), saving ~9.5 min of 4xL4 GPU time per session.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import build_bundle_run_notebook as runner  # noqa: E402
import notebook_provenance as provenance  # noqa: E402

CALLS40_ZIP = ROOT / "eval/submission-2026-10-22/submission.zip"
CALLS40_EDITFIX_ZIP = ROOT / "eval/calls40-editfix-20261130/calls40-editfix-submission.zip"
V6_FROZEN_ZIP = ROOT / "eval/paired-model-preflight-20261125/v6-31b-submission.zip"
V6_VERBATIM_NB = ROOT / "experiments/public-v6-verbatim/gemma-4-baseline-lb-0-24.ipynb"
METADATA = ROOT / "evidence/official-kernel-metadata.json"
SPLIT = ROOT / "devharness/split.json"

# 106 minutes hard session cap: safely inside our 114.0m pre-refresh 4xL4 quota window
# and inside the post-refresh 180.0m window.
DEFAULT_SESSION_TIMEOUT_SECONDS = 106 * 60


def bundle_digest(files: dict[str, bytes | str]) -> str:
    digest = hashlib.sha256()
    for name in sorted(files):
        raw = files[name].encode("utf-8") if isinstance(files[name], str) else files[name]
        digest.update(name.encode("utf-8") + b"\0" + raw + b"\0")
    return digest.hexdigest()


def read_zip_files(zip_path: Path) -> dict[str, str]:
    with zipfile.ZipFile(zip_path, "r") as zf:
        assert zf.testzip() is None, f"corrupt archive: {zip_path}"
        return {name: zf.read(name).decode("utf-8") for name in sorted(zf.namelist())
                if not name.endswith("/")}


def build_v6r_files() -> dict[str, str]:
    source = runner._cells(str(V6_VERBATIM_NB))[1]["source"]
    assignment, = [node for node in ast.parse(source).body if isinstance(node, ast.Assign)
                   and any(isinstance(name, ast.Name) and name.id == "FILES"
                           for name in node.targets)]
    argument, = assignment.value.args
    files: dict[str, str] = json.loads(ast.literal_eval(argument))
    rep = provenance.replace_once

    # 1. Budgets: 6.0 min (360s) retains 19/19 budget-fit solves and cuts 120s off 8-min timeouts;
    #    34 tool calls gives +6 calls over 28 while saving 6 calls vs calls-40.
    files["eval_config.yaml"] = rep(files["eval_config.yaml"], "max_time_minutes: 8",
                                    "max_time_minutes: 6.0")
    files["eval_config.yaml"] = rep(files["eval_config.yaml"], "max_tool_calls: 28",
                                    "max_tool_calls: 34")

    p = files["prompts/system.md"]
    p = rep(
        p,
        "- 28 tool calls and 8 minutes in total. When either runs out, the working tree is graded as it is. An edit that exists counts, even if you never call `submit_patch`. An unedited tree always scores zero.",
        "- 34 tool calls and 6.0 minutes in total. Keep internal reasoning brief (2-4 sentences per turn; never draft code blocks in thoughts). When either limit runs out, the working tree is graded as it is.",
    )
    p = rep(
        p,
        "- Never create, modify or delete test files (`test_*.py`, `*_test.py`, anything under `tests/`, `pytest.ini`, `conftest.py`). This is an automatic failure.",
        "- Never create, modify or delete test or runner config files (`test_*.py`, `*_test.py`, anything under `tests/`, `pytest.ini`, `conftest.py`, `pyproject.toml`, `setup.cfg`, `tox.ini`). Edits there are stripped or fail grading.",
    )
    p = rep(
        p,
        "- Scratch files go in /tmp only. Any file left under /workspace becomes part of the graded patch.",
        "- Never create scratch files. `read_file`, `edit_file` and `write_file` ONLY accept paths inside `/workspace` and fail with an error on `/tmp` paths. Any file left under `/workspace` pollutes the graded patch.",
    )
    p = rep(
        p,
        "- Calls 13-20: verify and correct.\n- Call 20 onward: no new exploration. Check, fix, submit.\n- Always finish with `git status --short && git diff` followed by `submit_patch`.",
        "- Calls 13-24: verify and correct.\n"
        "- Call 25 onward: no new exploration. Check, fix, submit.\n"
        "- `submit_patch` is free (does not count toward the 34-call limit). When at least 2 calls remain, finish with `git status --short && git diff` followed by `submit_patch`. If 0 or 1 tool calls remain, or any tool returns `BudgetExceeded`, call `submit_patch` IMMEDIATELY without calling `run_command` or `edit_file`.",
    )
    p = rep(
        p,
        "- If the issue includes a code snippet that reproduces the problem, you may run it once with python -c (one call, never create a file) to see the real error.",
        "- If the issue includes a code snippet that reproduces the problem, you may run it once with `python3 -c` via `run_command` (never `write_file`). If a snippet passes before your edit, it is not reproducing the issue—check the existing test file for that feature instead.",
    )
    p = rep(
        p,
        "- Call `submit_patch`. Confirm `patch_size > 0` and `files_changed > 0`. If either is 0, you have not edited anything. Edit now and submit again.",
        "- Call `submit_patch`. If `patch_size == 0` AND you still have tool calls remaining, edit the source file now and call `submit_patch` again. If 0 tool calls remain (`BudgetExceeded`), do NOT retry blocked tools—end immediately after `submit_patch`.",
    )
    assert "{" not in p and "}" not in p, "ADK template braces must not appear in system.md"
    files["prompts/system.md"] = p
    return files


def arm_files(arm: str) -> tuple[dict[str, str], str]:
    if arm == "calls40-ref":
        files = read_zip_files(CALLS40_ZIP)
        digest = bundle_digest(files)
        assert digest.startswith("4d79be90ffd0"), f"unexpected calls-40 digest: {digest}"
        return files, digest
    if arm == "calls40-editfix":
        files = read_zip_files(CALLS40_EDITFIX_ZIP)
        digest = bundle_digest(files)
        assert digest.startswith("8d0352233d60"), f"unexpected calls40-editfix digest: {digest}"
        return files, digest
    if arm == "v6-31b-frozen":
        files = read_zip_files(V6_FROZEN_ZIP)
        digest = bundle_digest(files)
        assert digest.startswith("0a2eb7f2e567"), f"unexpected v6-31b digest: {digest}"
        return files, digest
    if arm == "v6r-31b":
        files = build_v6r_files()
        return files, bundle_digest(files)
    raise ValueError(f"unknown arm: {arm!r}")


def package_cell_code(files: dict[str, str], expected_digest: str) -> str:
    payload = json.dumps(files, sort_keys=True)
    return (
        "import hashlib, json, shutil, zipfile\n"
        "from pathlib import Path\n\n"
        f"FILES = json.loads({payload!r})\n"
        f"EXPECTED_BUNDLE_SHA256 = {expected_digest!r}\n"
        "assert '{' not in FILES['prompts/system.md'] and '}' not in FILES['prompts/system.md']\n"
        "out = Path('/kaggle/working') if Path('/kaggle/working').is_dir() else Path.cwd()\n"
        "zip_path = out / 'submission.zip'\n"
        "with zipfile.ZipFile(zip_path, 'w') as zf:\n"
        "    for name, content in sorted(FILES.items()):\n"
        "        info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))\n"
        "        info.compress_type = zipfile.ZIP_DEFLATED\n"
        "        info.external_attr = 0o100644 << 16\n"
        "        zf.writestr(info, content.encode('utf-8'))\n"
        "_digest = hashlib.sha256()\n"
        "with zipfile.ZipFile(zip_path) as zf:\n"
        "    assert zf.testzip() is None and set(zf.namelist()) == set(FILES)\n"
        "    for _n in sorted(zf.namelist()):\n"
        "        _digest.update(_n.encode('utf-8') + b'\\0' + zf.read(_n) + b'\\0')\n"
        "assert _digest.hexdigest() == EXPECTED_BUNDLE_SHA256, (\n"
        "    f'bundle content hash mismatch: {_digest.hexdigest()} != {EXPECTED_BUNDLE_SHA256}')\n"
        "BUNDLE_HASH = _digest.hexdigest()[:12]\n"
        "ZIP_SHA256 = hashlib.sha256(zip_path.read_bytes()).hexdigest()\n"
        "print('Submission:', zip_path)\n"
        "print('Bundle content hash:', BUNDLE_HASH)\n"
        "print('ZIP SHA-256:', ZIP_SHA256)\n"
    )


def fast_before_server() -> str:
    """Create RunManifest hashing tasks.jsonl, wheelhouse, and model config (~3s vs 571s)."""
    return """
# Inventory inputs before inference without burning 9.5 min of 4xL4 quota reading 40 GB over FUSE.
from dataclasses import asdict

def _fast_dir_stat(root: Path) -> dict:
    entries = sorted(p for p in Path(root).rglob('*') if p.is_file())
    h = hashlib.sha256()
    total_bytes = 0
    for p in entries:
        rel = p.relative_to(root).as_posix()
        sz = p.stat().st_size
        total_bytes += sz
        h.update(f'{rel}:{sz}\\n'.encode('utf-8'))
    return {'path': str(root), 'file_count': len(entries), 'total_bytes': total_bytes,
            'listing_sha256': h.hexdigest()}

RUN_MANIFEST = RunManifest.create(
    output_root=WORKING_DIR / 'eval',
    task_ids=[t.instance_id for t in RUN_TASKS],
    bundle_dir=AGENT_DIR,
    input_roots={
        'tasks_jsonl': TASKS_PATH,
        'wheelhouse': WHEELHOUSE_DIR,
        'model_config': MODEL_PATH / 'config.json',
    },
    settings={
        'model_name': TARGET_MODEL_NAME,
        'model_mount': str(MODEL_PATH),
        'model_revision': MODEL_PATH.name,
        'model_stat': _fast_dir_stat(MODEL_PATH),
        'competition_data_stat': _fast_dir_stat(DATA_DIR),
        'dataset_revision': None,
        'wheelhouse_revision': None,
        'revision_note': 'fast stat inventory for 40GB mounts; full byte hashes for tasks_jsonl, wheelhouse, model_config, and bundle',
        'sandbox': 'subprocess',
        'budgets': __import__('yaml').safe_load((AGENT_DIR / 'eval_config.yaml').read_text()),
        'serving': asdict(vllm_cfg),
        'seed_policy': 'No seed override; unchanged bundle sampling and recorded serving defaults. Repeats are not deterministic.',
    },
    source=SOURCE_PROVENANCE,
    repeat_id=REPEAT_ID,
)
EVAL_DIR = RUN_MANIFEST.directory
print('Run artifacts:', EVAL_DIR)
print('Actual ordered task hash:', RUN_MANIFEST.data['task_ids_sha256'])
print(f'Manifest inventory time: {RUN_MANIFEST.data["hashing_seconds"]:.1f}s')
RUN_MANIFEST.checkpoint('starting_server')
_server_start = time.perf_counter()
try:
    server_instance.start()
except BaseException as _server_error:
    RUN_MANIFEST.checkpoint('failed', error=f'{type(_server_error).__name__}: {_server_error}')
    raise
RUN_MANIFEST.checkpoint('ready', server_startup_seconds=time.perf_counter() - _server_start)
"""


def timed_task_loop() -> str:
    loop = runner.LOOP
    rep = provenance.replace_once
    loop = rep(loop, "        _t0 = time.perf_counter()\n        try:",
               "        _phase1['start_ns'] = time.time_ns()\n"
               "        _t0 = time.perf_counter()\n        try:")
    loop = rep(loop, "            _phase1['seconds'] = time.perf_counter() - _t0",
               "            _phase1['seconds'] = time.perf_counter() - _t0\n"
               "            _phase1['end_ns'] = time.time_ns()")
    loop = rep(loop, "'repeat_id', 'task_ids_sha256']",
               "'repeat_id', 'task_ids_sha256', 'start_ns', 'end_ns', "
               "'phase1_start_ns', 'phase1_end_ns']")
    loop = rep(loop, "        result = run_sync(",
               "        task_start_ns = time.time_ns()\n        result = run_sync(")
    return rep(loop, "            'instance_id': task.instance_id,",
               "            'start_ns': task_start_ns,\n"
               "            'end_ns': time.time_ns(),\n"
               "            'phase1_start_ns': _phase1.get('start_ns', ''),\n"
               "            'phase1_end_ns': _phase1.get('end_ns', ''),\n"
               "            'instance_id': task.instance_id,")


def build_arm_notebook(
    arm: str,
    *,
    limit: int | None = None,
    ids: list[str] | None = None,
    repeat_tag: str = "nov27-split2",
) -> tuple[dict, dict, dict[str, str], str]:
    files, expected_digest = arm_files(arm)
    pkg_code = package_cell_code(files, expected_digest)
    metadata = json.loads(METADATA.read_text(encoding="utf-8"))
    metadata.update(
        model_sources=["google/gemma-4/Other/gemma-4-31b-it-qat-w4a16-ct/2"],
        is_private=True,
        enable_internet=False,
    )
    metadata.pop("id_no", None)

    official = runner.official_cells()
    rep = provenance.replace_once
    serve = rep(official[runner.OFFICIAL_VLLM], "    startup_timeout=60 * 20,",
                "    startup_timeout=60 * 12,")
    serve = rep(serve, "server_instance.start()", fast_before_server())

    evaluator, separator, _ = official[runner.OFFICIAL_EVAL].partition(runner.EVAL_SPLIT_AT)
    if not separator:
        raise ValueError("Missing official evaluator setup")
    evaluator = rep(evaluator, "results_dir=WORKING_DIR / 'results'",
                    "results_dir=EVAL_DIR / 'harness-results'")
    guarded = provenance.guarded_eval(evaluator + timed_task_loop() + "\n" + runner.SUMMARY_CELL)
    guarded = "try:\n" + "\n".join("    " + line if line else "" for line in guarded.splitlines())
    guarded += "\nfinally:\n    server_instance.stop()\n"

    repeat_id = f"{repeat_tag}-{arm}"
    task_set = "dev" if ids is None else "chosen"
    codes = [
        runner.constants_cell(limit, task_set=task_set, ids=ids, repeat_id=repeat_id),
        official[runner.OFFICIAL_INSTALL],
        runner.VERSIONS_CELL,
        pkg_code,
        runner.TASKS_CELL,
        provenance.module_cell(),
        runner.VLLM_PREFIX + serve + runner.VLLM_SUFFIX,
        guarded,
    ]
    tracked_sources = [
        Path(__file__),
        CALLS40_ZIP,
        V6_FROZEN_ZIP,
        V6_VERBATIM_NB,
        METADATA,
        SPLIT,
        Path(runner.OFFICIAL),
        Path(runner.__file__),
    ]
    codes[0] += "\nSOURCE_PROVENANCE = " + repr(provenance.source_record(tracked_sources, codes))

    cells = [
        dict(
            runner._markdown(
                f"# Split-v2 paired evaluation: `{arm}`\n\n"
                f"Bundle content fingerprint: `{expected_digest[:12]}`. "
                "Private 4xL4 evaluation on predeclared public development tasks.\n"
            ),
            id="split2-intro",
        )
    ]
    for index, code in enumerate(codes):
        ast.parse(code)
        cells.append(dict(runner._code(code), id=f"split2-{index}"))

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
    }
    return nb, metadata, files, expected_digest


def write_deterministic_zip(zip_path: Path, files: dict[str, str]) -> str:
    with zipfile.ZipFile(zip_path, "w") as zf:
        for name, content in sorted(files.items()):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            zf.writestr(info, content.encode("utf-8"))
    with zipfile.ZipFile(zip_path) as zf:
        assert zf.testzip() is None and set(zf.namelist()) == set(files)
    return hashlib.sha256(zip_path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True, help="output directory for built artifacts")
    ap.add_argument("--arms", default="calls40-ref,v6r-31b,v6-31b-frozen",
                    help="comma-separated arms to build")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ids", default=None)
    ap.add_argument("--repeat-tag", default="nov27-split2")
    args = ap.parse_args()

    ids = [i.strip() for i in args.ids.split(",") if i.strip()] if args.ids else None
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_summary = {}
    for arm in arms:
        nb, metadata, files, expected_digest = build_arm_notebook(
            arm, limit=args.limit, ids=ids, repeat_tag=args.repeat_tag
        )
        suffix = f"-limit{args.limit}" if args.limit else ("-subset" if ids else "")
        nb_path = out_dir / f"{arm}{suffix}.ipynb"
        nb_path.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")

        slug_name = f"gemma4-{arm}{suffix}-20261127"
        metadata.update(
            code_file=nb_path.name,
            id=f"doozyguy/{slug_name}",
            title=f"Gemma4 {arm}{suffix} 20261127",
        )
        meta_path = out_dir / f"{arm}{suffix}-metadata.json"
        meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

        zip_path = out_dir / f"{arm}-submission.zip"
        zip_sha = write_deterministic_zip(zip_path, files)

        pkg_nb = dict(
            nb,
            cells=[
                dict(
                    runner._markdown(
                        f"# CPU Packaging Notebook: `{arm}`\n\n"
                        f"Bundle content hash: `{expected_digest[:12]}` · "
                        f"Deterministic ZIP SHA-256: `{zip_sha}`\n"
                    ),
                    id="pkg-intro",
                ),
                dict(runner._code(package_cell_code(files, expected_digest)), id="pkg-code"),
            ],
        )
        pkg_path = out_dir / f"{arm}-package.ipynb"
        pkg_path.write_text(json.dumps(pkg_nb, indent=1) + "\n", encoding="utf-8")

        manifest_summary[arm] = {
            "notebook": str(nb_path.relative_to(ROOT)),
            "notebook_sha256": hashlib.sha256(nb_path.read_bytes()).hexdigest(),
            "package_notebook": str(pkg_path.relative_to(ROOT)),
            "bundle_content_sha256": expected_digest,
            "bundle_hash_12": expected_digest[:12],
            "deterministic_zip_sha256": zip_sha,
            "session_timeout_seconds": DEFAULT_SESSION_TIMEOUT_SECONDS,
        }
        print(f"{arm:15s} bundle={expected_digest[:12]} zip_sha={zip_sha[:16]}... nb={nb_path}")

    (out_dir / f"build-manifest{'-subset' if ids else ''}.json").write_text(
        json.dumps(manifest_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
