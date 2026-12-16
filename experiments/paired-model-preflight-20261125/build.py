"""Build offline, private Kaggle preflights for two proposed Gemma bundles."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import build_bundle_run_notebook as runner
import notebook_provenance as provenance


V6 = ROOT / "experiments/public-v6-verbatim/gemma-4-baseline-lb-0-24.ipynb"
METADATA = ROOT / "evidence/official-kernel-metadata.json"
TASK_IDS = ["rich_3905", "fastapi_13537", "rich_3061", "fastapi_14306"]
ARMS = {
    "v6-31b": ("31b", "4.5", 28),
    "v6-12b": ("12b", "5", 40),
}
STARTUP_OVERRIDE = '{"architectures": ["Gemma4ForCausalLM"], "model_type": "gemma4"}'
SESSION_LIMIT_SECONDS = 50 * 60


def bundle_cell(size: str, minutes: str, calls: int) -> str:
    # Read the public notebook's literal payload without executing its cells.
    source = runner._cells(str(V6))[1]["source"]
    assignment, = [node for node in ast.parse(source).body if isinstance(node, ast.Assign)
                   and any(isinstance(name, ast.Name) and name.id == "FILES"
                           for name in node.targets)]
    argument, = assignment.value.args
    files = json.loads(ast.literal_eval(argument))
    replace = provenance.replace_once
    files["agent.yaml"] = replace(files["agent.yaml"], "gemma-4-31b-it-qat-w4a16-ct",
                                  f"gemma-4-{size}-it-qat-w4a16-ct")
    files["eval_config.yaml"] = replace(files["eval_config.yaml"], "max_time_minutes: 8",
                                         f"max_time_minutes: {minutes}")
    files["eval_config.yaml"] = replace(files["eval_config.yaml"], "max_tool_calls: 28",
                                         f"max_tool_calls: {calls}")
    files["prompts/system.md"] = replace(files["prompts/system.md"],
                                          "28 tool calls and 8 minutes in total",
                                          f"{calls} tool calls and {minutes} minutes in total")
    encoded = ast.get_source_segment(source, argument)
    return replace(source, encoded, repr(json.dumps(files)))


def timed_task_loop() -> str:
    loop = runner.LOOP
    replace = provenance.replace_once
    loop = replace(loop, "        _t0 = time.perf_counter()\n        try:",
                   "        _phase1['start_ns'] = time.time_ns()\n"
                   "        _t0 = time.perf_counter()\n        try:")
    loop = replace(loop, "            _phase1['seconds'] = time.perf_counter() - _t0",
                   "            _phase1['seconds'] = time.perf_counter() - _t0\n"
                   "            _phase1['end_ns'] = time.time_ns()")
    loop = replace(loop, "'repeat_id', 'task_ids_sha256']",
                   "'repeat_id', 'task_ids_sha256', 'start_ns', 'end_ns', "
                   "'phase1_start_ns', 'phase1_end_ns']")
    loop = replace(loop, "        result = run_sync(",
                   "        task_start_ns = time.time_ns()\n        result = run_sync(")
    return replace(loop, "            'instance_id': task.instance_id,",
                   "            'start_ns': task_start_ns,\n"
                   "            'end_ns': time.time_ns(),\n"
                   "            'phase1_start_ns': _phase1.get('start_ns', ''),\n"
                   "            'phase1_end_ns': _phase1.get('end_ns', ''),\n"
                   "            'instance_id': task.instance_id,")


def build(arm: str) -> tuple[dict, dict, str]:
    size, minutes, calls = ARMS[arm]
    package = bundle_cell(size, minutes, calls)
    metadata = json.loads(METADATA.read_text())
    metadata.update(model_sources=[f"google/gemma-4/Other/gemma-4-{size}-it-qat-w4a16-ct/2"],
                    is_private=True, enable_internet=False)
    metadata.pop("id_no", None)
    official = runner.official_cells()
    replace = provenance.replace_once
    serve = official[runner.OFFICIAL_VLLM].replace("gemma-4-31b-it", f"gemma-4-{size}-it")
    serve = replace(serve, "    startup_timeout=60 * 20,", "    startup_timeout=60 * 12,")
    if size == "12b":
        serve = replace(serve, "    tensor_parallel_size=tp_size,",
                        f"    tensor_parallel_size=tp_size,\n"
                        f"    extra_args={['--hf-overrides', STARTUP_OVERRIDE]!r},")
    serve = replace(serve, "server_instance.start()", provenance.before_server(
        working="WORKING_DIR", data="DATA_DIR", wheelhouse="WHEELHOUSE_DIR",
        task_ids="[t.instance_id for t in RUN_TASKS]", server="server_instance",
        budgets="__import__('yaml').safe_load((AGENT_DIR / 'eval_config.yaml').read_text())"))
    evaluator, separator, _ = official[runner.OFFICIAL_EVAL].partition(runner.EVAL_SPLIT_AT)
    if not separator:
        raise ValueError("Missing official evaluator setup")
    evaluator = replace(evaluator, "results_dir=WORKING_DIR / 'results'",
                        "results_dir=EVAL_DIR / 'harness-results'")
    guarded = provenance.guarded_eval(evaluator + timed_task_loop() + "\n" + runner.SUMMARY_CELL)
    guarded = "try:\n" + "\n".join("    " + line if line else "" for line in guarded.splitlines())
    guarded += "\nfinally:\n    server_instance.stop()\n"
    codes = [runner.constants_cell(None, ids=TASK_IDS, repeat_id=f"nov25-{arm}"),
             official[runner.OFFICIAL_INSTALL], runner.VERSIONS_CELL,
             package, "BUNDLE_HASH = hashlib.sha256(zip_path.read_bytes()).hexdigest()[:12]",
             runner.TASKS_CELL, provenance.module_cell(),
             runner.VLLM_PREFIX + serve + runner.VLLM_SUFFIX, guarded]
    codes[0] += "\nSOURCE_PROVENANCE = " + repr(provenance.source_record(
        [Path(__file__), V6, METADATA, Path(runner.OFFICIAL), Path(runner.__file__)], codes))
    cells = [runner._markdown(f"# Paired preflight {arm}\n\n"
                              "Private development evaluation on four fixed public tasks. "
                              "The timestamps are imported into a local MLflow store after execution.\n")]
    for index, code in enumerate(codes):
        ast.parse(code)
        cells.append(dict(runner._code(code), id=f"paired-{index}"))
    cells[0]["id"] = "paired-intro"
    return ({"nbformat": 4, "nbformat_minor": 5, "cells": cells,
             "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                         "name": "python3"}}}, metadata, package)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for arm in ARMS:
        notebook, metadata, package = build(arm)
        path = args.out / f"{arm}.ipynb"
        path.write_text(json.dumps(notebook, indent=1) + "\n")
        metadata.update(code_file=path.name, id=f"doozyguy/gemma4-{arm}-paired-20261125",
                        title=f"Gemma4 {arm} paired 20261125")
        (args.out / f"{arm}-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        (args.out / f"{arm}-package.ipynb").write_text(json.dumps(dict(notebook, cells=[
            dict(runner._code("from pathlib import Path\nimport json, zipfile, hashlib\n" + package),
                 id="package")]), indent=1) + "\n")
        print(path, hashlib.sha256(path.read_bytes()).hexdigest(), SESSION_LIMIT_SECONDS)


if __name__ == "__main__":
    main()
