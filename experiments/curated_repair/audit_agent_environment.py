#!/usr/bin/env python3
"""Prepare and audit phase-one inputs using the real harness helpers, without inference."""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import hashlib
import json
import shlex
import shutil
import subprocess
from pathlib import Path

from isolation_inputs import agent_task, archive_inventory

TARGETS = {"tomlkit_610": "tomlkit", "click_3769": "click", "structlog_786": "structlog",
           "arrow_1201": "arrow", "black_5487": "black", "werkzeug_3110": "werkzeug"}

PRUNE_SCRIPT = '''import importlib.metadata as md, importlib.util, pathlib, re, subprocess, sys
target = sys.argv[1]
normalize = lambda s: re.sub(r"[-_.]+", "-", s).lower()
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", target], check=True)
for root in [pathlib.Path("/wheels"), pathlib.Path("/root/.cache/pip")]:
    if root.exists():
        for p in root.rglob("*.whl"):
            if normalize(p.name.split("-")[0]) == normalize(target):
                p.unlink()
assert importlib.util.find_spec(target) is None, "target still importable before snapshot"
assert not any(normalize(d.metadata.get("Name", "")) == normalize(target) for d in md.distributions())
'''


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def command(argv: list[str], log: Path | None = None) -> str:
    result = subprocess.run(argv, capture_output=True, text=True, timeout=180)
    if log:
        log.write_text(result.stdout + "\nSTDERR:\n" + result.stderr)
    if result.returncode:
        raise RuntimeError(f"{argv[0]} failed ({result.returncode}); see {log}")
    return result.stdout


def clean_image(task_id: str, target: str, out: Path) -> tuple[str, str]:
    parent = "gemma-external-control-asyncio:20261031" if target == "structlog" else "gemma-external-control:20261031"
    parent_id = json.loads(command(["docker", "image", "inspect", parent]))[0]["Id"]
    # Pin a local immutable alias so a concurrent retag of the parent cannot change this build.
    alias = f"gemma-isolation-parent-{target}:20261031"
    command(["docker", "tag", parent_id, alias])
    context = out / "images" / task_id
    context.mkdir(parents=True)
    (context / "prune.py").write_text(PRUNE_SCRIPT)
    (context / "Dockerfile").write_text(f"FROM {alias}\nCOPY prune.py /tmp/prune.py\n"
                                       f"RUN python /tmp/prune.py {target}\n")
    tag = f"gemma-agent-clean-{target}:20261031"
    command(["docker", "build", "--platform", "linux/amd64", "--network", "none", "-t", tag,
             str(context)], context / "build.log")
    inspection = json.loads(command(["docker", "image", "inspect", tag]))[0]
    (context / "image.json").write_text(json.dumps(inspection, indent=2) + "\n")
    return inspection["Id"], parent_id


async def audit_one(row: dict, archive: Path, inventory: dict, image: str, out: Path,
                    control_data: Path, bundle: Path, private_source: Path) -> dict:
    from adk_submission import ModelRegistry
    from swegemma.config import EvalConfig
    from swegemma.evaluate import Evaluator
    from swegemma.models import Task
    from swegemma.harness.agent_runner import build_agent_prompt
    from swegemma.harness import container_setup as setup
    from swegemma.sandbox import sandbox_start, sandbox_stop, sandbox_exec

    tid, target = row["instance_id"], TARGETS[row["instance_id"]]
    safe = agent_task(row)
    task = Task(**safe)
    assert not task.patch and not task.test_patch and not task.FAIL_TO_PASS
    config = EvalConfig(tasks_path=out / "agent-inputs/tasks.jsonl",
                        snapshots_dir=out / "agent-inputs/snapshots", results_dir=out / "scratch" / tid,
                        submission_dir=bundle, models=ModelRegistry(), sandbox="docker", image=image,
                        wheels_dir=control_data / "wheels", timeout_seconds=120, verbose=False)
    evaluator = Evaluator(config)
    cid = await sandbox_start(evaluator.docker)

    async def run(cmd: str):
        result = await sandbox_exec(evaluator.docker, cid, cmd, timeout=120)
        if result.exit_code:
            raise RuntimeError(f"audit command failed for {tid}: {result.stderr or result.stdout}")
        return result.stdout.strip()

    try:
        inspection = json.loads(command(["docker", "inspect", cid]))[0]
        contract = inspection["HostConfig"]
        assert contract["NetworkMode"] == "none" and contract["Memory"] == 4294967296
        assert contract["CpuPeriod"] and contract["CpuQuota"] / contract["CpuPeriod"] == 2
        assert not inspection["Mounts"], "unexpected host volume mount"
        await asyncio.to_thread(setup.setup_container_wheels, evaluator.docker, cid, config)
        await asyncio.to_thread(setup.extract_snapshot, evaluator.docker, cid, archive)
        refs = (await run("cd /workspace && git rev-list --all")).splitlines()
        assert set(refs) == {row["base_commit"]}, "snapshot exposes other commits"
        # Only check existence; do not copy solution commits or patch text into the container.
        fixed = await sandbox_exec(evaluator.docker, cid,
                                   "cd /workspace && git cat-file -e " + shlex.quote(row["fix_commit"] + "^{commit}"))
        assert fixed.exit_code != 0, "reference commit object is agent-accessible"
        await asyncio.to_thread(setup.setup_git_exclude, evaluator.docker, cid)
        await asyncio.to_thread(setup.install_editable_package, evaluator.docker, cid)
        await asyncio.to_thread(setup.install_test_dependencies, evaluator.docker, cid, task.repo, config=config)
        await asyncio.to_thread(setup.setup_workspace_test_config, evaluator.docker, cid, repo=task.repo)
        await asyncio.to_thread(setup.setup_baseline_commit, evaluator.docker, cid, "baseline")
        # Source and existing test bytes must match the archived pre-fix tree.
        paths = sorted(set(row["source_files"] + row["test_files"]))
        expected = {p: inventory.get(p) for p in paths}
        probe = f'''import hashlib, importlib, json, pathlib, sys
target = {target!r}
module = importlib.import_module(target)
origin = str(pathlib.Path(module.__file__).resolve())
workspace = pathlib.Path("/workspace").resolve()
files = {{}}
for name in {paths!r}:
    p = workspace / name
    files[name] = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
copies = []
for name in sys.path:
    root = pathlib.Path(name)
    if "site-packages" in name and root.is_dir():
        copies.extend(str(p) for p in root.rglob(target + "/__init__.py")
                      if not p.resolve().is_relative_to(workspace))
wheels = [str(p) for root in [pathlib.Path("/wheels"), pathlib.Path("/root/.cache/pip")]
          if root.exists() for p in root.rglob("*.whl")
          if p.name.split("-")[0].lower().replace("_", "-") == target]
print(json.dumps({{"origin": origin, "files": files, "alternate_package_copies": copies,
                  "target_wheels": wheels, "private_source_accessible": pathlib.Path({str(private_source)!r}).exists()}}))
'''
        observed = json.loads(await run("python3 -c " + shlex.quote(probe)))
        assert Path(observed["origin"]).is_relative_to("/workspace"), observed["origin"]
        assert observed["files"] == expected, "pre-fix source/test bytes changed during setup"
        assert not observed["alternate_package_copies"], observed["alternate_package_copies"]
        assert not observed["target_wheels"] and not observed["private_source_accessible"]
        sentinel_gold, sentinel_tests = "AUDIT_FORBIDDEN_GOLD_20261101", "AUDIT_FORBIDDEN_TESTS_20261101"
        prompt = build_agent_prompt(task, config, workspace_tree="(base snapshot only)")
        probe_task = dataclasses.replace(task, patch=sentinel_gold, test_patch=sentinel_tests)
        probe_prompt = build_agent_prompt(probe_task, config, workspace_tree="(base snapshot only)")
        assert sentinel_gold not in probe_prompt and sentinel_tests not in probe_prompt
        assert set(safe) == {"instance_id", "repo", "base_commit", "problem_statement", "hints_text"}
        (out / "evidence" / f"{tid}-initial-prompt.txt").write_text(prompt)
        return {"instance_id": tid, "passed": True, "image_id": image, "pre_setup_commits": refs,
                "reference_commit_available": False, "no_host_mounts": True, "runtime": observed,
                "source_test_hashes": expected, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "snapshot_sha256": digest(archive), "agent_task_keys": sorted(safe),
                "note": "Docker phase-one preparation only; not a Kaggle subprocess isolation claim."}
    finally:
        await sandbox_stop(evaluator.docker, cid)


async def prepare_and_audit(preflight: Path, out: Path) -> None:
    source = preflight / "prepared-v2"
    manifest = json.loads((source / "source_manifest.json").read_text())
    for name, expected in manifest["output_file_sha256"].items():
        assert digest(source / name) == expected, f"input manifest mismatch: {name}"
    rows = [json.loads(s) for s in (source / "pilot-tasks.jsonl").read_text().splitlines()]
    assert len(rows) == 6 and set(TARGETS) == {r["instance_id"] for r in rows}
    inventories = {}
    for row in rows:
        path = preflight / "pilot-control-data/snapshots" / (row["instance_id"] + ".tgz")
        inventory = archive_inventory(path)
        forbidden = {hashlib.sha256(row[k].encode()).hexdigest() for k in ("patch", "test_patch")}
        assert not (set(inventory.values()) & forbidden), "reference patch file in base snapshot"
        inventories[row["instance_id"]] = inventory
    out.mkdir(parents=True, exist_ok=False)
    inputs = out / "agent-inputs"; (inputs / "snapshots").mkdir(parents=True)
    (inputs / "sandbox").mkdir()
    shutil.copy2(preflight / "pilot-control-data/sandbox/setup.py", inputs / "sandbox/setup.py")
    (out / "evidence").mkdir()
    (inputs / "tasks.jsonl").write_text("".join(json.dumps(agent_task(r)) + "\n" for r in rows))
    bundle = out / "bundle"; bundle.mkdir()
    import zipfile
    with zipfile.ZipFile(preflight / "reference-agent/submission.zip") as z:
        # Frozen bundle filenames are fixed and already verified in the prior milestone.
        assert set(z.namelist()) == {"agent.yaml", "configs/sampling.yaml", "eval_config.yaml", "prompts/system.md"}
        z.extractall(bundle)
    results = []
    for row in rows:
        tid = row["instance_id"]
        src = preflight / "pilot-control-data/snapshots" / (tid + ".tgz")
        dest = inputs / "snapshots" / src.name; shutil.copy2(src, dest)
        try:
            image, parent = clean_image(tid, TARGETS[tid], out)
            result = await audit_one(row, dest, inventories[tid], image, out,
                                     preflight / "pilot-control-data", bundle,
                                     preflight / "source/data/tasks.jsonl")
            result["parent_image_id"] = parent
        except Exception as exc:
            result = {"instance_id": tid, "passed": False, "error": f"{type(exc).__name__}: {exc}"}
        results.append(result)
        (out / "audit.json").write_text(json.dumps({"model_inference_launched": False, "results": results}, indent=2) + "\n")
        print(f"{tid}: {'PASS' if result['passed'] else result['error']}", flush=True)
    if not all(r["passed"] for r in results):
        raise RuntimeError("agent-input isolation audit did not pass for every pilot task")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(prepare_and_audit(args.preflight.resolve(), args.out.resolve()))


if __name__ == "__main__":
    main()
