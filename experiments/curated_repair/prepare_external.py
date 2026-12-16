#!/usr/bin/env python3
"""Freeze metadata-only repository roles and private grading inputs; never run tasks."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _parse_records(raw: bytes) -> list[dict]:
    records, seen = [], set()
    for number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"line {number}: invalid JSON") from exc
        if not isinstance(row, dict):
            raise ValueError(f"line {number}: expected an object")
        task_id = row.get("instance_id")
        context = f"line {number} ({task_id!r})"
        if not isinstance(task_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", task_id):
            raise ValueError(f"{context}: unsafe or missing instance_id")
        if task_id in seen:
            raise ValueError(f"{context}: duplicate instance_id")
        seen.add(task_id)
        repo = row.get("repo")
        if not isinstance(repo, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
            raise ValueError(f"{context}: invalid owner/repo")
        if any(part in {".", ".."} for part in repo.split("/")):
            raise ValueError(f"{context}: repository path traversal")
        commit = row.get("base_commit")
        if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise ValueError(f"{context}: invalid base_commit")
        for field in ("problem_statement", "patch", "test_patch"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"{context}: missing {field}")
        if row.get("verified") is not True:
            raise ValueError(f"{context}: source verified flag must be true")
        nodes = row.get("fail_to_pass")
        if not isinstance(nodes, list) or not nodes or any(not isinstance(n, str) or not n.strip() for n in nodes):
            raise ValueError(f"{context}: missing fail_to_pass labels")
        records.append(row)
    if not records:
        raise ValueError("source contains no tasks")
    return records


def load_records(path: Path) -> list[dict]:
    return _parse_records(path.read_bytes())


def make_split(records: list[dict], seed: int = 20261031) -> dict:
    ids = [r["instance_id"] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate task IDs cannot be split")
    repos = sorted({r["repo"] for r in records}, key=lambda r: (sha256(f"{seed}:{r}".encode()), r))
    if len(repos) < 3:
        raise ValueError("need at least three repositories")
    exposed_repo = "python-poetry/tomlkit"
    if exposed_repo in repos:
        repos.remove(exposed_repo)
        repos.insert(0, exposed_repo)
    n_author = 11 if len(repos) == 21 else max(1, len(repos) // 2)
    n_dev = 5 if len(repos) == 21 else max(1, (len(repos) - n_author) // 2)
    groups = [repos[:n_author], repos[n_author:n_author + n_dev], repos[n_author + n_dev:]]
    roles = {
        name: {"repos": group, "task_ids": sorted(r["instance_id"] for r in records if r["repo"] in group)}
        for name, group in zip(("authoring", "development", "heldout"), groups)
    }
    assigned = [task for role in roles.values() for task in role["task_ids"]]
    if sorted(assigned) != sorted(ids) or len(assigned) != len(set(assigned)):
        raise ValueError("split does not cover every task exactly once")
    return {"version": 1, "seed": seed,
            "algorithm": "sha256(seed:repo), repo; tomlkit forced first due prior issue exposure; whole-repo partition",
            "roles": roles}


def _has_residual_failure(row: dict) -> bool:
    return "tests still failing after fix" in str(row.get("notes") or "")


def select_pilot(records: list[dict], split: dict, limit: int = 6) -> list[str]:
    role = split["roles"]["authoring"]
    repos = role["repos"]
    if isinstance(limit, bool) or not isinstance(limit, int) or not 0 < limit <= len(repos):
        raise ValueError("pilot size must be positive and no larger than authoring repo count")
    selected = []
    for repo in repos[:limit]:
        candidates = [r for r in records if r["repo"] == repo and r["instance_id"] in role["task_ids"]]
        if not candidates:
            raise ValueError(f"no authoring tasks for {repo}")
        chosen = min(candidates, key=lambda r: (_has_residual_failure(r),
                     sha256(f"{split['seed']}:{r['instance_id']}".encode()), r["instance_id"]))
        selected.append(chosen["instance_id"])
    return selected


def audit_records(records: list[dict]) -> dict:
    return {"task_count": len(records), "repo_count": len({r["repo"] for r in records}),
            "verified_count": sum(r.get("verified") is True for r in records),
            "missing_python_version_count": sum(not r.get("python_version") for r in records),
            "tasks_with_residual_failure": sorted(r["instance_id"] for r in records if _has_residual_failure(r)),
            "tasks_with_file_level_labels": sorted(r["instance_id"] for r in records
                                                    if any("::" not in n for n in r["fail_to_pass"])),
            "per_repo_counts": dict(sorted(Counter(r["repo"] for r in records).items())),
            "interpretation": "Source flags describe prior verification, not eligibility in our sandbox."}


def prepare(source: Path, expected_sha256: str, revision: str, out: Path,
            seed: int = 20261031, pilot_size: int = 6) -> dict:
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise ValueError("expected SHA-256 must be 64 lowercase hex characters")
    if not revision.strip():
        raise ValueError("revision must be nonempty")
    raw = source.read_bytes()
    if sha256(raw) != expected_sha256:
        raise ValueError("source SHA-256 mismatch")
    records = _parse_records(raw)  # Parse exactly the bytes just hashed.
    split = make_split(records, seed)
    pilot = select_pilot(records, split, pilot_size)
    lookup = {r["instance_id"]: r for r in records}
    # The harness accepts individual node IDs here, not file-level pytest selectors.
    # With an empty explicit list it derives required test functions from test_patch;
    # whole changed-test files still have to pass. Preserve source annotations verbatim.
    label_policy = {
        t: "explicit_source_nodes" if all("::" in n for n in lookup[t]["fail_to_pass"])
        else "test_patch_function_fallback_for_file_level_source_labels" for t in pilot
    }
    exports = [dict(lookup[t], FAIL_TO_PASS=list(lookup[t]["fail_to_pass"])
                    if label_policy[t] == "explicit_source_nodes" else []) for t in pilot]
    payloads = {
        "audit.json": json.dumps(audit_records(records), indent=2, sort_keys=True) + "\n",
        "split.json": json.dumps(split, indent=2, sort_keys=True) + "\n",
        "pilot-task-ids.json": json.dumps(pilot, indent=2) + "\n",
        "pilot-tasks.jsonl": "".join(json.dumps(r, sort_keys=True) + "\n" for r in exports),
    }
    manifest = {"sha256": expected_sha256, "revision": revision, "source_basename": source.name,
                "task_count": len(records), "repo_count": len({r["repo"] for r in records}),
                "purpose": "infrastructure_pilot_only", "model_inference_launched": False,
                "preparation_code_sha256": sha256(Path(__file__).read_bytes()),
                "verifier_label_policy": label_policy,
                "grading_input_warning": "Reference patches/test patches are private grading inputs, never agent-visible.",
                "output_file_sha256": {name: sha256(text.encode()) for name, text in payloads.items()}}
    out.mkdir(parents=True, exist_ok=False)  # Exclusive allocation after all validation.
    for name, text in payloads.items():
        (out / name).write_text(text, encoding="utf-8")
    (out / "source_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261031)
    parser.add_argument("--pilot-size", type=int, default=6)
    args = parser.parse_args(argv)
    try:
        manifest = prepare(args.source, args.expected_sha256, args.revision, args.out, args.seed, args.pilot_size)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"error: {exc}\n")
    print(f"Prepared {manifest['task_count']} tasks / {manifest['repo_count']} repositories at {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
