"""Stratified dev/held-out set selection for the gemma-4-developer-agent harness.

Runs on CPU against evidence/tasks.jsonl. No GPU, no model, no network.

The point of this module is that a leaderboard comparison is only meaningful if every
configuration is measured on the *same* tasks. So selection is deterministic given a
seed, and the split is written to disk with a content hash so you can prove two runs
saw identical task sets.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import statistics
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASKS = os.path.join(ROOT, "evidence", "tasks.jsonl")

REPO_PREFIX = {
    "fastapi/fastapi": "fastapi",
    "Textualize/rich": "rich",
    "psf/requests": "requests",
    "encode/httpx": "httpx",
}

# Repos too small to stratify on. httpx is a single task, so a "25% of the dev set"
# stratum would be one data point wearing a percentage costume.
SPARSE_REPOS = {"encode/httpx"}

DEF_RE = re.compile(r"^\+\s*(?:async\s+def|def|class)\s")
ANN_RE = re.compile(r"^\+\s*[A-Za-z_]\w*\s*:\s*\S")
DOCS_RE = re.compile(r"(^|/)docs_src/")


def load_tasks(path: str = TASKS) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def profile(task: dict) -> dict:
    """Derive cheap difficulty signals from the reference patch.

    These are proxies for difficulty, not difficulty. They are used only to spread the
    dev set across the range so that a config change is not silently measured on a
    uniformly easy or uniformly hard sample.
    """
    patch = task.get("patch") or ""
    files = re.findall(r"^--- a/(\S+)", patch, re.M)
    added = [ln for ln in patch.split("\n") if ln.startswith("+") and not ln.startswith("+++")]
    definitions = sum(1 for ln in added if DEF_RE.match(ln))
    annotated = sum(1 for ln in added if ANN_RE.match(ln))
    hunks = len(re.findall(r"^@@ ", patch, re.M))
    return {
        "instance_id": task["instance_id"],
        "repo": task["repo"],
        "base_commit": task["base_commit"],
        "n_files": len(files),
        "n_added": len(added),
        "n_definitions": definitions,
        "n_annotated_fields": annotated,
        "n_hunks": hunks,
        "touches_docs_src": bool(DOCS_RE.search(" ".join(files))),
        "targets_async": bool(re.search(r"^\+\s*async\s+def", patch, re.M)),
        "primary_file": files[0] if files else None,
        "problem_chars": len(task.get("problem_statement") or ""),
    }


def difficulty_bucket(p: dict) -> str:
    """Three buckets, cut on file count then added lines.

    Cut points come from the measured distribution: 70% of reference patches are
    single-file and the median single-file patch is 5 added lines, so 'multi-file' and
    'large' are both genuinely minority regimes worth deliberately oversampling.
    """
    if p["n_files"] == 1 and p["n_added"] <= 30:
        return "small"
    if p["n_files"] <= 3:
        return "medium"
    return "large"


def difficulty_score(p: dict) -> float:
    return (
        1.0 * p["n_files"]
        + min(p["n_added"], 500) / 50.0
        + 2.0 * p["touches_docs_src"]
        + 2.0 * p["targets_async"]
    )


def stratum_key(p: dict) -> tuple[str, str]:
    return (p["repo"], difficulty_bucket(p))


def select(
    tasks: list[dict],
    n_dev: int,
    n_holdout: int,
    seed: int,
    include_sparse: bool = False,
    allowed: set[str] | None = None,
    keep: list[str] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Round-robin across (repo, difficulty) strata so the dev set mirrors the corpus.

    Round-robin rather than proportional allocation on purpose: proportional would hand
    us a dev set that is 52% fastapi/small, which measures almost nothing when the
    interesting variance lives in the medium and large buckets.

    `allowed` restricts the pool (e.g. to tasks whose reference fix passes in our dev
    sandbox). `keep` puts given tasks first in the dev set, in their given order, so runs
    on an earlier split stay comparable on them; each kept task counts as its stratum's
    draw, so the fill stays balanced across strata.
    """
    keep = list(keep or [])
    profiles = [profile(t) for t in tasks]
    by_id = {p["instance_id"]: p for p in profiles}
    if allowed is not None and not set(keep) <= allowed:
        raise ValueError(f"kept tasks outside the allowed pool: {sorted(set(keep) - allowed)}")

    pools: dict[tuple[str, str], list[str]] = defaultdict(list)
    credits: Counter = Counter(stratum_key(by_id[i]) for i in keep)
    for p in profiles:
        if p["repo"] in SPARSE_REPOS and not include_sparse:
            continue
        if allowed is not None and p["instance_id"] not in allowed:
            continue
        if p["instance_id"] in keep:
            continue
        pools[stratum_key(p)].append(p["instance_id"])

    rng = random.Random(seed)
    for key in pools:
        pools[key].sort()
        rng.shuffle(pools[key])

    # A stratum's kept tasks stand in for its first rounds, so its own draws start later.
    order = sorted(set(pools) | set(credits),
                   key=lambda k: (-(len(pools.get(k, [])) + credits[k]), k))
    drawn: list[str] = list(keep)
    taken: Counter = Counter()
    depth = 0
    while len(drawn) < n_dev + n_holdout:
        progressed = False
        for key in order:
            if depth < credits[key]:
                progressed = True
                continue
            if len(pools.get(key, [])) > taken[key]:
                drawn.append(pools[key][taken[key]])
                taken[key] += 1
                progressed = True
                if len(drawn) >= n_dev + n_holdout:
                    break
        if not progressed:
            break
        depth += 1

    dev_ids, holdout_ids = drawn[:n_dev], drawn[n_dev:n_dev + n_holdout]
    return [by_id[i] for i in dev_ids], [by_id[i] for i in holdout_ids]


def set_hash(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()[:12]


def describe(name: str, picks: list[dict], corpus: list[dict]) -> str:
    if not picks:
        return f"{name}: empty"
    buckets = Counter(difficulty_bucket(p) for p in picks)
    repos = Counter(p["repo"].split("/")[-1] for p in picks)
    lines = [
        f"{name}: n={len(picks)}  hash={set_hash([p['instance_id'] for p in picks])}",
        f"  repos    : {dict(repos)}",
        f"  buckets  : {dict(buckets)}",
        f"  added    : median {statistics.median(p['n_added'] for p in picks):.0f} "
        f"(corpus {statistics.median(p['n_added'] for p in corpus):.0f})",
        f"  files    : median {statistics.median(p['n_files'] for p in picks):.0f} "
        f"(corpus {statistics.median(p['n_files'] for p in corpus):.0f})",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-dev", type=int, default=16)
    ap.add_argument("--n-holdout", type=int, default=30)
    ap.add_argument("--seed", type=int, default=20261001)
    ap.add_argument("--include-sparse", action="store_true",
                    help="include httpx (n=1); off by default")
    ap.add_argument("--resolvable", default=None,
                    help="gold-patch control CSV; draw only tasks whose reference fix resolved")
    ap.add_argument("--keep-from", default=None,
                    help="an earlier split.json; its dev tasks that are allowed are kept, first")
    ap.add_argument("--out", default=os.path.join(ROOT, "devharness", "split.json"))
    args = ap.parse_args()

    tasks = load_tasks()
    corpus = [profile(t) for t in tasks]
    allowed = None
    if args.resolvable:
        with open(args.resolvable, encoding="utf-8") as fh:
            allowed = {r["instance_id"] for r in csv.DictReader(fh)
                       if r["patch"] == "gold" and r["resolved"] == "1"}
        print(f"pool: {len(allowed)} tasks whose reference fix resolved ({os.path.relpath(args.resolvable, ROOT)})")
    keep = []
    if args.keep_from:
        with open(args.keep_from, encoding="utf-8") as fh:
            keep = [row["instance_id"] for row in json.load(fh)["dev"]]
        keep = [i for i in keep if allowed is None or i in allowed]
        print(f"kept from {os.path.relpath(args.keep_from, ROOT)}: {keep}")
    dev, holdout = select(tasks, args.n_dev, args.n_holdout, args.seed, args.include_sparse,
                          allowed=allowed, keep=keep)

    print(describe("CORPUS", corpus, corpus))
    print()
    print(describe("DEV", dev, corpus))
    print()
    print(describe("HELDOUT", holdout, corpus))

    overlap = {p["instance_id"] for p in dev} & {p["instance_id"] for p in holdout}
    if overlap:
        print(f"\n  ERROR: dev/holdout overlap: {sorted(overlap)}")
        return 1

    payload = {
        "version": 2 if allowed is not None else 1,
        "pool": os.path.relpath(args.resolvable, ROOT) if args.resolvable else "all tasks",
        "kept_from": os.path.relpath(args.keep_from, ROOT) if args.keep_from else None,
        "kept": keep,
        "seed": args.seed,
        "n_dev": len(dev),
        "n_holdout": len(holdout),
        "dev_hash": set_hash([p["instance_id"] for p in dev]),
        "holdout_hash": set_hash([p["instance_id"] for p in holdout]),
        "excluded_repos": sorted(SPARSE_REPOS) if not args.include_sparse else [],
        "dev": dev,
        "holdout": holdout,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"\n  wrote {os.path.relpath(args.out, ROOT)}  (dev {payload['dev_hash']}, "
          f"holdout {payload['holdout_hash']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
