#!/usr/bin/env python3
"""Changelog watcher for the gemma-4-developer-agent competition.

This is NOT a freshness test on SETUP-VERIFIED.md. That spec rests on frozen published
artifacts (HARNESS_README.md and tasks.jsonl, both creationDate 2026-09-25, never
re-published), so its harness-contract and corpus findings are established facts, not
provisional ones.

What this does answer: "have the organizers changed anything?" The volatile tier is
race state -- standings, the wheelhouse dataset version, whether the 12-hour overrun
fix shipped. A DRIFT there means "check this," nothing more.

The one DRIFT that would genuinely matter is a re-published HARNESS_README.md or
tasks.jsonl: that would revoke the warrant for the whole spec. `check_frozen_inputs`
watches for exactly that.

Usage:
    python3 scripts/verify_setup.py            # checks that need no download
    python3 scripts/verify_setup.py --full     # + downloads graph samples (~15 MB)
    python3 scripts/verify_setup.py --json     # machine-readable
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from collections import Counter

COMP = "gemma-4-developer-agent"
WHEELHOUSE = "metric/gemma-4-developer-agent-wheelhouse"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVID = os.path.join(ROOT, "evidence")

# Facts asserted in SETUP-VERIFIED.md. Value is what we recorded on 2026-10-01.
EXPECTED = {
    "reward_main_usd": 65000,
    "reward_paper_usd": 35000,
    "deadline_main": "2026-12-02",
    "deadline_paper": "2026-11-12",
    "n_train_tasks": 129,
    "public_tasks": 58,
    "top_score": 0.17,
    "repos": {"fastapi/fastapi": 67, "Textualize/rich": 48, "psf/requests": 13, "encode/httpx": 1},
    "max_unpacked_bytes": 3_221_225_472,
    "max_model_len": 32768,
    "n_harness_tools": 9,
    "max_loras": 8,
    "max_lora_rank": 128,
    "cmd_timeout_s": 300,
    "cmd_output_chars": 5000,
    "read_file_lines": 150,
    "read_file_chars": 10000,
    "sandbox_mem": "4g",
    "compaction_interval": 5,
    "default_max_time_minutes": 60.0,
    "default_max_tool_calls": 100,
    "default_max_turns": 500,
    # Lowest wheelhouse version reported to carry the LoRA + thinking fixes.
    # Deliberately a floor, not a target: attach the LATEST, never pin an old one.
    "wheelhouse_min_version": 25,
}

results: list[tuple[str, str, str]] = []


def record(check: str, status: str, detail: str = "") -> None:
    results.append((check, status, detail))


def kaggle(*args: str) -> str:
    p = subprocess.run(["kaggle", *args], capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"kaggle {' '.join(args)} failed: {p.stderr.strip()[:300]}")
    return p.stdout


def paged(args: list[str]) -> list[dict]:
    """Run a kaggle command repeatedly, following Next Page Token.

    The CLI only accepts a page token alongside an explicit --page-size, and the
    tokens are single-use, so each page re-reads the cursor from the prior call.
    """
    out: list[dict] = []
    token = None
    while True:
        cmd = args + ["--page-size", "200"] + (["--page-token", token] if token else [])
        text = kaggle(*cmd)
        nxt = None
        for line in text.splitlines():
            if line.startswith("Next Page Token = "):
                nxt = line.split("= ", 1)[1].strip()
        batch = list(csv.DictReader([l for l in text.splitlines() if not l.startswith("Next Page Token")]))
        out += batch
        if not nxt or not batch:
            return out
        token = nxt


# ---------------------------------------------------------------- checks


def check_frozen_inputs(rows: list[dict]) -> None:
    """The load-bearing check: has the spec's warrant been revoked?

    HARNESS_README.md and tasks.jsonl are the frozen artifacts the whole spec rests
    on. Every one of the competition's 524 files carried creationDate 2026-09-25 at
    audit time. If the organizers ever re-publish either file, every tier-1 and tier-2
    claim needs re-deriving -- that is the only DRIFT worth interrupting work for.
    """
    FROZEN = "2026-09-25"
    reissued = []
    for r in rows:
        if r["name"] in ("HARNESS_README.md", "tasks.jsonl"):
            got = r["creationDate"][:10]
            if got != FROZEN:
                reissued.append(f"{r['name']}={got}")
            else:
                record(f"frozen_{r['name'].split('.')[0]}", "PASS", f"unrepublished since {FROZEN}")
    if reissued:
        record("frozen_inputs_intact", "DRIFT",
               "RE-PUBLISHED: " + ", ".join(reissued) + " -- the spec's warrant is revoked, "
               "re-derive every tier-1/tier-2 claim before trusting it")
    else:
        record("frozen_inputs_intact", "PASS",
               "HARNESS_README.md and tasks.jsonl unrepublished; spec stands")


def check_competition() -> None:
    """`competitions list` columns: ref, deadline, category, reward, teamCount, userHasEntered."""
    text = kaggle("competitions", "list", "-s", COMP)
    for line in text.splitlines()[2:]:
        parts = line.split()
        if len(parts) < 6 or "Usd" not in parts:
            continue
        slug = parts[0].rstrip("/").rsplit("/", 1)[-1]
        if slug not in (COMP, COMP + "-paper"):
            continue
        deadline, reward = parts[1][:10], int(parts[parts.index("Usd") - 1].replace(",", ""))
        which = "main" if slug == COMP else "paper"
        for kind, got, want in (("reward", reward, EXPECTED[f"reward_{which}_usd"]),
                                ("deadline", deadline, EXPECTED[f"deadline_{which}"])):
            record(f"{kind}_{which}", "PASS" if got == want else "DRIFT",
                   f"now {got}, recorded {want}")
        if which == "main":
            entered = parts[-1] == "True"
            record("entered_main", "INFO", "you have joined the main competition" if entered
                   else "NOT entered in the main competition")


def check_leaderboard() -> None:
    rows = paged(["competitions", "leaderboard", COMP, "--csv", "-s"])
    scores = [round(float(r["score"]), 4) for r in rows if r.get("score")]
    if not scores:
        record("leaderboard", "FAIL", "no scores parsed")
        return
    top = max(scores)
    record("top_score", "PASS" if abs(top - EXPECTED["top_score"]) < 1e-9 else "DRIFT",
           f"now {top}, recorded {EXPECTED['top_score']}")
    record("n_teams", "INFO", f"{len(rows)} teams on leaderboard")
    zeros = sum(1 for s in scores if s == 0.0)
    record("field_health", "INFO", f"{zeros} teams at 0.00 ({100*zeros/len(scores):.0f}%)")

    # Public task count. Two constraints, not one:
    #   (a) every displayed score must equal trunc(k/N) for some integer k, searched
    #       over the FULL range 0..N (an earlier version searched only k<=12, which
    #       spuriously eliminated N=120 and made 58 look unique when it was not);
    #   (b) the briefing states the test set is ~120 tasks split evenly, which bounds
    #       the public denominator to roughly 55-65.
    # (a) alone admits 314 candidates; (a) and (b) together admit exactly one.
    observed = sorted(set(scores), reverse=True)
    candidates = [n for n in range(2, 400)
                  if all(any(abs(o - int(k / n * 100) / 100) < 1e-9 for k in range(0, n + 1))
                         for o in observed)]
    plausible = [n for n in candidates if 55 <= n <= 65]
    if plausible == [EXPECTED["public_tasks"]]:
        record("public_tasks", "PASS",
               f"N={EXPECTED['public_tasks']} is the unique value satisfying both score "
               f"granularity and the ~120-task even-split constraint "
               f"({len(candidates)} values satisfy granularity alone)")
    else:
        record("public_tasks", "DRIFT",
               f"in the plausible 55-65 range the candidates are {plausible}, "
               f"not [{EXPECTED['public_tasks']}] -- the ~120-total assumption may have moved")


def check_files_index() -> None:
    rows = paged(["competitions", "files", COMP, "--csv"])
    counts = Counter(r["name"].split("/")[0] for r in rows)
    total = sum(int(r["size"]) for r in rows)
    record("data_total_gib", "INFO", f"{total/2**30:.2f} GiB across {len(rows)} files")
    for key, want in (("graphs", 127), ("embeddings", 127), ("snapshots", 129), ("wheels", 124)):
        got = counts.get(key, 0)
        record(f"n_{key}", "PASS" if got == want else "DRIFT", f"now {got}, recorded {want}")
    return rows


def check_task_graph_join(rows: list[dict]) -> None:
    """Every task must have a graph + embedding keyed {repo}_{base_commit}."""
    pref = {"fastapi/fastapi": "fastapi", "Textualize/rich": "rich",
            "psf/requests": "requests", "encode/httpx": "httpx"}
    graphs = {r["name"][len("graphs/"):-len(".json")] for r in rows if r["name"].startswith("graphs/")}
    embs = {r["name"][len("embeddings/"):-len(".npz")] for r in rows if r["name"].startswith("embeddings/")}
    tasks = [json.loads(l) for l in open(os.path.join(EVID, "tasks.jsonl"))]
    miss_g = [t["instance_id"] for t in tasks if f"{pref[t['repo']]}_{t['base_commit']}" not in graphs]
    miss_e = [t["instance_id"] for t in tasks if f"{pref[t['repo']]}_{t['base_commit']}" not in embs]
    n = len(tasks)
    if len(tasks) != EXPECTED["n_train_tasks"]:
        record("n_train_tasks", "DRIFT", f"now {len(tasks)}, recorded {EXPECTED['n_train_tasks']}")
    else:
        record("n_train_tasks", "PASS", f"{n} tasks")
    record("task_graph_coverage", "PASS" if not miss_g else "DRIFT",
           "all tasks have graphs" if not miss_g else f"{len(miss_g)} missing: {miss_g[:5]}")
    record("task_embedding_coverage", "PASS" if not miss_e else "DRIFT",
           "all tasks have embeddings" if not miss_e else f"{len(miss_e)} missing: {miss_e[:5]}")
    repos = Counter(t["repo"] for t in tasks)
    if repos == Counter(EXPECTED["repos"]):
        record("repo_mix", "PASS", dict(repos).__str__())
    else:
        record("repo_mix", "DRIFT", f"now {dict(repos)}, recorded {EXPECTED['repos']}")
    hints = sum(1 for t in tasks if (t.get("hints_text") or "").strip())
    record("hints_text_nonempty", "INFO", f"{hints}/{n} tasks carry hints (0 => no Hints block injected)")


def check_task_difficulty() -> None:
    tasks = [json.loads(l) for l in open(os.path.join(EVID, "tasks.jsonl"))]
    single = [t for t in tasks if len(re.findall(r"^--- a/", t["patch"], re.M)) == 1]
    added = sorted(t["patch"].count("\n+") for t in single)
    touches_tests = sum(1 for t in tasks
                        if any(re.search(r"(^|/)tests?/", f)
                               for f in re.findall(r"^--- a/(\S+)", t["patch"], re.M)))
    record("single_file_share", "INFO", f"{len(single)}/{len(tasks)} ({100*len(single)//len(tasks)}%) single-file")
    record("median_added_lines", "INFO", f"median {added[len(added)//2]} (single-file tasks)")
    record("le10_added_lines", "INFO",
           f"{sum(1 for v in added if v <= 10)}/{len(added)} ({100*sum(1 for v in added if v <= 10)//len(added)}%) <= 10 lines")
    record("patches_touching_tests", "PASS" if touches_tests == 0 else "DRIFT",
           f"{touches_tests} reference patches touch tests/")


def check_harness_readme() -> None:
    path = os.path.join(EVID, "HARNESS_README.md")
    if not os.path.exists(path):
        record("HARNESS_README", "FAIL", "evidence copy missing")
        return
    text = open(path, encoding="utf-8", errors="replace").read()

    def num(pattern: str, label: str, want) -> None:
        """Assert an integer literal in the README still matches what we recorded."""
        m = re.search(pattern, text)
        if not m:
            record(label, "DRIFT", "pattern absent from README -- re-read that section")
        else:
            got = int(re.sub(r"\D", "", m.group(1)))
            record(label, "PASS" if got == want else "DRIFT", f"now {got}, recorded {want}")

    num(r"(`3,221,225,472` bytes)", "max_unpacked_bytes", EXPECTED["max_unpacked_bytes"])
    num(r"max_model_len = (\d+)", "max_model_len", EXPECTED["max_model_len"])
    num(r"max_loras = (\d+)", "max_loras", EXPECTED["max_loras"])
    num(r"max_lora_rank = (\d+)", "max_lora_rank", EXPECTED["max_lora_rank"])
    num(r"compaction_interval = (\d+)", "compaction_interval", EXPECTED["compaction_interval"])
    num(r"Memory Limit: \*\*`(\d+)g`", "sandbox_mem_gib", 4)
    num(r"truncated to `max_stdout_chars` \(?\*\*`([\d,]+)`", "cmd_output_chars", 5000)
    num(r"capped at \*\*`(\d+)` lines\*\* \(`max_file_lines`\)", "read_file_lines", 150)
    num(r"\*\*`([\d,]+)` characters\*\* \(`max_file_chars`\)", "read_file_chars", 10000)
    num(r"command_timeout_seconds \[(\d+)s\]", "cmd_timeout_s", 300)

    n_tools = re.search(r"registers \*\*(\d+) tools\*\*", text)
    got = int(n_tools.group(1)) if n_tools else None
    record("n_harness_tools", "PASS" if got == EXPECTED["n_harness_tools"] else "DRIFT",
           f"now {got}, recorded {EXPECTED['n_harness_tools']}")

    # The strategic claim: an un-submitted patch is still graded.
    fallback = "Automatic Unsubmitted Patch Recovery" in text
    record("patch_recovery_fallback", "PASS" if fallback else "DRIFT",
           "README §8.1 recovers patches when submit_patch() is never called"
           if fallback else "fallback section missing -- re-check submit_patch strategy")

    # The 12h total is NOT in the README; assert it stays that way.
    twelve_h = re.search(r"12\s*hour|12h\b|twelve hour", text, re.I)
    record("twelve_hour_total_in_readme", "DRIFT" if twelve_h else "PASS",
           "12h total is undocumented in README (treat as [H], not [V])"
           if not twelve_h else "now documented -- upgrade claim to [V]")

    for key, pattern in (("default_max_time_minutes", r"`(\d+\.\d)` min \(`1` min in sample"),
                         ("default_max_tool_calls", r"`(\d+)` in `inference\.py`"),
                         ("default_max_turns", r"`(\d+)` turns \(`None`")):
        m = re.search(pattern, text)
        got = float(m.group(1)) if m else None
        record(key, "PASS" if got == EXPECTED[key] else "DRIFT",
               f"now {got}, recorded {EXPECTED[key]}")


def check_sample_submission() -> None:
    ev = os.path.join(EVID, "sample_submission")
    ec = os.path.join(ev, "eval_config.yaml")
    if not os.path.exists(ec):
        record("sample_eval_config", "FAIL", "missing")
        return
    body = open(ec).read()
    vals = dict(re.findall(r"(\w+):\s*([\d.]+)", body))
    record("sample_budget_trap", "INFO",
           f"sample ships max_time_minutes={vals.get('max_time_minutes')}, "
           f"max_tool_calls={vals.get('max_tool_calls')} -- scores ~0, do not reuse")
    agent = open(os.path.join(ev, "agent.yaml")).read()
    adapters = re.findall(r"^\s*adapter:\s*(\S+)", agent, re.M)
    record("sample_ships_adapters", "INFO",
           f"agent.yaml references adapters {adapters} -- strip before first scored run")
    for key in ("timeout_seconds", "max_tool_calls", "max_time_minutes", "max_turns"):
        record(f"eval_key_{key}", "PASS" if key in vals else "DRIFT",
               "present in sample" if key in vals else "MISSING -- scorer reads exactly these 4")


def check_wheelhouse() -> None:
    try:
        rows = paged(["datasets", "files", WHEELHOUSE, "--csv"])
    except RuntimeError as e:
        record("wheelhouse", "FAIL", str(e)[:200])
        return
    names = {r["name"] for r in rows}
    for pkg in ("swegemma", "vllm", "google_adk", "adk_submission", "adk_eval_core"):
        hit = [n for n in names if n.startswith(pkg)]
        record(f"wheelhouse_{pkg}", "PASS" if hit else "DRIFT", hit[0] if hit else "absent")

    # The Kaggle CLI exposes no dataset version number, so this uses the web API
    # directly. This is the one number that cannot be read off a filename or the CLI,
    # and it is the thing the "attach the latest, don't pin" advice actually rests on.
    version = wheelhouse_version_number()
    if version is None:
        record("wheelhouse_version", "INFO",
               "could not read currentVersionNumber; check the input pane before attaching")
    else:
        record("wheelhouse_version", "INFO",
               f"currently v{version}"
               + ("" if version >= EXPECTED["wheelhouse_min_version"]
                  else f"  <-- BELOW the known-good floor v{EXPECTED['wheelhouse_min_version']}"))
        record("wheelhouse_at_or_above_floor",
               "PASS" if version >= EXPECTED["wheelhouse_min_version"] else "DRIFT",
               f"v{version} vs floor v{EXPECTED['wheelhouse_min_version']}"
               + (" -- the 'attach latest, do not pin' advice is satisfied"
                  if version >= EXPECTED["wheelhouse_min_version"] else ""))


def wheelhouse_version_number() -> int | None:
    """Read currentVersionNumber for the wheelhouse. Not available via the CLI."""
    import base64
    import urllib.request

    cfg = os.path.expanduser("~/.kaggle/kaggle.json")
    if not os.path.exists(cfg):
        return None
    try:
        with open(cfg, encoding="utf-8") as fh:
            key = json.load(fh)["key"]
    except (OSError, KeyError, ValueError):
        return None
    auth = base64.b64encode(f"doozyguy:{key}".encode()).decode()
    url = f"https://www.kaggle.com/api/v1/datasets/view/{WHEELHOUSE}"
    try:
        req = urllib.request.Request(url, headers={"Authorization": f"Basic {auth}"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            return int(json.load(resp)["currentVersionNumber"])
    except Exception:  # noqa: BLE001 - network/auth failure is not a spec problem
        return None


def check_graphs(full: bool) -> None:
    gdir = os.path.join(EVID, "graphs")
    local = [f for f in os.listdir(gdir) if f.endswith(".json")] if os.path.isdir(gdir) else []
    if full and len(local) < 8:
        with tempfile.TemporaryDirectory() as td:
            rows = paged(["competitions", "files", COMP, "--csv"])
            names = [r["name"] for r in rows if r["name"].startswith("graphs/")]
            random.seed(0)
            picks = []
            for repo, k in (("fastapi", 6), ("rich", 4), ("requests", 3), ("httpx", 1)):
                pool = [n for n in names if n.startswith(f"graphs/{repo}_")]
                picks += random.sample(pool, min(len(pool), k))
            for n in picks:
                subprocess.run(["kaggle", "competitions", "download", COMP, "-f", n, "-p", td, "--force"],
                               capture_output=True)
            local = sorted(os.listdir(td))
            for f in local:
                os.replace(os.path.join(td, f), os.path.join(gdir, f))
    if not local:
        record("graph_async", "SKIP", "no graph samples; pass --full")
        return
    per_repo: dict[str, list[int]] = {}
    edge_types: set[str] = set()
    top_level_async = 0
    for f in sorted(local):
        d = json.load(open(os.path.join(gdir, f)))
        repo = f.split("_")[0]
        contains = sum(1 for n in d["nodes"] if re.search(r"\basync def\b", n.get("text", "")))
        top_level_async += sum(1 for n in d["nodes"] if re.match(r"\s*async def ", n.get("text", "")))
        per_repo.setdefault(repo, []).append(contains)
        edge_types |= {e["type"] for e in d["edges"]}
    for repo, counts in sorted(per_repo.items()):
        record(f"graph_async_{repo}", "INFO",
               f"{sum(1 for c in counts if c > 0)}/{len(counts)} files contain async def "
               f"(max {max(counts)}, median {sorted(counts)[len(counts)//2]})")
    record("graph_async_symbols_addressable", "PASS" if top_level_async == 0 else "DRIFT",
           f"{top_level_async} nodes are themselves async defs -- async symbols are NOT "
           "graph-addressable, so get_code_neighbors() cannot resolve them")
    record("graph_edge_types", "PASS" if edge_types == {"calls"} else "DRIFT", f"{sorted(edge_types)}")


# ---------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="also refresh graph samples")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    # One flaky call must not abort the whole audit; record it and keep going.
    stages = [
        ("competition", check_competition),
        ("leaderboard", check_leaderboard),
        ("files_index", check_files_index),
    ]
    rows: list[dict] = []
    for name, fn in stages:
        try:
            out = fn()
            if name == "files_index":
                rows = out or []
        except Exception as e:  # noqa: BLE001 - audit must degrade, not crash
            record(name, "FAIL", f"{type(e).__name__}: {e}"[:220])
    if rows:
        check_frozen_inputs(rows)
    for name, fn in (("task_graph_join", lambda: check_task_graph_join(rows) if rows else None),
                     ("task_difficulty", check_task_difficulty),
                     ("harness_readme", check_harness_readme),
                     ("sample_submission", check_sample_submission),
                     ("wheelhouse", check_wheelhouse),
                     ("graphs", lambda: check_graphs(args.full))):
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            record(name, "FAIL", f"{type(e).__name__}: {e}"[:220])

    if args.json:
        print(json.dumps([{"check": c, "status": s, "detail": d} for c, s, d in results], indent=2))
    else:
        width = max(len(c) for c, _, _ in results)
        icon = {"PASS": "ok  ", "DRIFT": "DRIFT", "INFO": "info", "FAIL": "FAIL", "SKIP": "skip"}
        for c, s, d in results:
            print(f"  [{icon.get(s, s)}] {c:<{width}}  {d}")
        bad = [r for r in results if r[1] in ("FAIL", "DRIFT")]
        print(f"\n  {len(results)} checks, {len(bad)} changed since the spec was written")
        if bad:
            print("  Changelog -- organizers changed these, worth a look:")
            for c, _, d in bad:
                print(f"    - {c}: {d}")
            if any(c == "frozen_inputs_intact" for c, _, _ in bad):
                print("\n  !! The frozen warrant was re-published. Re-derive the spec.")
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
