#!/usr/bin/env python3
"""Can each retrieval path get the agent from a symbol name to an editable file path?

The decision this informs: should the shipped graph tools stay wired into agent.yaml
(the sample submission attaches all three unconditionally), or does plain `grep` beat them?

Framing matters here. The harness's graph tools are symbol->symbol: `get_code_neighbors`
and `get_code_subgraph` return *node names*, and node names contain no `/` or `.py`, so
they cannot yield a path. `read_file` needs a path. So the graph path can only produce a
file via some *decoder* from the node-name convention, and that decoder's accuracy is the
real question -- not "top-1 node accuracy", which is a different and more flattering metric.

Four arms, all measured against the same ground truth:

  none      no path at all; the agent must find the file some other way
  graph     node-name convention decoder only (no external index)
  graph+ast graph decoder, then an ast index to resolve the qualified name
  grep      `grep -rn "def <sym>"`
  ast       a 40-line stdlib ast index

Ground truth is the reference patch: for each hunk, the `+++ b/<path>` line is the file a
correct fix had to touch, and the `@@ .. @@ def foo` context is the symbol an agent would
plausibly be hunting. Both come from the published solution, so no judgement calls.

Usage:
    python3 experiments/graph_file_resolution.py --data /tmp/rscope
"""

from __future__ import annotations

import argparse
import ast
import collections
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASKS = os.path.join(ROOT, "evidence", "tasks.jsonl")
GRAPHS = os.path.join(ROOT, "evidence", "graphs")

REPO_PREFIX = {"fastapi/fastapi": "fastapi", "Textualize/rich": "rich",
               "psf/requests": "requests", "encode/httpx": "httpx"}

HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@\s*(.*)$")
PLUSFILE = re.compile(r"^\+\+\+ b/(\S+)")
SYMBOL = re.compile(r"^(?:async\s+)?def\s+(\w+)|^(?:async\s+)?class\s+(\w+)|^(\w+)\s*\(")


def ground_truth(tasks_path: str) -> list[dict]:
    """(repo, base_commit, symbol, expected_file) for every hunk with a symbol context."""
    out = []
    for line in open(tasks_path, encoding="utf-8"):
        if not line.strip():
            continue
        t = json.loads(line)
        cur_file = None
        for ln in (t["patch"] or "").split("\n"):
            m = PLUSFILE.match(ln)
            if m:
                cur_file = m.group(1)
                continue
            hm = HUNK.match(ln)
            if not hm or not cur_file:
                continue
            ctx = hm.group(2).strip()
            sm = re.match(r"(?:async\s+)?def\s+(\w+)", ctx) or \
                 re.match(r"(?:async\s+)?class\s+(\w+)", ctx)
            if not sm:
                continue
            out.append({
                "instance_id": t["instance_id"],
                "repo": t["repo"],
                "base_commit": t["base_commit"],
                "symbol": sm.group(1),
                "expected_file": cur_file,
                "is_async": ctx.startswith("async "),
            })
    return out


def build_ast_index(root: str):
    """symbol qualname -> (relpath, lineno, kind). Async defs are first-class nodes."""
    idx, byname, files = {}, collections.defaultdict(list), 0
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if d not in (".git", "__pycache__", "node_modules", ".venv")]
        for f in fns:
            if not f.endswith(".py"):
                continue
            p = os.path.join(dp, f)
            try:
                tree = ast.parse(open(p, encoding="utf-8", errors="replace").read())
            except (SyntaxError, ValueError, OSError):
                continue
            files += 1
            rel = os.path.relpath(p, root)

            def walk(body, prefix):
                for n in body:
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        q = f"{prefix}.{n.name}" if prefix else n.name
                        idx[q] = (rel, n.lineno,
                                  "async" if isinstance(n, ast.AsyncFunctionDef) else "func")
                        byname[n.name].append(q)
                        walk(n.body, q)
                    elif isinstance(n, ast.ClassDef):
                        q = f"{prefix}.{n.name}" if prefix else n.name
                        idx[q] = (rel, n.lineno, "class")
                        byname[n.name].append(q)
                        walk(n.body, q)

            walk(tree.body, rel[:-3].replace("/", ".").replace(".__init__", ""))
    return idx, byname, files


def graph_decode(node_name: str) -> str | None:
    """Recover a filename from a graph node name, using only the naming convention.

    This is the honest best case for the graph path: no external index, just the
    convention the graph builder happened to use. Two observed shapes:
      fastapi  `docs_src.a.b.tutorial004_py310.Item`  <- flat, path separators destroyed
      httpx    `httpx._content.Content`               <- module path, usable
    """
    parts = node_name.split(".")
    for candidate in (node_name, *reversed(parts)):
        stem = candidate[:-3] if candidate.endswith(".py") else candidate
        if stem.endswith(".__init__"):
            stem = stem[: -len(".__init__")]
        if stem and stem not in (".", ".."):
            if candidate.endswith(".py"):
                return candidate.replace(".", "/") + ".py"
            return stem.replace(".", "/") + ".py"
    return None


def shipped_resolve(query: str, names: list[str]) -> str | None:
    """The documented 4-tier resolver from HARNESS_README section 6.1 tools 7-9."""
    if query in names:
        return query
    for pred in (lambda n: n.endswith("." + query),
                 lambda n: n.lower() == query.lower(),
                 lambda n: query in n):
        hits = [n for n in names if pred(n)]
        if hits:
            return hits[0]
    return None


def canonical(repo: str, base_commit: str) -> str:
    """Snapshot trees are named <repo>-<commit>; graphs are named <repo>_<commit>.

    Normalise both onto the repo-dash-commit form so one key drives every lookup, rather
    than assuming the two directories agree on separators (they do not).
    """
    return f"{REPO_PREFIX[repo]}-{base_commit}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="/tmp/rscope",
                    help="dir containing <repo>-<commit>/ snapshot trees")
    args = ap.parse_args()

    rows = ground_truth(TASKS)
    print(f"ground truth: {len(rows)} hunk-symbol pairs from reference patches")

    trees = {}
    for d in sorted(os.listdir(args.data)):
        p = os.path.join(args.data, d)
        if os.path.isdir(p) and re.match(r"^(fastapi|rich|requests|httpx)-[0-9a-f]{7,}$", d):
            trees[d] = p
    print(f"snapshot trees: {len(trees)}")

    ast_idx, ast_by, tree_of = {}, collections.defaultdict(list), {}
    t0 = time.time()
    for key, path in trees.items():
        idx, by, _ = build_ast_index(path)
        ast_idx[key], ast_by[key], tree_of[key] = idx, by, path
    print(f"ast indexes built in {time.time()-t0:.1f}s "
          f"({sum(len(v) for v in ast_idx.values())} symbols)")

    scored = [r for r in rows if canonical(r["repo"], r["base_commit"]) in ast_idx]
    print(f"scorable (have both snapshot and reference hunk): {len(scored)}")
    print(f"  repos: {dict(collections.Counter(r['repo'] for r in scored))}\n")
    if not scored:
        print("  no overlap between local snapshots and reference-patch commits;")
        print("  fetch matching snapshots before this experiment means anything.")
        return 2

    def graph_path_for(row):
        p = os.path.join(GRAPHS, f"{REPO_PREFIX[row['repo']]}_{row['base_commit']}.json")
        return p if os.path.exists(p) else None

    arms = collections.defaultdict(lambda: {"hit": 0, "n": 0})
    by_repo = collections.defaultdict(lambda: collections.defaultdict(lambda: {"hit": 0, "n": 0}))
    t_grep = 0.0

    for r in scored:
        key = canonical(r["repo"], r["base_commit"])
        root = tree_of[key]
        sym, want = r["symbol"], r["expected_file"]
        repo_bucket = by_repo[r["repo"]]

        for arm in ("none", "graph", "graph+ast", "grep", "ast"):
            arms[arm]["n"] += 1
            repo_bucket[arm]["n"] += 1
        arms["none"]["hit"] += 0

        gpath = graph_path_for(r)
        names = None
        if gpath:
            names = [x["name"] for x in json.load(open(gpath))["nodes"]]
        node = shipped_resolve(sym, names) if names else None

        # graph: convention decode only, no external index
        if node:
            cand = graph_decode(node)
            hit = bool(cand) and cand == want and os.path.exists(os.path.join(root, cand))
            arms["graph"]["hit"] += hit
            repo_bucket["graph"]["hit"] += hit

        # graph+ast: qualified name resolved through an ast index instead of convention
        if node and node in ast_idx[key]:
            hit2 = ast_idx[key][node][0] == want
            arms["graph+ast"]["hit"] += hit2
            repo_bucket["graph+ast"]["hit"] += hit2

        # ast index alone
        for q in ast_by[key].get(sym, [])[:1]:
            hit3 = ast_idx[key][q][0] == want
            arms["ast"]["hit"] += hit3
            repo_bucket["ast"]["hit"] += hit3
            break

        # grep
        g0 = time.time()
        try:
            out = subprocess.run(["grep", "-rn", f"def {sym}", root],
                                 capture_output=True, text=True, timeout=30).stdout
        except subprocess.TimeoutExpired:
            out = ""
        t_grep += time.time() - g0
        first = out.split("\n")[0] if out else ""
        if first:
            hit4 = os.path.relpath(first.split(":")[0], root) == want
            arms["grep"]["hit"] += hit4
            repo_bucket["grep"]["hit"] += hit4

    print("FILE RESOLUTION from a symbol name (the thing read_file needs)\n")
    print(f"  {'arm':<12} {'top-1':>8}  {'n':>5}")
    for arm in ("none", "graph", "graph+ast", "grep", "ast"):
        a = arms[arm]
        pct = 100 * a["hit"] / a["n"] if a["n"] else 0
        print(f"  {arm:<12} {pct:7.1f}%  {a['n']:5d}")
    print(f"\n  grep wall time: {t_grep:.1f}s total "
          f"({1000*t_grep/max(arms['grep']['n'],1):.0f} ms/query, in-process via subprocess)")

    print("\nBY REPO")
    print(f"  {'repo':<22} {'n':>4} " + " ".join(f"{a:>9}" for a in
                                                ("none", "graph", "graph+ast", "grep", "ast")))
    for repo in sorted(by_repo):
        cells = []
        for arm in ("none", "graph", "graph+ast", "grep", "ast"):
            a = by_repo[repo][arm]
            cells.append(f"{100*a['hit']/a['n']:8.1f}%" if a["n"] else "        -")
        n = by_repo[repo]["ast"]["n"]
        print(f"  {repo:<22} {n:>4} " + " ".join(cells))

    # Async hunk symbols, the population the graph provably cannot represent.
    async_rows = [r for r in scored if r["is_async"]]
    if async_rows:
        print(f"\nASYNC hunk symbols (n={len(async_rows)}), the case with 0% graph coverage:")
        for arm in ("graph", "graph+ast", "grep", "ast"):
            n = sum(1 for r in async_rows)
            hits = 0
            for r in async_rows:
                key = canonical(r["repo"], r["base_commit"])
                if arm == "ast":
                    for q in ast_by[key].get(r["symbol"], [])[:1]:
                        hits += ast_idx[key][q][0] == r["expected_file"]
                elif arm == "grep":
                    out = subprocess.run(["grep", "-rn", f"def {r['symbol']}", tree_of[key]],
                                         capture_output=True, text=True).stdout
                    first = out.split("\n")[0] if out else ""
                    hits += bool(first) and os.path.relpath(first.split(":", 1)[0],
                                                             tree_of[key]) == r["expected_file"]
                else:
                    gpath = graph_path_for(r)
                    if not gpath:
                        continue
                    names = [x["name"] for x in json.load(open(gpath))["nodes"]]
                    node = shipped_resolve(r["symbol"], names)
                    if not node:
                        continue
                    if arm == "graph":
                        cand = graph_decode(node)
                        hits += bool(cand) and os.path.exists(os.path.join(tree_of[key], cand)) \
                            and cand == r["expected_file"]
                    else:
                        hits += node in ast_idx[key] and ast_idx[key][node][0] == r["expected_file"]
            print(f"  {arm:<12} {100*hits/n:7.1f}%  (n={n})")

    print("\nPreregistered thresholds (from the scoping report):")
    print("  FALSIFIED if  ast does not beat grep on top-1, or shipped is not worse than ast by >=20pts")
    g, a = arms["graph"], arms["ast"]
    ast_pct = 100 * a["hit"] / a["n"] if a["n"] else 0
    grep_pct = 100 * arms["grep"]["hit"] / arms["grep"]["n"] if arms["grep"]["n"] else 0
    graph_pct = 100 * g["hit"] / g["n"] if g["n"] else 0
    if ast_pct <= grep_pct:
        print("  -> FALSIFIED: ast does not beat grep.")
    elif graph_pct > ast_pct - 20:
        print("  -> FALSIFIED: the shipped graph path is not meaningfully worse than ast.")
    else:
        print(f"  -> CONFIRMED: shipped {graph_pct:.1f}% vs ast {ast_pct:.1f}% "
              f"(gap {ast_pct-graph_pct:.1f}pts), ast beats grep ({ast_pct:.1f} vs {grep_pct:.1f}).")
        print("     Implication: dropping the graph tools may be a large win -- large enough")
        print("     to clear the 6-clean-flip detection floor on a 16-task dev set.")
    print(f"\nn={arms['ast']['n']}. Small. Treat as a direction, not a decision.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
