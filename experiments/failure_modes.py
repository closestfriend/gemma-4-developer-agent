#!/usr/bin/env python3
"""Why did the 12 never-resolved dev tasks not resolve?  Read-only analysis of eval/ + evidence/.

Run from the repo root:   python3 experiments/failure_modes.py [--md PATH] [--quiet]

Inputs  (all read-only)
  eval/<run>-2026-10-02.csv          per-task result rows for three runs
  eval/<run>-traces/trace_<id>.json  ATIF-v1.7 trajectories (steps, tool calls, observations, timings)
  evidence/tasks.jsonl               reference patch + hidden test_patch (no FAIL_TO_PASS lists exist)

What is measured vs. judged
  MEASURED (mechanical, from traces): when the agent first opened / surfaced / edited each file the
  reference fix changes, which files it edited, what fraction of the reference's added lines appear
  in its edits, test-file edits, malformed tool calls, where the agent's seconds went, how it ended.
  JUDGED (a person read the trace and the reference diff): the category in MANUAL.  The script does not
  pretend to derive those; it prints the measured evidence beside each label and CHECKS the labels
  against it (see check_manual) so a label that contradicts the numbers fails loudly.

The agent's final patch is not saved.  It is reconstructed from edit_file / write_file calls and the
diffs the edit tool returns.  Edits are only counted when the tool reported status "ok".
Nothing here can see the hidden-test output; "resolved" is the harness verdict from the CSV.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = [
    ("baseline-v1", "eval/baseline-v1-2026-10-02.csv", "eval/baseline-v1-traces"),
    ("baseline-v2", "eval/baseline-v2-2026-10-02.csv", "eval/baseline-v2-traces"),
    ("no-graph-v1", "eval/no-graph-v1-2026-10-02.csv", "eval/no-graph-v1-traces"),
]
TASKS_PATH = "evidence/tasks.jsonl"
AGENT_CAP_S = 240.0  # 4.0 min of agent time; tool cap is 60 calls, turn cap 100


# --------------------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------------------

def load_csv(path):
    with open(os.path.join(ROOT, path), newline="", encoding="utf-8") as fh:
        return {r["instance_id"]: r for r in csv.DictReader(fh)}


def load_tasks():
    out = {}
    with open(os.path.join(ROOT, TASKS_PATH), encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            out[d["instance_id"]] = d
    return out


def load_trace(trace_dir, iid):
    with open(os.path.join(ROOT, trace_dir, f"trace_{iid}.json"), encoding="utf-8") as fh:
        return json.load(fh)


# --------------------------------------------------------------------------------------
# reference patch
# --------------------------------------------------------------------------------------

def diff_files(patch):
    return re.findall(r"^\+\+\+ b/(\S+)", patch, re.M)


def is_test_path(p):
    base = os.path.basename(p)
    return (p.startswith("tests/") or "/tests/" in p or base.startswith("test_")
            or base.endswith("_test.py") or base == "conftest.py")


def norm_line(s):
    return re.sub(r"\s+", " ", s.strip())


def added_lines(patch, only_file=None):
    """Normalised '+' lines of a unified diff (blank lines and bare brackets dropped)."""
    out, cur = [], None
    for ln in patch.splitlines():
        if ln.startswith("+++ b/"):
            cur = ln[6:]
        elif ln.startswith("+") and not ln.startswith("+++"):
            if only_file and cur != only_file:
                continue
            n = norm_line(ln[1:])
            if len(n) > 2:
                out.append(n)
    return out


def ref_info(task):
    files = diff_files(task["patch"])
    adds = added_lines(task["patch"])
    dels = len(re.findall(r"^-[^-]", task["patch"], re.M))
    return {
        "files": files,
        "n_files": len(files),
        "n_added": len([l for l in task["patch"].splitlines() if l.startswith("+") and not l.startswith("+++")]),
        "n_deleted": dels,
        "added_norm": adds,
        "test_files": diff_files(task["test_patch"]),
    }


# --------------------------------------------------------------------------------------
# trace -> events
# --------------------------------------------------------------------------------------

EXPLORE_CMD = re.compile(r"^\s*(cd\s+\S+\s*&&\s*)?(grep|egrep|rg|find|ls|cat|head|tail|sed\s+-n|tree|wc|git\s+(log|grep|show|diff|status)|awk|file|stat|pwd|echo)\b")
SCRATCH_NAME = re.compile(r"(repro|reproduce|verify|debug|check|tmp|scratch|demo|try|sandbox|probe)", re.I)


def parse_obs(content):
    try:
        return json.loads(content)
    except Exception:
        return {"_raw": content}


def events(trace):
    """One event per tool call, with timing.  llm_s is the wait before the call was emitted
    (model generation), tool_s is tool execution.  Steps without a tool call are returned as
    kind='nocall' so lost turns are visible."""
    evs = []
    prev_end = 0.0
    nsteps = 0
    for s in trace["steps"][2:]:
        if s["source"] != "agent":
            continue
        nsteps += 1
        t_call = float(s["extra"].get("elapsed_s") or prev_end)
        tcs = s.get("tool_calls") or []
        msg = s.get("message") or ""
        compl = (s.get("metrics") or {}).get("completion_tokens") or 0
        if not tcs:
            malformed = bool(re.search(r"call:\w+\{|<\|?tool_call", msg))
            evs.append(dict(kind="nocall", step=s["step_id"], t_call=t_call, t_obs=t_call, llm_s=max(0.0, t_call - prev_end),
                            tool_s=0.0, msg=msg, malformed=malformed, tokens=compl))
            prev_end = t_call
            continue
        tc = tcs[0]
        obs_raw = (s.get("observation") or {}).get("content", "")
        t_obs = float(((s.get("observation") or {}).get("extra") or {}).get("elapsed_s") or t_call)
        ev = dict(kind="call", step=s["step_id"], name=tc["function_name"], args=tc.get("arguments") or {},
                  t_call=t_call, t_obs=t_obs, llm_s=max(0.0, t_call - prev_end), tool_s=max(0.0, t_obs - t_call),
                  msg=msg, obs_raw=obs_raw, obs=parse_obs(obs_raw), tokens=compl)
        evs.append(ev)
        prev_end = max(t_obs, t_call)
    return evs, nsteps


def nudges(trace):
    return sum(1 for s in trace["steps"][2:] if s["source"] == "system")


def cmd_text(ev):
    return ev["args"].get("command", "") if ev.get("name") == "run_command" else ""


def phase(ev, ref_set):
    """Coarse activity label for the time breakdown."""
    if ev["kind"] == "nocall":
        return "lost_turn"
    n = ev["name"]
    if n in ("read_file", "search_similar_code", "get_code_neighbors", "get_code_subgraph", "get_status"):
        return "explore"
    if n == "submit_patch":
        return "submit"
    if n in ("edit_file", "write_file"):
        fp = ev["args"].get("filepath", "")
        if is_test_path(fp):
            return "edit_testlike"
        if n == "write_file" and fp not in ref_set and (SCRATCH_NAME.search(os.path.basename(fp)) or "/" not in fp):
            return "scratch_script"
        return "edit"
    if n == "run_command":
        c = cmd_text(ev)
        if re.search(r"\b(pytest|unittest|tox|make\s+(test|ci)|python3?\s|PYTHONPATH=)", c) and not re.match(r"\s*(grep|find|cat|sed|head|ls)\b", c):
            return "run_python_or_tests"
        if EXPLORE_CMD.search(c):
            return "explore"
        return "run_python_or_tests" if re.search(r"python", c) else "explore"
    return "other"


def mentions(text, path):
    """True if `path` (or its trailing 2 components) appears in text."""
    if not text:
        return False
    if path in text:
        return True
    parts = path.split("/")
    return len(parts) >= 2 and "/".join(parts[-2:]) in text


def obs_text(ev):
    if ev["kind"] != "call":
        return ""
    o = ev["obs"]
    if isinstance(o, dict):
        return " ".join(str(o.get(k, "")) for k in ("stdout", "stderr", "content", "_raw", "results", "error_message"))
    return str(o)


# --------------------------------------------------------------------------------------
# per task-run measurements
# --------------------------------------------------------------------------------------

def measure(run, iid, row, task, trace):
    ref = ref_info(task)
    ref_set = set(ref["files"])
    # the reference's non-docs, non-test source files: "core" targets
    evs, nsteps = events(trace)
    m = dict(run=run, iid=iid, csv=row)
    m["resolved"] = int(row["resolved"])
    m["outcome"] = row["outcome"]
    m["error"] = row["error"]
    m["cap_hit"] = row["error"].startswith("Agent exceeded")
    m["ctx_overflow"] = "ContextWindowExceeded" in row["error"]
    m["apply_fail"] = row["error"].startswith("Failed to apply")
    m["wall_s"] = float(row["wall_clock_s"])
    m["tool_calls"] = int(row["tool_calls"])
    m["patch_bytes"] = int(row["patch_bytes"])
    m["files_changed_csv"] = int(row["files_changed"])
    m["n_agent_steps"] = nsteps
    m["nudges"] = nudges(trace)
    m["ref"] = ref
    m["agent_end_s"] = max([e["t_obs"] for e in evs] + [0.0])
    m["completion_tokens"] = (trace.get("final_metrics") or {}).get("total_completion_tokens", 0)
    m["prompt_tokens_last"] = max(((s.get("metrics") or {}).get("prompt_tokens") or 0) for s in trace["steps"])
    m["submitted"] = any(e["kind"] == "call" and e["name"] == "submit_patch" and e["obs"].get("status") == "ok" for e in evs)
    m["submit_t"] = next((e["t_call"] for e in evs if e["kind"] == "call" and e["name"] == "submit_patch"), None)
    m["lost_turns"] = sum(1 for e in evs if e["kind"] == "nocall" and e["malformed"])

    # file-level timeline per reference file
    first_open, first_surfaced, first_edit = {}, {}, {}
    edits = []  # successful edits: dict(t, file, kind, new_lines)
    edit_fail = 0
    for e in evs:
        if e["kind"] != "call":
            continue
        n, a = e["name"], e["args"]
        text_out = obs_text(e)
        for rf in ref["files"]:
            if n in ("read_file", "edit_file", "write_file") and a.get("filepath") == rf:
                first_open.setdefault(rf, e["t_call"])
            elif n == "run_command" and mentions(cmd_text(e), rf):
                first_open.setdefault(rf, e["t_call"])
            if mentions(text_out, rf) or mentions(cmd_text(e), rf) or a.get("filepath") == rf:
                first_surfaced.setdefault(rf, e["t_call"])
        if n in ("edit_file", "write_file"):
            ok = e["obs"].get("status") == "ok" if isinstance(e["obs"], dict) else False
            if not ok:
                edit_fail += 1
                continue
            fp = a.get("filepath", "")
            new_text = a.get("new_string", "") if n == "edit_file" else a.get("content", "")
            edits.append(dict(t=e["t_call"], file=fp, kind=n, new_lines=[norm_line(x) for x in new_text.splitlines() if len(norm_line(x)) > 2],
                              diff=e["obs"].get("diff", "") if n == "edit_file" else ""))
            if fp in ref_set:
                first_edit.setdefault(fp, e["t_call"])
    m["first_open"] = first_open
    m["first_surfaced"] = first_surfaced
    m["first_edit_ref"] = first_edit
    m["edit_fail"] = edit_fail
    m["edits"] = edits
    edited_files = [x["file"] for x in edits]
    m["edited_files"] = sorted(set(edited_files))
    m["edited_ref_files"] = sorted(set(f for f in edited_files if f in ref_set))
    m["edited_test_files"] = sorted(set(f for f in edited_files if is_test_path(f)))
    m["edited_other_src"] = sorted(set(f for f in edited_files if f not in ref_set and not is_test_path(f)
                                       and not (any(x["kind"] == "write_file" for x in edits if x["file"] == f)
                                                and (SCRATCH_NAME.search(os.path.basename(f)) or "/" not in f))))
    m["scratch_files"] = sorted(set(f for f in edited_files if f not in ref_set and not is_test_path(f)
                                    and any(x["kind"] == "write_file" for x in edits if x["file"] == f)
                                    and (SCRATCH_NAME.search(os.path.basename(f)) or "/" not in f)))
    # recall of the reference's added lines inside the agent's edits (only to files the agent edited)
    agent_lines = set()
    for x in edits:
        if x["file"] in ref_set:
            agent_lines.update(x["new_lines"])
    ref_adds = [l for f in ref["files"] for l in added_lines(task["patch"], f)]
    hit = sum(1 for l in ref_adds if l in agent_lines)
    m["ref_added_n"] = len(ref_adds)
    m["ref_added_hit"] = hit
    m["ref_added_recall"] = hit / len(ref_adds) if ref_adds else None
    # reference files the agent never touched in any way
    m["ref_files_never_opened"] = [f for f in ref["files"] if f not in first_open]
    m["first_edit_any"] = min([x["t"] for x in edits if x["file"] in ref_set or not is_test_path(x["file"])
                               and x["file"] not in m["scratch_files"]] or [None]) if any(
        x["file"] in ref_set or (not is_test_path(x["file"]) and x["file"] not in m["scratch_files"]) for x in edits) else None

    # time breakdown (agent seconds).  llm_s+tool_s of each call is assigned to that call's phase.
    tb = defaultdict(float)
    for e in evs:
        tb[phase(e, ref_set)] += e["llm_s"] + e["tool_s"]
    covered = sum(tb.values())
    tb["tail_cut_off"] = max(0.0, AGENT_CAP_S - covered) if m["cap_hit"] else 0.0
    m["time"] = dict(tb)
    m["covered_s"] = covered
    # phases by call count
    pc = Counter(phase(e, ref_set) for e in evs)
    m["phase_calls"] = dict(pc)
    # how many seconds before the first successful non-scratch edit?
    m["evs"] = evs
    return m




def collect():
    tasks = load_tasks()
    rows = {name: load_csv(csvp) for name, csvp, _ in RUNS}
    solved_any = {iid for name in rows for iid, r in rows[name].items() if r["resolved"] == "1"}
    all_ids = sorted(rows[RUNS[0][0]])
    never = [i for i in all_ids if i not in solved_any]
    ms = []
    for name, csvp, tdir in RUNS:
        for iid in all_ids:
            ms.append(measure(name, iid, rows[name][iid], tasks[iid], load_trace(tdir, iid)))
    return tasks, rows, all_ids, never, solved_any, ms


# --------------------------------------------------------------------------------------
# extra mechanical measures
# --------------------------------------------------------------------------------------

READ_KEYS = {"filepath", "start_line", "end_line"}


def extra_measures(m):
    evs = m["evs"]
    calls = [e for e in evs if e["kind"] == "call"]
    # read_file calls whose argument names were mangled (e.g. 'start_line"'): the tool then returns the
    # file head instead of the requested range, silently
    m["read_bad_args"] = sum(1 for e in calls if e["name"] == "read_file" and set(e["args"]) - READ_KEYS)
    # tool-level errors returned to the model (edit/read with missing params, old_string not found, ...)
    m["tool_errors"] = sum(1 for e in calls if e["name"] in ("edit_file", "write_file", "read_file")
                           and isinstance(e["obs"], dict) and (e["obs"].get("status") == "error" or "error" in e["obs"]))
    # files deleted from the repo with rm (the patch then carries the deletion)
    rm = []
    for e in calls:
        c = cmd_text(e)
        if re.match(r"\s*rm\s", c):
            rm += [t for t in c.split()[1:] if not t.startswith("-")]
    m["rm_files"] = rm
    # files created by shell redirection (cat <<EOF > f.py, echo ... > f.py, tee f.py); write_file is tracked in `edits`
    shell_created = []
    for e in calls:
        c = cmd_text(e)
        shell_created += re.findall(r"(?:>|tee\s+)\s*([\w./-]+\.(?:py|txt|md|json|sh))", c)
    m["shell_created"] = sorted(set(shell_created))
    created = set(x["file"] for x in m["edits"] if x["kind"] == "write_file") | set(shell_created)
    ref_set = set(m["ref"]["files"])
    m["scratch_left"] = sorted(f for f in created if f not in ref_set and f not in set(rm))
    # successful non-scratch edits to source (anything not a test path and not scratch)
    m["src_edit_files"] = sorted(set(m["edited_ref_files"]) | set(m["edited_other_src"]))
    # last edit time to a non-scratch, non-test file
    ts = [x["t"] for x in m["edits"] if x["file"] in m["src_edit_files"]]
    m["last_src_edit_s"] = max(ts) if ts else None
    m["n_src_edits"] = len(ts)
    m["first_src_edit_s"] = min(ts) if ts else None
    # did the agent try to run a test / script after its last source edit?
    after = [e for e in calls if m["last_src_edit_s"] is not None and e["t_call"] > m["last_src_edit_s"] and phase(e, set(m["ref"]["files"])) == "run_python_or_tests"]
    m["ran_after_last_edit"] = bool(after)
    # was a pytest run attempted at all?
    m["pytest_runs"] = sum(1 for e in calls if e["name"] == "run_command" and "pytest" in cmd_text(e))
    # net effect of edits per file: count '+'/'-' lines in the diffs the edit tool reported
    net = defaultdict(lambda: [0, 0])
    for x in m["edits"]:
        for ln in x["diff"].splitlines():
            if ln.startswith("+") and not ln.startswith("+++"):
                net[x["file"]][0] += 1
            elif ln.startswith("-") and not ln.startswith("---"):
                net[x["file"]][1] += 1
    m["net_diff"] = {f: tuple(v) for f, v in net.items()}
    # reconstructed number of files in the final patch, to compare with the CSV's files_changed
    files = (set(m["edited_files"]) | set(rm) | set(shell_created)) - (set(rm) & created)
    # an edit that was later undone leaves no diff: every line an edit added was later removed again
    undone = set()
    for f in files:
        plus, minus, n = set(), set(), 0
        for x in m["edits"]:
            if x["file"] == f and x["kind"] == "edit_file":
                n += 1
                for ln in x["diff"].splitlines():
                    if ln.startswith("+") and not ln.startswith("+++"):
                        plus.add(norm_line(ln[1:]))
                    elif ln.startswith("-") and not ln.startswith("---"):
                        minus.add(norm_line(ln[1:]))
        if n >= 2 and plus and plus == minus:
            undone.add(f)
    m["undone_files"] = sorted(undone)
    m["recon_files_changed"] = len(files - undone)
    return m


def reverted(m, path):
    """True if the agent undid its own edits to `path` (every line it added was later removed again)."""
    return path in m["undone_files"]


# --------------------------------------------------------------------------------------
# JUDGED labels.  One entry per (task, run).  Written by reading each trace against the reference diff;
# check_manual() verifies the mechanical preconditions of each label, but the label itself is a judgement.
#
# tree  : what the working tree contained when the run ended, relative to the reference fix
#   NONE      no source change survives (never edited, edits reverted, or only scratch scripts)
#   WRONG     source changed, but not what the reference changes / not what the hidden tests exercise
#   PARTIAL   right direction, covers a fraction of the reference (or the half-edited tree is likely broken)
#   COMPLETE  behaviourally equivalent to the reference (judged by reading the diff; tests were not run)
#   (OVERFLOW runs end with NONE as well; the end state is recorded separately.)
# flags : task properties that make success depend on information the statement does not give
#   UNDERSPEC hidden tests assert names / values / exact output the statement does not determine
#   LARGE     reference is far bigger than one 4-minute attempt can write (>~300 lines or >~9 files)
# conf  : how sure the label is, from the trace alone: high / medium / low
# override: optional manual override of the rule-based budget class (see budget_class); "" = use the rule
# --------------------------------------------------------------------------------------

M = {}


def L(iid, run, tree, flags, conf, override, why):
    M[(iid, run)] = dict(tree=tree, flags=flags, conf=conf, override=override, why=why)


B1, B2, NG = "baseline-v1", "baseline-v2", "no-graph-v1"

# --- fastapi_14609: drop pydantic.v1; reference = 20 files, 192 added / 1855 deleted lines
L("fastapi_14609", B1, "PARTIAL", "LARGE", "high", "",
  "moved 3 helpers into _compat/v2.py (+32/-2 lines in 1 file) then ran out; 1 of 20 reference files edited, nothing deleted")
L("fastapi_14609", B2, "PARTIAL", "LARGE", "high", "",
  "rm'd 3 modules, edited 3 files (net -15/-5/-16 lines); routing.py and 14 other reference files untouched and still import them: tree likely unimportable")
L("fastapi_14609", NG, "PARTIAL", "LARGE", "high", "",
  "rm'd 2 modules, edited 3 files; still mid-way through dependencies/utils.py at the cap; routing.py untouched: tree likely unimportable")
# --- fastapi_15023: docs update; reference = one docs_src file, hidden test needs a NEW route name
L("fastapi_15023", B1, "WRONG", "UNDERSPEC", "high", "",
  "edited stream-data.md + tutorial001; reference edits tutorial002 and the test requires route /image/stream-no-async-yield-from; submitted at 182 s")
L("fastapi_15023", B2, "NONE", "UNDERSPEC", "high", "",
  "context overflow at 199 s after reading 8 docs files; no edit made; never opened the reference file")
L("fastapi_15023", NG, "WRONG", "UNDERSPEC", "high", "",
  "same wrong files as baseline-v1 (stream-data.md + tutorial001); never opened tutorial002")
# --- fastapi_15030: SSE; reference = 9 files, 525 added lines incl. new 222-line fastapi/sse.py
L("fastapi_15030", B1, "PARTIAL", "LARGE,UNDERSPEC", "high", "",
  "added a 28-line SSEResponse (hidden tests import EventSourceResponse and fastapi.sse.ServerSentEvent); submitted at 160 s")
L("fastapi_15030", B2, "PARTIAL", "LARGE,UNDERSPEC", "high", "",
  "same toy class, corrupted ORJSONResponse.render with a bad edit and spent 100+ s repairing it and debugging its own scratch test")
L("fastapi_15030", NG, "PARTIAL", "LARGE,UNDERSPEC", "high", "",
  "toy EventSourceResponse in responses.py (right name, wrong place: tests import fastapi.sse); escaped-quote docstring bug fixed at 212 s")
# --- fastapi_15785: iter_route_contexts; reference = 2 files, 66 added lines (public RouteContext + iter_route_contexts)
L("fastapi_15785", B1, "NONE", "UNDERSPEC", "medium", "maybe_low",
  "read routing.py in 48 calls; had _EffectiveRouteContext in view at 129 s; planned a METHOD on APIRouter while tests call a module-level iter_route_contexts(routes); no edit")
L("fastapi_15785", B2, "NONE", "UNDERSPEC", "medium", "maybe_low",
  "had _iter_routes_with_context in view at 107 s; same method-on-APIRouter plan; still reading include_router/_IncludedRouter at the cap; no edit")
L("fastapi_15785", NG, "NONE", "UNDERSPEC", "medium", "maybe_low",
  "had _iter_routes_with_context in view at 24 s and said it would implement iter_route_contexts on APIRouter at 76 s, but spent 170 more seconds reading 100-line chunks; no edit")
# --- requests_6629: pickling JSONDecodeError; reference = 10-line __reduce__
L("requests_6629", B1, "NONE", "", "high", "",
  "wrote the reference __reduce__ at 167 s, could not reproduce the bug (simplejson installed), reverted it at 193 s")
L("requests_6629", B2, "COMPLETE", "", "high", "",
  "edit identical in effect to the reference (__reduce__ -> CompatJSONDecodeError.__reduce__) at 210 s; verified; still unresolved")
L("requests_6629", NG, "NONE", "", "high", "",
  "wrote 12 scratch/debug scripts, repro passed without any fix, never edited exceptions.py")
# --- requests_6757: statement says 'enable testing on urllib3 1.26.x'; reference edits src (is_urllib3_1)
L("requests_6757", B1, "WRONG", "UNDERSPEC", "high", "",
  "edited only tox.ini (a protected config path the verifier resets): the submitted patch is effectively empty")
L("requests_6757", B2, "WRONG", "UNDERSPEC", "high", "",
  "opened compat.py at 96 s but edited only tox.ini (reset by the verifier)")
L("requests_6757", NG, "WRONG", "UNDERSPEC", "high", "",
  "edited only tox.ini (reset by the verifier)")
# --- requests_7502: hasattr(read) for file wrappers; reference = one-line change in _encode_files
L("requests_7502", B1, "COMPLETE", "", "medium", "",
  "hasattr(fp,'read') in _encode_files (+2 other sites), all four edits at 220-229 s; cap hit before any verification run; unresolved")
L("requests_7502", B2, "COMPLETE", "", "medium", "",
  "same three hasattr edits, submitted at 202 s, verdict 'failed'")
L("requests_7502", NG, "WRONG", "", "medium", "",
  "edited only _encode_params (line 161) at 231 s; the failing path is _encode_files, which it never changed")
# --- requests_7505: SupportsRead helper; reference = has_read() in _types + 3 call sites
L("requests_7505", B1, "COMPLETE", "", "medium", "",
  "is_supports_read helper in _types.py + all 3 call sites, same logic as reference has_read; cap hit at 230 s while writing a scratch test")
L("requests_7505", B2, "COMPLETE", "", "medium", "",
  "same helper + 3 call sites; submitted at 236 s; unresolved")
L("requests_7505", NG, "PARTIAL", "", "high", "",
  "added TypeGuard import + helper to _types.py at 231 s; models.py call sites never changed")
# --- rich_3061: 'extend_tabs' (really expand_tabs); reference adds Span.extend + Text.extend_style, 67 lines
L("rich_3061", B1, "NONE", "UNDERSPEC", "high", "",
  "statement says extend_tabs, method is expand_tabs; ~30 s lost; 39 calls reading Text/Style internals, zero edits")
L("rich_3061", B2, "PARTIAL", "UNDERSPEC", "medium", "",
  "one edit at 209 s to expand_tabs; hidden tests need a new Text.extend_style and exact Span lists the statement does not give")
L("rich_3061", NG, "NONE", "UNDERSPEC", "high", "",
  "same wrong-name detour; 40 calls, zero edits")
# --- rich_3930: graphemes; reference = 25 files, 12,170 added lines (generated Unicode tables)
L("rich_3930", B1, "PARTIAL", "LARGE,UNDERSPEC", "high", "",
  "first edit (a split_graphemes helper in cells.py) landed at 235 s after a 117 s single generation")
L("rich_3930", B2, "PARTIAL", "LARGE,UNDERSPEC", "high", "",
  "no edit until 226 s (imports in cells.py); one 108 s generation at 72-180 s produced only a read")
L("rich_3930", NG, "NONE", "LARGE,UNDERSPEC", "high", "",
  "read cells.py / emoji tests, probed chop_cells in a shell; last tool call at 195 s, next generation cut by the cap; no edit")
# --- rich_3942: 'Update to markdown styles'; reference = 2 files, exact new style table + snapshot
L("rich_3942", B1, "NONE", "UNDERSPEC", "high", "",
  "context overflow at 70 s while reading markdown.py + default_styles.py (opened both by 20 s); no edit")
L("rich_3942", B2, "NONE", "UNDERSPEC", "high", "",
  "context overflow at 66 s, same two files opened by 21 s; no edit")
L("rich_3942", NG, "NONE", "UNDERSPEC", "high", "",
  "read both files by 30 s, then spent 200 s looking for what 'update' means; no edit")
# --- rich_4070: defer imports; reference = 9 files, statement lists the changes in a table
L("rich_4070", B1, "PARTIAL", "", "high", "",
  "logging.py done by 101 s; console.py: removed zlib/getpass/escape/Pretty/render_scope imports without adding deferred imports -> NameErrors; cut at 241 s")
L("rich_4070", B2, "PARTIAL", "", "high", "",
  "logging.py done by 67 s; console.py edits at 204-231 s only touched inspect->sys._getframe (and deleted the stack() fallback); getpass deferral never started")
L("rich_4070", NG, "PARTIAL", "", "high", "",
  "logging.py done by 74 s; console.py: removed inspect/zlib/getpass/escape imports at 162 s with no deferred imports -> NameErrors; cut at 214 s")
# --- extra row: not one of the 12, but a failure of a task that resolves in the other two runs
L("rich_3454", NG, "COMPLETE", "", "high", "",
  "correct one-char regex fix at 31 s; also added a test line at the same spot the hidden test_patch edits -> 'Failed to apply test_patch'")

def budget_class(m, lab):
    """Rule-based answer to: could more time / more tool calls plausibly have changed this run's verdict?

    Order matters: the first rule that fires wins.  The rules encode what the trace shows, not a prediction
    of whether a longer run WOULD have resolved.
      config_overflow     died of a context-window error; more time is irrelevant, the fix is max_output_tokens/prompt size
      already_complete    working tree already behaviourally matches the reference; more time cannot add to it
      stopped_on_own      the agent called submit_patch / stopped with time left; a bigger cap would not have been used
      requests_capped     cap hit, no flags, but on psf/requests, where 0 of 5 judged-complete patches resolved: more time
                          can at best reach COMPLETE, which has not been enough
      too_large           cap hit; the reference is >~300 lines or >=9 files; far more than 4 min of generation
      info_missing        cap hit; hidden tests assert names/values the statement does not give
      maybe_more_time     cap hit, on-target work in progress, nothing structural in the way
    """
    if lab.get("override"):
        return lab["override"]
    if m["ctx_overflow"]:
        return "config_overflow"
    if lab["tree"] == "COMPLETE":
        return "already_complete"
    if not m["cap_hit"]:
        return "stopped_on_own"
    if m["iid"].startswith("requests_"):
        return "requests_capped"
    if "LARGE" in lab["flags"]:
        return "too_large"
    if "UNDERSPEC" in lab["flags"]:
        return "info_missing"
    return "maybe_more_time"


TREE_ORDER = ["NONE", "WRONG", "PARTIAL", "COMPLETE"]


def check_manual(ms_by_key, never):
    """Fail loudly if a judged label contradicts the mechanical evidence."""
    problems = []
    for (iid, run), lab in M.items():
        m = ms_by_key[(iid, run)]
        tree = lab["tree"]
        src = set(m["src_edit_files"])
        if tree == "NONE":
            net_zero = bool(src) and all(reverted(m, f) for f in src)
            if src and not net_zero:
                problems.append(f"{iid}/{run}: NONE but source edited: {sorted(src)}")
        if tree in ("PARTIAL", "COMPLETE") and not src:
            problems.append(f"{iid}/{run}: {tree} but no source edit recorded")
        if tree == "COMPLETE" and not set(m["edited_ref_files"]):
            problems.append(f"{iid}/{run}: COMPLETE but no reference file edited")
        if tree == "WRONG" and iid.startswith("requests_6757") and m["edited_ref_files"]:
            problems.append(f"{iid}/{run}: WRONG but a reference file was edited")
        if iid == "requests_6757" and not (m["edited_files"] == ["tox.ini"]):
            problems.append(f"{iid}/{run}: expected only tox.ini edited, got {m['edited_files']}")
        if iid == "fastapi_15023" and m["edited_ref_files"]:
            problems.append(f"{iid}/{run}: edited the reference file after all")
        if iid != "rich_3454" and not m["cap_hit"] and not m["ctx_overflow"] and not m["submitted"]:
            problems.append(f"{iid}/{run}: ended neither by cap, overflow nor submit_patch")
        if iid == "rich_3942" and run != NG and not m["ctx_overflow"]:
            problems.append(f"{iid}/{run}: expected a context overflow")
        if "LARGE" in lab["flags"]:
            r = m["ref"]
            if not (r["n_added"] + r["n_deleted"] > 300 or r["n_files"] >= 9):
                problems.append(f"{iid}/{run}: LARGE but reference is only {r['n_files']} files / {r['n_added']}+{r['n_deleted']} lines")
        if lab["conf"] not in ("high", "medium", "low") or lab["tree"] not in TREE_ORDER:
            problems.append(f"{iid}/{run}: bad label values")
    expected = {(i, r) for i in never for r, _, _ in RUNS}
    missing = expected - set(M)
    if missing:
        problems.append(f"unlabelled task-runs: {sorted(missing)}")
    return problems


# --------------------------------------------------------------------------------------
# reporting
# --------------------------------------------------------------------------------------

def fmt_t(x):
    return "-" if x is None else f"{x:.0f}"


def median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def ended_how(m):
    if m["ctx_overflow"]:
        return "overflow"
    if m["apply_fail"]:
        return "test_patch_apply_error"
    if m["cap_hit"]:
        return "cap(time)"
    if m["submitted"]:
        return "submitted"
    return "stopped"


def evidence(m, lab):
    ref = m["ref"]
    parts = []
    fo = m["first_open"]
    if fo:
        f, t = min(fo.items(), key=lambda kv: kv[1])
        parts.append(f"first opened ref file {f.split('/')[-1]} @{t:.0f}s")
    else:
        parts.append("never opened any ref file")
    if m["src_edit_files"]:
        parts.append(f"first src edit @{m['first_src_edit_s']:.0f}s, last @{m['last_src_edit_s']:.0f}s")
    else:
        parts.append("no src edit")
    parts.append(f"ref files edited {len(m['edited_ref_files'])}/{ref['n_files']}")
    return "; ".join(parts)


CHARS_PER_TOKEN = 3.5  # ASSUMPTION (typical for source code); the floor below scales linearly with it


def typing_floor_s(task, tok_per_s):
    """Seconds the model would need just to EMIT the reference's added lines at its measured speed,
    ignoring all reading, reasoning and tool overhead.  A lower bound, not an estimate."""
    chars = sum(len(l) - 1 for l in task["patch"].splitlines() if l.startswith("+") and not l.startswith("+++"))
    return chars / CHARS_PER_TOKEN / tok_per_s


def print_task_overview(tasks, rows, all_ids, never, tok_per_s):
    print("\n== 1. THE 16 DEV TASKS: reference size vs outcome ==")
    print(f"measured generation speed over all 48 runs: {tok_per_s:.1f} completion tokens per agent-second; "
          f"typing floor assumes {CHARS_PER_TOKEN} chars/token")
    print(f"{'task':15} {'resolved/3':>10} {'ref files':>9} {'+lines':>7} {'-lines':>7} {'hidden test files':>18} {'typing floor s':>15}")
    for iid in all_ids:
        r = ref_info(tasks[iid])
        res = sum(int(rows[n][iid]["resolved"]) for n, _, _ in RUNS)
        print(f"{iid:15} {res:>10} {r['n_files']:>9} {r['n_added']:>7} {r['n_deleted']:>7} {len(r['test_files']):>18} {typing_floor_s(tasks[iid], tok_per_s):>15.0f}")
    res_sizes = [ref_info(tasks[i])["n_added"] for i in all_ids if i not in never]
    un_sizes = [ref_info(tasks[i])["n_added"] for i in never]
    print(f"median added lines in reference: resolved tasks {median(res_sizes)} (n={len(res_sizes)}); "
          f"never-resolved {median(un_sizes)} (n={len(un_sizes)})")
    res_f = [ref_info(tasks[i])["n_files"] for i in all_ids if i not in never]
    un_f = [ref_info(tasks[i])["n_files"] for i in never]
    print(f"median reference files: resolved {median(res_f)}; never-resolved {median(un_f)}")
    small = [i for i in never if ref_info(tasks[i])["n_added"] <= 15 and ref_info(tasks[i])["n_files"] <= 2]
    print(f"never-resolved tasks with a tiny reference (<=15 added lines, <=2 files): {small}")


def print_table(ms_by_key, never):
    print("\n== 2. TASK x RUN ==")
    hdr = f"{'task':14} {'run':12} {'tree':8} {'ended':10} {'end_s':>5} {'calls':>5} {'conf':6} {'flags':16} {'more-budget class':16}"
    print(hdr)
    order = sorted(M, key=lambda k: (k[0], [r for r, _, _ in RUNS].index(k[1])))
    for k in order:
        m, lab = ms_by_key[k], M[k]
        print(f"{k[0]:14} {k[1]:12} {lab['tree']:8} {ended_how(m):10} {m['agent_end_s']:5.0f} {m['tool_calls']:5} {lab['conf']:6} {lab['flags']:16} {budget_class(m, lab):16}")
        print(f"{'':14} evidence: {evidence(m, lab)}")
        print(f"{'':14} judged  : {lab['why']}")


def print_counts(ms_by_key, never):
    print("\n== 3. COUNTS (36 task-runs = 12 never-resolved tasks x 3 runs; the rich_3454 extra row is excluded) ==")
    keys = [k for k in M if k[0] in never]
    assert len(keys) == 36, len(keys)
    by_tree = Counter(M[k]["tree"] for k in keys)
    print("tree state at the end:", {t: by_tree[t] for t in TREE_ORDER})
    by_end = Counter(ended_how(ms_by_key[k]) for k in keys)
    print("how the run ended:", dict(by_end))
    cross = Counter((M[k]["tree"], ended_how(ms_by_key[k])) for k in keys)
    for t in TREE_ORDER:
        print(f"  {t:9}", {e: cross[(t, e)] for e in ("overflow", "cap(time)", "submitted", "stopped") if cross[(t, e)]})
    flags = Counter()
    for k in keys:
        for f in filter(None, M[k]["flags"].split(",")):
            flags[f] += 1
    print("task-property flags (task-runs):", dict(flags))
    per_task = defaultdict(list)
    for k in keys:
        per_task[k[0]].append(M[k]["flags"])
    print("tasks flagged UNDERSPEC:", sorted(t for t, f in per_task.items() if all("UNDERSPEC" in x for x in f)))
    print("tasks flagged LARGE   :", sorted(t for t, f in per_task.items() if all("LARGE" in x for x in f)))
    print("tasks with neither flag:", sorted(t for t, f in per_task.items() if not any(x for x in f)))
    conf = Counter(M[k]["conf"] for k in keys)
    print("label confidence:", dict(conf))
    bud = Counter(budget_class(ms_by_key[k], M[k]) for k in keys)
    print("could more time / tool calls plausibly change the verdict? (rule-based class, task-runs):")
    for c, n in bud.most_common():
        tasks_ = sorted({k[0] for k in keys if budget_class(ms_by_key[k], M[k]) == c})
        print(f"   {c:17} {n:2}  {tasks_}")
    # caps
    maxcalls = max(ms_by_key[k]["tool_calls"] for k in keys)
    print(f"tool-call cap is 60: max tool calls used by any of the 36 = {maxcalls}; runs at >=55 calls: "
          f"{sum(1 for k in keys if ms_by_key[k]['tool_calls'] >= 55)}; max agent steps = "
          f"{max(ms_by_key[k]['n_agent_steps'] for k in keys)} (turn cap 100)")
    caps = [k for k in keys if ms_by_key[k]["cap_hit"]]
    print(f"cap hits: {len(caps)}; all are time caps: "
          f"{all('session timeout' in ms_by_key[k]['error'] for k in caps)}")


def print_time(ms_all, ms_by_key, never):
    print("\n== 4. WHERE THE AGENT SECONDS WENT ==")
    cats = ["explore", "scratch_script", "run_python_or_tests", "edit", "edit_testlike", "submit", "lost_turn", "tail_cut_off"]

    def agg(sel, label):
        n = len(sel)
        tot = defaultdict(float)
        for m in sel:
            for c, v in m["time"].items():
                tot[c] += v
        T = sum(tot.values()) or 1
        print(f"{label} (n={n}, mean agent s {T / n:.0f}):")
        print("   " + "  ".join(f"{c}={100 * tot[c] / T:4.1f}%" for c in cats))
        llm = sum(e["llm_s"] for m in sel for e in m["evs"])
        tool = sum(e["tool_s"] for m in sel for e in m["evs"] if e["kind"] == "call")
        tok = defaultdict(float)
        for m in sel:
            for e in m["evs"]:
                tok[phase(e, set(m["ref"]["files"]))] += e["tokens"]
        TT = sum(tok.values()) or 1
        print("   completion tokens by the kind of step they ended in: " + "  ".join(f"{c}={100 * tok[c] / TT:4.1f}%" for c in cats if c != "tail_cut_off"))
        print(f"   model-generation wait {100 * llm / (llm + tool):.1f}% of covered seconds, tool execution {100 * tool / (llm + tool):.1f}%")
        print(f"   median first successful src edit: {fmt_t(median([m['first_src_edit_s'] for m in sel]))}s "
              f"(runs with no src edit: {sum(1 for m in sel if m['first_src_edit_s'] is None)}/{n}); "
              f"median first ref-file touch: {fmt_t(median([min(m['first_open'].values()) if m['first_open'] else None for m in sel]))}s")
        gens = [e["llm_s"] for m in sel for e in m["evs"]]
        long_ = [g for g in gens if g > 30]
        print(f"   single model generations >30 s: {len(long_)} of {len(gens)} calls, carrying {100 * sum(long_) / (sum(gens) or 1):.0f}% of all generation time; "
              f"longest {max(gens):.0f} s")
        print(f"   tool calls: median {median([m['tool_calls'] for m in sel]):.0f}; completion tokens/run median {median([m['completion_tokens'] for m in sel]):.0f}; "
              f"tokens per agent-second {sum(m['completion_tokens'] for m in sel) / sum(sum(m['time'].values()) for m in sel):.1f}")

    keys = [k for k in M if k[0] in never]
    unresolved = [ms_by_key[k] for k in keys]
    resolved = [m for m in ms_all if m["resolved"] == 1]
    agg(unresolved, "UNRESOLVED 36")
    agg(resolved, "RESOLVED (4 tasks x 3 runs, minus the 1 lost in no-graph = 11)")
    for tree in TREE_ORDER:
        sel = [ms_by_key[k] for k in keys if M[k]["tree"] == tree]
        if sel:
            agg(sel, f"UNRESOLVED / tree={tree}")
    # time to first edit, by task, for runs that never got there
    firsts = [min(m["first_open"].values()) if m["first_open"] else None for m in unresolved]
    surf = [min(m["first_surfaced"].values()) if m["first_surfaced"] else None for m in unresolved]
    print("localisation (36 unresolved task-runs): a reference file was opened/read/edited by 30 s in "
          f"{sum(1 for x in firsts if x is not None and x <= 30)}, between 30 and 100 s in {sum(1 for x in firsts if x is not None and 30 < x <= 100)}, "
          f"later in {sum(1 for x in firsts if x is not None and x > 100)}, never in {sum(1 for x in firsts if x is None)}; "
          f"a reference file's path appeared in some tool output or command in {sum(1 for x in surf if x is not None)}/36")
    print("seconds of the 240 s cap still unused when the run stopped on its own (submitted / stopped):")
    early = [ms_by_key[k] for k in keys if ended_how(ms_by_key[k]) in ("submitted", "stopped")]
    print("   ", [(m["iid"], m["run"], round(AGENT_CAP_S - m["agent_end_s"])) for m in early])


def print_quality(ms_all, ms_by_key, never):
    print("\n== 5. TOOL-USE FRICTION (all 48 task-runs; resolved vs not) ==")
    for label, sel in (("resolved", [m for m in ms_all if m["resolved"] == 1]),
                       ("unresolved", [m for m in ms_all if m["resolved"] == 0])):
        n = len(sel)
        print(f"{label:11} n={n}: tool errors/run {sum(m['tool_errors'] for m in sel) / n:.2f}; read_file calls with mangled arg names "
              f"{sum(m['read_bad_args'] for m in sel)} (in {sum(1 for m in sel if m['read_bad_args'])} runs); malformed/lost turns "
              f"{sum(m['lost_turns'] for m in sel)}; runs that ran pytest {sum(1 for m in sel if m['pytest_runs'])}/{n}; "
              f"runs leaving scratch files in the patch {sum(1 for m in sel if m['scratch_left'])}/{n}")
    # scratch files in patch for the plausible-complete requests runs
    comp = [k for k in M if M[k]["tree"] == "COMPLETE" and k[0] in never]
    print("COMPLETE-but-unresolved runs and scratch files left in the patch:")
    for k in comp:
        print("   ", k, ms_by_key[k]["scratch_left"])
    # test files edited
    print("runs that edited a test file (tests/ or test_*.py), with verdict:")
    for m in ms_all:
        tf = [f for f in m["edited_test_files"]]
        if tf:
            print("   ", m["iid"], m["run"], tf, "resolved" if m["resolved"] else m["outcome"])
    # requests
    print("\nrequests_* tasks, all 12 task-runs resolved:", sum(m["resolved"] for m in ms_all if m["iid"].startswith("requests_")),
          "/ 12;  fastapi+rich tasks resolved:", sum(m["resolved"] for m in ms_all if not m["iid"].startswith("requests_")), "/ 36")


def print_reconstruction(ms_all):
    ok = sum(1 for m in ms_all if m["recon_files_changed"] == m["files_changed_csv"])
    print(f"\n== 5b. RECONSTRUCTION CHECK ==\nfiles in the final patch rebuilt from tool calls (edit_file/write_file/rm/shell redirects) "
          f"== CSV files_changed in {ok}/{len(ms_all)} task-runs")
    for m in ms_all:
        if m["recon_files_changed"] != m["files_changed_csv"]:
            print("   mismatch:", m["iid"], m["run"], m["recon_files_changed"], m["files_changed_csv"])


def print_matrix(ms_by_key, never):
    print("\n== 2b. TREE STATE PER TASK (baseline-v1 / baseline-v2 / no-graph-v1) ==")
    for iid in never:
        print(f"{iid:14}", " / ".join(f"{M[(iid, r)]['tree']:8}" for r, _, _ in RUNS), " ", ",".join(sorted({f for r, _, _ in RUNS for f in M[(iid, r)]['flags'].split(',') if f})) or "-")


def print_progress(ms_by_key, never):
    print("\n== 7. PROGRESS RATE OF CAPPED PARTIAL RUNS (crude; extrapolates linearly in reference files, which differ a lot in size) ==")
    print(f"{'task':14} {'run':12} {'src edits':>9} {'1st->last s':>12} {'ref files done':>14} {'extrapolated s to finish':>25}")
    for k in sorted(M):
        m, lab = ms_by_key[k], M[k]
        if k[0] not in never or lab["tree"] != "PARTIAL" or not m["cap_hit"]:
            continue
        n_ref, done = m["ref"]["n_files"], len(m["edited_ref_files"])
        first = m["first_src_edit_s"]
        ext = first + (n_ref / done) * (AGENT_CAP_S - first) if done and first is not None else None
        print(f"{k[0]:14} {k[1]:12} {m['n_src_edits']:>9} {fmt_t(first):>5}->{fmt_t(m['last_src_edit_s']):>5} {done:>6}/{n_ref:<7} {fmt_t(ext):>25}")


def print_requests_anomaly(ms_by_key):
    print("\n== 6. REQUESTS ANOMALY ==")
    comp = [k for k in M if M[k]["tree"] == "COMPLETE" and k[0].startswith("requests_")]
    print(f"task-runs judged behaviourally complete: {len(comp)}; all unresolved; all on psf/requests:", sorted(comp))
    print("harness verification wall-clock after agent stop (wall_s - agent_end_s):")
    for repo in ("requests", "fastapi", "rich"):
        d = [m["wall_s"] - m["agent_end_s"] for k, m in ms_by_key.items() if k[0].startswith(repo + "_")]
        print(f"   {repo:9} median {median(d):.0f}s (n={len(d)})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quiet", action="store_true", help="only run the checks")
    args = ap.parse_args()
    tasks, rows, all_ids, never, solved_any, ms = collect()
    ms = [extra_measures(m) for m in ms]
    by_key = {(m["iid"], m["run"]): m for m in ms}
    problems = check_manual(by_key, never)
    if problems:
        print("LABEL CHECK FAILED:")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print(f"label checks: {len(M)} labels agree with the mechanical evidence")
    print("never resolved in any of the 3 runs:", len(never), never)
    if args.quiet:
        return
    tok_per_s = sum(m["completion_tokens"] for m in ms) / sum(m["covered_s"] for m in ms)
    print_task_overview(tasks, rows, all_ids, never, tok_per_s)
    print_table(by_key, never)
    print_matrix(by_key, never)
    print_counts(by_key, never)
    print_time(ms, by_key, never)
    print_quality(ms, by_key, never)
    print_reconstruction(ms)
    print_requests_anomaly(by_key)
    print_progress(by_key, never)


if __name__ == "__main__":
    main()
