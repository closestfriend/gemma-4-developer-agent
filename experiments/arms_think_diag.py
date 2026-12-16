#!/usr/bin/env python3
"""What did the think-1k and diag-8min arms change?  Read-only analysis of eval/ + evidence/.

Run from the repo root:   python3 experiments/arms_think_diag.py [--section NAME ...]
Sections: outcomes, diag, think, rich3454, overflow, requests, checks   (default: all)

Reuses experiments/failure_modes.py (measure / extra_measures / events); it does not fork it.

Inputs (all read-only)
  eval/{baseline-v1,baseline-v2,no-graph-v1}-2026-10-02.csv, eval/{think-1k-v1,diag-8min-v1}-2026-10-03.csv
  eval/<run>-traces/trace_<id>.json,  evidence/tasks.jsonl

MEASURED (mechanical, from traces/CSV): outcomes, timings, call counts, token counts, which files were edited and
when, tool errors, prompt sizes, verification time (wall_clock_s - last agent timestamp).
JUDGED (by reading traces against the reference diff): the DIAG_LABELS dict below.  The script prints the
mechanical evidence beside each label and fails loudly if a label contradicts it (see check_labels).
NOTHING IS EXECUTED: no patch is applied and no test is run.  "Equivalent to the reference" is a reading.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics as st
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import failure_modes as fm  # noqa: E402

ROOT = fm.ROOT
RUNS = {  # code: (csv, trace dir, agent cap seconds)
    "b1": ("eval/baseline-v1-2026-10-02.csv", "eval/baseline-v1-traces", 240.0),
    "b2": ("eval/baseline-v2-2026-10-02.csv", "eval/baseline-v2-traces", 240.0),
    "ng": ("eval/no-graph-v1-2026-10-02.csv", "eval/no-graph-v1-traces", 240.0),
    "tk": ("eval/think-1k-v1-2026-10-03.csv", "eval/think-1k-v1-traces", 240.0),
    "dg": ("eval/diag-8min-v1-2026-10-03.csv", "eval/diag-8min-v1-traces", 480.0),
}
BASE_CAP = 240.0
NEVER = ["fastapi_14609", "fastapi_15023", "fastapi_15030", "fastapi_15785", "requests_6629", "requests_6757",
         "requests_7502", "requests_7505", "rich_3061", "rich_3930", "rich_3942", "rich_4070"]
RESOLVED4 = ["fastapi_13537", "fastapi_14372", "rich_3454", "rich_3905"]

# ---------------------------------------------------------------------------------------------------------
# JUDGED labels for diag-8min on the 12 never-resolved tasks.  Categories reuse failure-modes-2026-10-03.md:
#   A1 context overflow, no edit   A2 read/probed, no source edit   A3 right fix written then reverted
#   B  edited, but not what the reference changes / not what the tests exercise
#   C  on target but incomplete when the run ended   D  behaviourally equivalent to the reference (by reading)
# "vs_base" = how this compares with the SAME task in the other four runs (b1, b2, ng, tk).
# ---------------------------------------------------------------------------------------------------------
DIAG_LABELS = {
    "fastapi_14609": ("C", "high", "4 of 20 ref files edited (b1 1, b2 3, tk 3); rm of temp_pydantic_v1_params.py and _compat/v1.py; "
                      "routing.py:640,680 still call annotation_is_pydantic_v1 whose import (step 53) and definition (step 18) were removed; "
                      "3 edits (steps 56-58) never applied (missing old_string)", "more files, same unfinished-refactor state"),
    "fastapi_15023": ("B", "high", "docs + tutorial001 edited; reference edits only tutorial002 (never opened); submitted at 244 s", "same as b1"),
    "fastapi_15030": ("C", "high", "SSEResponse in responses.py (reference: new module fastapi/sse.py, ServerSentEvent); submitted at 141 s, 339 s unused", "same as b1"),
    "fastapi_15785": ("B", "high", "first edit at 232 s: iter_route_contexts() added as a METHOD, inside the wrong class (_IncludedRouter, not APIRouter; "
                      "AttributeError at 318 s); tests call a module-level iter_route_contexts(routes) and need RouteContext; never fixed", "other 4 runs: 0 edits"),
    "requests_6629": ("D", "high", "adds __reduce__ -> CompatJSONDecodeError.__reduce__(self): the reference line, minus docstring; submitted at 359 s; "
                      "reproduce_issue.py left in patch (2 files)", "b2 had the same patch by 210 s"),
    "requests_6757": ("B", "high", "tox.ini only (reference: compat.py + utils.py); submitted at 130 s, 350 s unused", "same as b1/b2/ng/tk"),
    "requests_7502": ("D", "medium", "hasattr(fp,'read') at the reference site (+2 extra sites); scratch removed before 2nd submit: 1 file", "b1/b2 same logic, with scratch files"),
    "requests_7505": ("D", "medium", "inline hasattr(data,'read') at the 2 remaining sites (the fp site already had it at base); no helper; 1 file", "b1/b2 same logic, with scratch files"),
    "rich_3061": ("A2", "high", "0 source edits in 461 s; one 103 s generation (3,532 tokens); 3 scratch scripts testing that expand_tabs already works", "b2 made 1 edit; others 0"),
    "rich_3930": ("C", "high", "'graphemes' helper + set_cell_size/chop_cells edits in cells.py (first edit 241 s); tests import split_graphemes, CellSpan, split_text", "b1/b2: one edit; ng/tk: none"),
    "rich_3942": ("A1", "high", "21 calls (reads, greps, one pytest), 0 edits; context overflow at 317 s (prompt 13,669 + 2,382-token step)", "b1/b2 overflowed at 66-70 s; ng/tk reached the cap with 0 edits"),
    "rich_4070": ("C", "high", "4 of 9 ref files (b1/b2/tk 2); deferred pretty/scope/getpass/escape/zlib imports added; but top-level 'import inspect' removed "
                  "while console.py:1904 'inspect.currentframe' (default arg) and :1933 'inspect.stack()' remain; theme.py 'import configparser' removed "
                  "with no deferred import; 0 python/pytest invocations", "more files than b1/b2/tk, same unverified-refactor defect"),
}


# categories assigned in failure-modes-2026-10-03.md section 2 (b1, b2, ng); copied, not recomputed
REPORT_CATS = {
    "fastapi_14609": ("C", "C", "C"), "fastapi_15023": ("B", "A1", "B"), "fastapi_15030": ("C", "C", "C"),
    "fastapi_15785": ("A2", "A2", "A2"), "requests_6629": ("A3", "D", "A2"), "requests_6757": ("B", "B", "B"),
    "requests_7502": ("D", "D", "B"), "requests_7505": ("D", "D", "C"), "rich_3061": ("A2", "C", "A2"),
    "rich_3930": ("C", "C", "A2"), "rich_3942": ("A1", "A1", "A2"), "rich_4070": ("C", "C", "C"),
}


# ---------------------------------------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------------------------------------

def relabel(row):
    """CSV outcome with the cap-hit rule applied (error starting 'Agent exceeded' -> budget_exhausted)."""
    o = row["outcome"]
    if o == "error" and row["error"].startswith("Agent exceeded"):
        return "budget_exhausted"
    return o


def load_all():
    tasks = fm.load_tasks()
    M = {}
    rows_by_run = {}
    for k, (c, t, cap) in RUNS.items():
        fm.AGENT_CAP_S = cap
        rows = fm.load_csv(c)
        rows_by_run[k] = rows
        for iid, r in rows.items():
            m = fm.measure(k, iid, r, tasks[iid], fm.load_trace(t, iid))
            fm.extra_measures(m)
            m["label"] = relabel(r)
            m["trace"] = fm.load_trace(t, iid)
            m["verify_s"] = m["wall_s"] - m["agent_end_s"]
            M[(k, iid)] = m
    return tasks, rows_by_run, M


def how_ended(m):
    if m["resolved"]:
        return "resolved"
    if m["ctx_overflow"]:
        return "overflow"
    if m["apply_fail"]:
        return "apply-fail"
    if m["cap_hit"]:
        return "cap"
    if m["submitted"]:
        return "submitted"
    return m["outcome"]


def src_edits(m, lo=0.0, hi=1e9):
    """Successful edits to non-test, non-scratch files within [lo, hi] agent seconds."""
    return [x for x in m["edits"] if lo <= x["t"] <= hi and not fm.is_test_path(x["file"]) and x["file"] not in m["scratch_files"]]


def ref_files_edited(m, hi=1e9):
    rs = set(m["ref"]["files"])
    return sorted({x["file"] for x in m["edits"] if x["t"] <= hi and x["file"] in rs})


def calls_in(m, lo, hi):
    return [e for e in m["evs"] if e["kind"] == "call" and lo <= e["t_call"] < hi]


def py_runs(m):
    return sum(1 for e in m["evs"] if e["kind"] == "call" and e["name"] == "run_command"
               and re.search(r"python|pytest|mypy|ruff", e["args"].get("command", "")))


# ---------------------------------------------------------------------------------------------------------
# sections
# ---------------------------------------------------------------------------------------------------------

def sec_outcomes(M):
    print("\n## 1. Outcomes, 5 runs x 16 tasks (cap-hit relabel applied; R = resolved)")
    print("| task | " + " | ".join(RUNS) + " |")
    print("|---|" + "---|" * len(RUNS))
    for iid in RESOLVED4 + NEVER:
        cells = []
        for k in RUNS:
            m = M[(k, iid)]
            cells.append("R" if m["resolved"] else how_ended(m))
        print(f"| {iid} | " + " | ".join(cells) + " |")
    print("\nresolved per run:", {k: sum(M[(k, i)]["resolved"] for i in RESOLVED4 + NEVER) for k in RUNS})
    print("never-resolved tasks resolved anywhere in these 5 runs:",
          [i for i in NEVER if any(M[(k, i)]["resolved"] for k in RUNS)] or "none")


def sec_diag(M):
    print("\n## 2. diag-8min: what the extra 240 s / 60 calls bought on the 12 never-resolved tasks")
    print("agent window: baseline cap 240 s, diag cap 480 s.  'ref files' = files the reference patch adds or edits.")
    print("| task | ended (agent s) | calls | src edits <=240 / >240 | ref files edited <=240 / final / of | best other run (b1,b2,ng,tk) | py/pytest runs | judged | conf |")
    print("|---|---|---|---|---|---|---|---|---|")
    tot = Counter()
    for iid in NEVER:
        m = M[("dg", iid)]
        e1, e2 = len(src_edits(m, 0, 240)), len(src_edits(m, 240.0001, 1e9))
        r240, rend = ref_files_edited(m, 240), ref_files_edited(m)
        others = {k: len(ref_files_edited(M[(k, iid)])) for k in ("b1", "b2", "ng", "tk")}
        lab = DIAG_LABELS[iid]
        calls_after = len(calls_in(m, 240, 1e9))
        tot["calls_after_240"] += calls_after
        tot["calls"] += len([e for e in m["evs"] if e["kind"] == "call"])
        tot["edits_after_240"] += e2
        tot["edits_before_240"] += e1
        ended = f"{how_ended(m)} {m['agent_end_s']:.0f}"
        print(f"| {iid} | {ended} | {m['tool_calls']} ({calls_after} after 240 s) | {e1} / {e2} | {len(r240)} / {len(rend)} / {m['ref']['n_files']} "
              f"| max {max(others.values())} ({','.join(k for k, v in others.items() if v == max(others.values()))}) | {py_runs(m)} | {lab[0]} | {lab[1]} |")
    print(f"\ncalls after 240 s: {tot['calls_after_240']} of {tot['calls']}; successful source edits <=240 s: {tot['edits_before_240']}, >240 s: {tot['edits_after_240']}")
    print("\nHow each diag run ended:", dict(Counter(how_ended(M[('dg', i)]) for i in NEVER)))
    print("Submitted by the agent itself, with agent time unused of the 480 s cap:")
    for iid in NEVER:
        m = M[("dg", iid)]
        if how_ended(m) == "submitted":
            print(f"  {iid}: last submit_patch at {max(e['t_call'] for e in m['evs'] if e['kind']=='call' and e['name']=='submit_patch'):.0f} s, "
                  f"agent end {m['agent_end_s']:.0f} s, unused {480 - m['agent_end_s']:.0f} s, verifier verdict '{m['csv']['outcome']}'")
    print("\nCategory of diag vs the same task in b1/b2/ng (older categories are copied from failure-modes-2026-10-03.md, section 2):")
    for iid in NEVER:
        old = REPORT_CATS[iid]
        new = DIAG_LABELS[iid][0]
        print(f"  {iid}: b1/b2/ng = {'/'.join(old)} -> dg = {new}   {'(seen before for this task)' if new in old else '(NEW for this task)'}")
    print("\nJudged detail (label is a reading; evidence is in the trace steps named):")
    for iid in NEVER:
        lab = DIAG_LABELS[iid]
        print(f"- {iid} [{lab[0]}/{lab[1]}]: {lab[2]}.  vs other runs: {lab[3]}")

    # late-window behaviour
    print("\n### Behaviour in the extra window (descriptive, small n)")
    def window_stats(lo, hi, exclude=()):
        n = ne = nf = rc = rce = bq = bqe = 0
        for iid in NEVER + RESOLVED4:
            if iid in exclude:
                continue
            for e in calls_in(M[("dg", iid)], lo, hi):
                n += 1
                if e["name"] == "edit_file":
                    ne += 1
                    nf += not (isinstance(e["obs"], dict) and e["obs"].get("status") == "ok")
                if e["name"] == "run_command":
                    rc += 1
                    err = isinstance(e["obs"], dict) and e["obs"].get("status") == "error"
                    rce += err
                    if '\\"' in e["args"].get("command", ""):
                        bq += 1
                        bqe += err
        return n, ne, nf, rc, rce, bq, bqe
    for name, lo, hi, ex in (("0-240 s", 0, 240, ()), (">240 s", 240, 1e9, ()), (">240 s without fastapi_14609", 240, 1e9, ("fastapi_14609",))):
        n, ne, nf, rc, rce, bq, bqe = window_stats(lo, hi, ex)
        print(f"  {name}: calls {n}; edit_file {ne} (failed {nf}); run_command {rc} (non-zero/err {rce}); "
              f"commands containing a literal backslash-quote {bq} (errored {bqe})")
    print("  Verification time after the agent stopped (wall_clock_s - last agent timestamp), diag:")
    rq = [M[("dg", i)]["verify_s"] for i in NEVER if i.startswith("requests_")]
    ot = [M[("dg", i)]["verify_s"] for i in NEVER + RESOLVED4 if not i.startswith("requests_") and M[("dg", i)]["verify_s"] >= 0]
    print(f"    requests_* (n={len(rq)}): median {st.median(rq):.0f} s, range {min(rq):.0f}-{max(rq):.0f};  other tasks (n={len(ot)}): median {st.median(ot):.0f} s")


def sec_think(M):
    print("\n## 3. think-1k: where did the saved reasoning go?")
    ids = RESOLVED4 + NEVER
    print("### 3a. Step and token statistics, agent steps with a timestamp <=240 s (same window for every run)")
    print("| run | agent steps | completion tokens | mean tok/step | median | steps >1100 tok (n / share of tokens) | steps 400-1100 tok (n / share) | max tok in one step | max message chars (whole trace) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for k in RUNS:
        toks, msgs = [], []
        for iid in ids:
            tr = M[(k, iid)]["trace"]
            for s in tr["steps"][2:]:
                if s["source"] != "agent" or not s.get("metrics"):
                    continue
                if float(s["extra"].get("elapsed_s") or 0) > BASE_CAP:
                    continue
                toks.append(s["metrics"]["completion_tokens"])
        allmsg = [len(s.get("message") or "") for iid in ids for s in M[(k, iid)]["trace"]["steps"][2:] if s["source"] == "agent"]
        big = [t for t in toks if t > 1100]
        mid = [t for t in toks if 400 < t <= 1100]
        T = sum(toks)
        print(f"| {k} | {len(toks)} | {T} | {T / len(toks):.0f} | {st.median(toks):.0f} | {len(big)} / {sum(big) / T:.0%} | {len(mid)} / {sum(mid) / T:.0%} | {max(toks)} | {max(allmsg)} |")
    print("(dg here is only its first 240 s, i.e. a fifth baseline-like sample; ng = no-graph.)")

    print("\n### 3b. Whole-trace totals (agent steps, completion tokens) -- NOT comparable across the 8-min run")
    for k in RUNS:
        fmx = [M[(k, i)]["trace"]["final_metrics"] for i in ids]
        print(f"  {k}: total_steps {sum(f['total_steps'] for f in fmx)}, completion tokens {sum(f['total_completion_tokens'] for f in fmx)}, "
              f"mean tokens per task {sum(f['total_completion_tokens'] for f in fmx) / 16:.0f}")
    print("  Tokens per task are bounded by the time cap (about 29 tokens/s x 240 s), so 'total tokens unchanged' follows from the cap and says nothing about behaviour.")

    print("\n### 3c. What the steps were: tool calls and edits (<=240 s)")
    print("| run | read_file | run_command | edit_file | write_file | search_similar_code | submit_patch | py/pytest runs | tasks with >=1 source edit | source edits | median first source edit (s) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for k in RUNS:
        names = Counter()
        n_edit_tasks = n_edits = pyr = 0
        firsts = []
        for iid in ids:
            m = M[(k, iid)]
            for e in calls_in(m, 0, BASE_CAP + 0.0001):
                names[e["name"]] += 1
                if e["name"] == "run_command" and re.search(r"python|pytest|mypy|ruff", e["args"].get("command", "")):
                    pyr += 1
            se = src_edits(m, 0, BASE_CAP)
            n_edits += len(se)
            if se:
                n_edit_tasks += 1
                firsts.append(min(x["t"] for x in se))
        print(f"| {k} | {names['read_file']} | {names['run_command']} | {names['edit_file']} | {names['write_file']} | {names['search_similar_code']} | {names['submit_patch']} "
              f"| {pyr} | {n_edit_tasks} / 16 | {n_edits} | {st.median(firsts):.0f} |")

    print("\n### 3c2. The four tasks every run resolves (rich_3454 excepted where it did not): agent end (s) / agent steps / source edits")
    print("| task | " + " | ".join(RUNS) + " |")
    print("|---|" + "---|" * len(RUNS))
    for iid in RESOLVED4:
        cells = []
        for k in RUNS:
            m = M[(k, iid)]
            cells.append(f"{m['agent_end_s']:.0f} s / {m['n_agent_steps']} / {len(src_edits(m))}" + ("" if m["resolved"] else f" ({how_ended(m)})"))
        print(f"| {iid} | " + " | ".join(cells) + " |")

    print("\n### 3d. Per task: source edits <=240 s / agent steps / outcome (tk vs the two baselines)")
    print("| task | b1 | b2 | ng | tk | dg(first 240 s) |")
    print("|---|---|---|---|---|---|")
    for iid in ids:
        cells = []
        for k in ("b1", "b2", "ng", "tk", "dg"):
            m = M[(k, iid)]
            nsteps = sum(1 for e in m["evs"] if e["t_call"] <= BASE_CAP)
            cells.append(f"{len(src_edits(m, 0, BASE_CAP))} ed / {nsteps} st / {'R' if m['resolved'] else how_ended(m)}")
        print(f"| {iid} | " + " | ".join(cells) + " |")
    tk_no = [i for i in ids if not src_edits(M[('tk', i)], 0, BASE_CAP)]
    b_no = {k: [i for i in ids if not src_edits(M[(k, i)], 0, BASE_CAP)] for k in ("b1", "b2", "ng", "dg")}
    print("\ntasks with no source edit by 240 s:")
    print("  tk:", tk_no)
    for k, v in b_no.items():
        print(f"  {k}:", v)
    print("  in tk only (no edit in tk, an edit in both b1 and b2):", [i for i in tk_no if all(src_edits(M[(k, i)], 0, BASE_CAP) for k in ("b1", "b2"))])


def sec_rich3454(M, tasks):
    print("\n## 4. rich_3454 in all five runs")
    hidden = tasks["rich_3454"]["test_patch"]
    print("hidden test_patch hunk(s):", re.findall(r"^@@ -(\d+)", hidden, re.M), "in", fm.diff_files(hidden))
    print("| run | outcome | source fix edit (agent s) | edits to tests/test_highlighter.py (hunk start line, +/- lines, agent s) | run_command pytest calls (prompt tokens, obs chars) | agent end |")
    print("|---|---|---|---|---|---|")
    for k in RUNS:
        m = M[(k, "rich_3454")]
        src = [(round(x["t"]), re.findall(r"^@@ -(\d+)", x["diff"], re.M)) for x in m["edits"] if x["file"] == "rich/highlighter.py"]
        tst = []
        for x in m["edits"]:
            if x["file"] == "tests/test_highlighter.py":
                plus = sum(1 for ln in x["diff"].splitlines() if ln.startswith("+") and not ln.startswith("+++"))
                minus = sum(1 for ln in x["diff"].splitlines() if ln.startswith("-") and not ln.startswith("---"))
                tst.append((re.findall(r"^@@ -(\d+)", x["diff"], re.M), f"+{plus}/-{minus}", round(x["t"])))
        prompts = {s["step_id"]: s["metrics"]["prompt_tokens"] for s in m["trace"]["steps"] if s.get("metrics")}
        py = [(prompts.get(e["step"]), len(e["obs_raw"])) for e in m["evs"] if e["kind"] == "call" and e["name"] == "run_command" and "pytest" in e["args"].get("command", "")]
        print(f"| {k} | {'R' if m['resolved'] else how_ended(m)} | {src} | {tst} | {py} | {m['agent_end_s']:.0f} s |")
    print("Reading: a test line inserted at 131-134 collides with the hidden hunk at 134; the same line at 143 does not.  "
          "ng left its line at 134 (apply failed); dg inserted at 131 and removed it again at ~166 s (resolved).")


def sec_overflow(M):
    print("\n## 5. Context-window overflows in all five full runs (CSV error contains ContextWindowExceeded)")
    print("| run | task | last successful prompt (tokens) | that step's completion | tool of the last step | its observation (chars) | agent end s |")
    print("|---|---|---|---|---|---|---|")
    n = 0
    for k in RUNS:
        for iid in RESOLVED4 + NEVER:
            m = M[(k, iid)]
            if not m["ctx_overflow"]:
                continue
            n += 1
            ag = [s for s in m["trace"]["steps"][2:] if s["source"] == "agent"]
            last = ag[-1]
            met = last.get("metrics") or {}
            tool = last["tool_calls"][0]["function_name"] if last.get("tool_calls") else None
            print(f"| {k} | {iid} | {met.get('prompt_tokens')} | {met.get('completion_tokens')} | {tool} | {len((last.get('observation') or {}).get('content', ''))} | {m['agent_end_s']:.0f} |")
    print(f"\ntotal overflow deaths in the five full runs: {n}  (tasks: {dict(Counter(i for k in RUNS for i in RESOLVED4 + NEVER if M[(k, i)]['ctx_overflow']))})")
    print("A prompt may not exceed 16,384 tokens (32,768 window - max_output_tokens 16,384); the earlier report puts compaction at 14,336.")


def sec_requests(M):
    print("\n## 6. requests_* across 5 runs")
    print("| task | run | verdict | files in patch (CSV) / ref files | scratch files in patch (rebuilt) | agent end s | verification s | judged equivalent? |")
    print("|---|---|---|---|---|---|---|---|")
    older_D = {("requests_6629", "b2"), ("requests_7502", "b1"), ("requests_7502", "b2"), ("requests_7505", "b1"), ("requests_7505", "b2")}
    tot = Counter()
    for iid in [i for i in NEVER if i.startswith("requests_")]:
        for k in RUNS:
            m = M[(k, iid)]
            tot["runs"] += 1
            tot["resolved"] += m["resolved"]
            if k == "dg":
                d = DIAG_LABELS[iid][0] == "D"
                src = "yes (this analysis)" if d else "no"
            elif k == "tk":
                src = "no (no source edit)" if not src_edits(m) else "no"
                d = False
            else:
                d = (iid, k) in older_D
                src = "yes (failure-modes report)" if d else "no"
            tot["D"] += d
            sc = [f for f in m["scratch_left"]]
            print(f"| {iid} | {k} | {m['label']} | {m['files_changed_csv']} / {m['ref']['n_files']} | {sc} | {m['agent_end_s']:.0f} | {m['verify_s']:.0f} | {src} |")
    print(f"\nrequests_* task-runs: {tot['runs']}, resolved {tot['resolved']}, judged-equivalent patches {tot['D']}")
    print("Judged-equivalent patches with NO scratch file left in the patch (rebuilt from tool calls; CSV file count agrees):",
          [(i, k) for i in NEVER if i.startswith('requests_') for k in RUNS
           if ((i, k) in older_D or (k == 'dg' and DIAG_LABELS[i][0] == 'D')) and not M[(k, i)]['scratch_left']])


def sec_checks(M):
    print("\n## 7. Mechanical checks")
    bad = 0
    for iid, lab in DIAG_LABELS.items():
        m = M[("dg", iid)]
        cat = lab[0]
        n_src = len(src_edits(m))
        ok = True
        if cat in ("A1", "A2") and n_src:
            ok = False
        if cat in ("B", "C", "D") and not n_src:
            ok = False
        if cat == "A1" and not m["ctx_overflow"]:
            ok = False
        if cat == "D" and not m["ref"]["files"]:
            ok = False
        if not ok:
            bad += 1
            print("  LABEL CONTRADICTS EVIDENCE:", iid, lab[0], "source edits:", n_src)
    print(f"  diag labels vs mechanical preconditions: {len(DIAG_LABELS) - bad}/{len(DIAG_LABELS)} consistent")
    for k in RUNS:
        mism = [i for i in RESOLVED4 + NEVER if not M[(k, i)]["ctx_overflow"] and not M[(k, i)]["apply_fail"]
                and M[(k, i)]["recon_files_changed"] != M[(k, i)]["files_changed_csv"]]
        n = sum(1 for i in RESOLVED4 + NEVER if not M[(k, i)]["ctx_overflow"] and not M[(k, i)]["apply_fail"])
        print(f"  rebuilt file count == CSV files_changed in {n - len(mism)}/{n} non-overflow task-runs of {k}" + (f"; mismatches {mism}" if mism else ""))
    print("  tool-call cap: max tool_calls per run:", {k: max(M[(k, i)]["tool_calls"] for i in RESOLVED4 + NEVER) for k in RUNS},
          "(caps: 60 baseline arms, 120 diag)")
    print("  cap kinds among cap-hit rows:", {k: Counter(M[(k, i)]["error"] for i in RESOLVED4 + NEVER if M[(k, i)]["cap_hit"]) for k in RUNS})
    print("  eval_config_hash per run:", {k: sorted({M[(k, i)]['csv']['eval_config_hash'] for i in RESOLVED4 + NEVER}) for k in RUNS},
          "(it hashes the budgets only: think-1k shares the baseline's value)")
    # is the task prompt (steps 1-2) the same as baseline-v1's?  The prompt states the budgets, so diag must differ there.
    import difflib
    for k in ("b2", "tk", "dg", "ng"):
        ndiff_tasks, lines = 0, Counter()
        for i in RESOLVED4 + NEVER:
            a, b = M[("b1", i)]["trace"]["steps"], M[(k, i)]["trace"]["steps"]
            d = []
            for j in (0, 1):
                d += [l for l in difflib.unified_diff(a[j]["message"].splitlines(), b[j]["message"].splitlines(), lineterm="", n=0)
                      if l[:1] in "+-" and l[:3] not in ("+++", "---")]
            if d:
                ndiff_tasks += 1
                lines.update(l[:60] for l in d if l[:1] == "+")
        print(f"  prompt (steps 1-2) vs baseline-v1: {k}: {ndiff_tasks}/16 tasks differ" + (f"; added lines e.g. {list(lines.items())[:3]}" if k == "dg" else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", nargs="*", default=["all"])
    a = ap.parse_args()
    want = set(a.section)
    os.chdir(ROOT)
    tasks, rows, M = load_all()
    run = lambda n: "all" in want or n in want  # noqa: E731
    if run("outcomes"):
        sec_outcomes(M)
    if run("diag"):
        sec_diag(M)
    if run("think"):
        sec_think(M)
    if run("rich3454"):
        sec_rich3454(M, tasks)
    if run("overflow"):
        sec_overflow(M)
    if run("requests"):
        sec_requests(M)
    if run("checks"):
        sec_checks(M)


if __name__ == "__main__":
    main()
