#!/usr/bin/env python3
"""Why did 9 of 16 tasks not resolve in the first baseline run on dev split v2?

Read-only.  Run from the repo root:   python3 experiments/split2_failures.py [--quiet]

Reuses experiments/failure_modes.py (events(), measure(), extra_measures(), load_csv(), ...) rather than
forking it; this file only adds the measures that run needed:
  * per task-run table over the split-v2 baseline and the five earlier runs of the four kept failing tasks;
  * context compaction events (a drop of >2,000 prompt tokens between consecutive model calls) and the
    file reads repeated after one;
  * the arithmetic of the two context-overflow deaths (what the next prompt would have weighed);
  * a stub replay of the one edit rich_4006 made against the hidden test cases (a PROXY, see replay_rich_4006).

Inputs: eval/*.csv, eval/*-traces/, evidence/tasks.jsonl.  Nothing is executed in the repo under test.
MEASURED = read from the traces.  JUDGED labels live in the report, not here.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import failure_modes as fm  # noqa: E402

ROOT = fm.ROOT
NEW = "baseline-split2-v1"
RUNS = [
    (NEW, "eval/baseline-split2-v1-2026-10-05.csv", "eval/baseline-split2-v1-2026-10-05-traces"),
    ("baseline-v1", "eval/baseline-v1-2026-10-02.csv", "eval/baseline-v1-traces"),
    ("baseline-v2", "eval/baseline-v2-2026-10-02.csv", "eval/baseline-v2-traces"),
    ("no-graph-v1", "eval/no-graph-v1-2026-10-02.csv", "eval/no-graph-v1-traces"),
    ("think-1k-v1", "eval/think-1k-v1-2026-10-03.csv", "eval/think-1k-v1-traces"),
    ("diag-8min-v1", "eval/diag-8min-v1-2026-10-03.csv", "eval/diag-8min-v1-traces"),
]
FAILED = ["rich_3942", "rich_4070", "rich_3061", "rich_3930",
          "fastapi_15800", "fastapi_15589", "fastapi_14306", "rich_4006", "fastapi_14986"]
RESOLVED = ["rich_3905", "fastapi_14372", "fastapi_13537", "rich_3454", "requests_6644", "rich_3894", "fastapi_14794"]
COMPACTION_DROP = 2000       # prompt tokens; a fall this large between consecutive calls is a compaction
WINDOW = 32768               # vLLM max_model_len
OUT_BASE, OUT_8K = 16384, 8192


def outcome_of(row):
    err = row["error"]
    if row["resolved"] == "1":
        return "resolved"
    if err.startswith("Agent exceeded"):
        return "cap"
    if "ContextWindowExceeded" in err:
        return "overflow"
    if err.startswith("Failed to apply"):
        return "apply_fail"
    return row["outcome"]


def model_calls(trace):
    """(step_id, t_s, prompt_tokens, completion_tokens, tool_name, args, obs_chars) per agent step."""
    out = []
    for s in trace["steps"][2:]:
        if s["source"] != "agent":
            continue
        m = s.get("metrics") or {}
        tcs = s.get("tool_calls") or []
        t = tcs[0]["extra"]["elapsed_s"] if tcs else (s.get("extra") or {}).get("elapsed_s") or 0.0
        out.append(dict(step=s["step_id"], t=float(t), pt=m.get("prompt_tokens") or 0, ct=m.get("completion_tokens") or 0,
                        name=tcs[0]["function_name"] if tcs else None, args=tcs[0]["arguments"] if tcs else {},
                        obs_chars=len((s.get("observation") or {}).get("content") or ""), msg=s.get("message") or ""))
    return out


def compactions(calls):
    ev, prev = [], 0
    for c in calls:
        if prev and c["pt"] and c["pt"] < prev - COMPACTION_DROP:
            ev.append((c["step"], round(c["t"]), prev, c["pt"]))
        if c["pt"]:
            prev = c["pt"]
    return ev


def rereads(calls, comp):
    """Counts over one run.  exact: read_file calls repeating an earlier (file, start, end).
    after_comp: read_file calls on a file first read before the most recent compaction.
    dup: calls (any tool) identical in name and arguments to a call made before the most recent compaction;
    dup_s: the seconds those steps took (gap since the previous step)."""
    comp_steps = [c[0] for c in comp]
    seen_exact, first_read_step, seen_calls = set(), {}, {}
    exact = after_comp = dup = 0
    dup_s, prev_t = 0.0, 0.0
    for c in calls:
        last_comp = max([s for s in comp_steps if s <= c["step"]], default=None)
        if c["name"] == "read_file":
            a = c["args"]
            key = (a.get("filepath"), a.get("start_line"), a.get("end_line"))
            if key in seen_exact:
                exact += 1
            seen_exact.add(key)
            f = a.get("filepath")
            if last_comp is not None and f in first_read_step and first_read_step[f] < last_comp:
                after_comp += 1
            first_read_step.setdefault(f, c["step"])
        if c["name"]:
            ck = (c["name"], json.dumps(c["args"], sort_keys=True))
            if last_comp is not None and ck in seen_calls and seen_calls[ck] < last_comp:
                dup += 1
                dup_s += c["t"] - prev_t
            seen_calls.setdefault(ck, c["step"])
        prev_t = c["t"]
    return exact, after_comp, dup, dup_s


def long_gens(calls, thr=1000):
    """(count, seconds) of model calls that generated >= thr completion tokens; seconds = gap since previous event."""
    n, secs, prev = 0, 0.0, 0.0
    for c in calls:
        if c["ct"] >= thr:
            n += 1
            secs += c["t"] - prev
        prev = c["t"]
    return n, secs


def run_all():
    tasks = fm.load_tasks()
    out = []
    for run, csvp, tdir in RUNS:
        rows = fm.load_csv(csvp)
        for iid in (FAILED + RESOLVED if run == NEW else FAILED[:4]):
            if iid not in rows:
                continue
            trace = fm.load_trace(tdir, iid)
            m = fm.extra_measures(fm.measure(run, iid, rows[iid], tasks[iid], trace))
            calls = model_calls(trace)
            comp = compactions(calls)
            ex, ac, dup, dup_s = rereads(calls, comp)
            n_long, s_long = long_gens(calls)
            m.update(out=outcome_of(rows[iid]), comp=comp, reread_exact=ex, reread_after_comp=ac, dup_after_comp=dup, dup_after_comp_s=dup_s,
                     n_long=n_long, s_long=s_long, calls=calls, trace=trace, task=tasks[iid])
            out.append(m)
    return out


def fmt(x, nd=0):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def table(ms):
    hdr = ("task", "run", "outcome", "agent_s", "calls", "1st_src_edit_s", "src_files(ref/other)", "scratch", "compactions",
           "rereads(exact/after-comp)", "repeat-after-comp (n/s)", "gens>=1k tok (n/s)", "max_prompt")
    print("| " + " | ".join(hdr) + " |")
    print("|" + "---|" * len(hdr))
    for m in ms:
        last_t = max((c["t"] for c in m["calls"]), default=0)
        print("| " + " | ".join([
            m["iid"], m["run"], m["out"], fmt(last_t), str(m["tool_calls"]), fmt(m["first_src_edit_s"]),
            f"{len(m['edited_ref_files'])}/{len(m['ref']['files'])} ref, {len(m['edited_other_src'])} other",
            ",".join(m["scratch_files"]) or "-", str(len(m["comp"])),
            f"{m['reread_exact']}/{m['reread_after_comp']}", f"{m['dup_after_comp']}/{m['dup_after_comp_s']:.0f}",
            f"{m['n_long']}/{m['s_long']:.0f}",
            str(m["prompt_tokens_last"])]) + " |")


def overflow_arithmetic(ms):
    """What the prompt of the call that overflowed must have weighed, from the last successful step."""
    print("\n## Overflow arithmetic (split-v2 baseline)\n")
    # tokens per character of tool observations, from steps where the prompt grew without compaction
    ratios = []
    for m in ms:
        cs = m["calls"]
        for a, b in zip(cs, cs[1:]):
            if a["obs_chars"] > 2000 and b["pt"] > a["pt"]:
                grown = b["pt"] - a["pt"] - a["ct"]
                if grown > 0:
                    ratios.append(a["obs_chars"] / grown)
    cpt = statistics.median(ratios) if ratios else 3.5
    print(f"chars of observation JSON per prompt token (median over {len(ratios)} large observations, "
          f"steps with growth only): {cpt:.2f}\n")
    for m in ms:
        if m["run"] != NEW or m["out"] != "overflow":
            continue
        last = m["calls"][-1]
        obs_tok = last["obs_chars"] / cpt
        nxt = last["pt"] + last["ct"] + obs_tok
        print(f"- {m['iid']}: last answered call (step {last['step']}, t={last['t']:.0f}s) had prompt {last['pt']} "
              f"+ completion {last['ct']} = {last['pt'] + last['ct']}; its tool result was {last['obs_chars']} chars "
              f"(~{obs_tok:.0f} tokens), so the next prompt was ~{nxt:.0f} tokens.")
        print(f"    base limit {WINDOW - OUT_BASE} -> over by ~{nxt - (WINDOW - OUT_BASE):.0f}; "
              f"out-8k limit {WINDOW - OUT_8K} -> {'fits' if nxt < WINDOW - OUT_8K else 'still over'} "
              f"(headroom ~{WINDOW - OUT_8K - nxt:.0f}); the compaction line is 14,336 and "
              f"{last['pt']} was {'below' if last['pt'] < 14336 else 'above'} it.")
        print(f"    agent seconds left at the last answered call: {240 - last['t']:.0f} of 240; "
              f"tokens that fit in that time at ~29 tok/s: ~{(240 - last['t']) * 29:.0f}")
        big = [(c['step'], c['ct']) for c in m['calls'] if c['ct'] >= 1000]
        print(f"    calls with >=1000 completion tokens: {big}")


def replay_rich_4006():
    """PROXY.  Re-implements the loop of rich.cells.split_graphemes exactly as printed in the trace (read_file,
    step 5 of trace_rich_4006) with a STUB for get_character_cell_size (0 for ESC/ZWJ/VS16, 2 above U+1F000,
    else 1) and a stub narrow_to_wide set.  It stands for the real function and tables only for the control
    flow of the loop; it says nothing about real widths.  It replays (a) the original code, (b) the one edit
    the agent made (an `else: index += 1` for a variation selector with no previous measured character)."""
    def width(c):
        return 0 if c in ("\x1b", "‍", "️") else (2 if ord(c) > 0x1F000 else 1)
    narrow = set("⬇♻")

    def split(text, agent_fix):
        i, n, last, total, spans, steps = 0, len(text), None, 0, [], 0
        while i < n:
            steps += 1
            if steps > 1000:
                return "INFINITE LOOP"
            ch = text[i]
            if ch in ("‍", "️"):
                if ch == "‍":
                    i += 2
                    if spans:
                        s, _e, cl = spans[-1]
                        spans[-1] = (s, i, cl)
                elif last:
                    i += 1
                    if spans:
                        s, _e, cl = spans[-1]
                        if last in narrow:
                            last, cl, total = None, cl + 1, total + 1
                        spans[-1] = (s, i, cl)
                elif agent_fix:
                    i += 1
                continue
            if (w := width(ch)):
                last = ch
                spans.append((i, i + 1, w))
                i += 1
                total += w
            elif spans:
                s, _e, cl = spans[-1]
                i += 1
                spans[-1] = (s, i, cl)
        return spans, total

    cases = [("\x1b", ([(0, 1, 0)], 0)), ("\x1b\x1b", ([(0, 2, 0)], 0)), ("️", ([(0, 1, 0)], 0)),
             ("️️", ([(0, 2, 0)], 0)), ("‍", ([(0, 1, 0)], 0)), ("‍‍", ([(0, 2, 0)], 0))]
    print("\n## rich_4006: the agent's single edit replayed on the six NEW hidden split_graphemes cases (STUB PROXY)\n")
    print("| input | expected (test_patch) | original code | agent's edit |\n|---|---|---|---|")
    ok = 0
    for text, exp in cases:
        a, b = split(text, False), split(text, True)
        ok += b == exp
        print(f"| {text!r} | {exp} | {a} | {b} |")
    print(f"\nagent's edit matches {ok} of {len(cases)} new cases (stub widths; control flow only)")


def pattern_stats(ms):
    print("\n## Resolved (7) vs unresolved (9) in the split-v2 baseline: descriptive only, n is tiny\n")
    new = [m for m in ms if m["run"] == NEW]
    ev = [c for m in new for c in m["comp"]]
    print(f"compaction events in the 16 runs: {len(ev)}, prompt before the drop {min(c[2] for c in ev)}-{max(c[2] for c in ev)}; "
          f"first prompt of each run {min(m['calls'][0]['pt'] for m in new)}-{max(m['calls'][0]['pt'] for m in new)} tokens\n")
    for label, ids in (("resolved", RESOLVED), ("unresolved", FAILED)):
        g = [m for m in new if m["iid"] in ids]

        def med(k):
            xs = [m[k] for m in g if m[k] is not None]
            return statistics.median(xs) if xs else None
        fe = [m["first_src_edit_s"] for m in g if m["first_src_edit_s"] is not None]
        print(f"- {label} (n={len(g)}): first source edit median {fmt(statistics.median(fe) if fe else None)} s "
              f"({len(fe)} of {len(g)} made one); compactions per run {statistics.mean(len(m['comp']) for m in g):.1f}; "
              f"exact re-reads per run {statistics.mean(m['reread_exact'] for m in g):.1f}; "
              f"re-reads of files read before the last compaction {statistics.mean(m['reread_after_comp'] for m in g):.1f}; "
              f"calls identical to one made before the last compaction {statistics.mean(m['dup_after_comp'] for m in g):.1f} "
              f"({statistics.mean(m['dup_after_comp_s'] for m in g):.0f} s) per run; "
              f"generations >=1000 tokens: {statistics.mean(m['n_long'] for m in g):.1f} per run, "
              f"{statistics.mean(m['s_long'] for m in g):.0f} s per run; "
              f"read_file calls with mangled argument names: {sum(m['read_bad_args'] for m in g)}")


def long_generation_table(ms, thr=900):
    """Generations of >= thr completion tokens in the split-v2 baseline: how long the reasoning was, how much of it sat
    inside code fences (code copied from tool results or drafted before the call), and how big the following call was."""
    print(f"\n## Generations of {thr}+ completion tokens (split-v2 baseline)\n")
    print("| task | step | t (s) | completion tok | reasoning chars | share in code fences | next call | its argument chars |")
    print("|---|---|---|---|---|---|---|---|")
    n_short = 0
    for m in ms:
        if m["run"] != NEW:
            continue
        for c in m["calls"]:
            if c["ct"] >= thr:
                parts = c["msg"].split("```")
                fence = sum(len(x) for i, x in enumerate(parts) if i % 2 == 1) / max(1, len(c["msg"]))
                argc = len(json.dumps(c["args"])) if c["args"] else 0
                n_short += argc <= 110
                print(f"| {m['iid']} | {c['step']} | {c['t']:.0f} | {c['ct']} | {len(c['msg'])} | {fence:.2f} | {c['name']} | {argc} |")
    print(f"\n{n_short} of these were followed by a call with at most 110 characters of arguments (6 reads/greps and one 110-character edit_file).")


def unscoped_greps(ms):
    """Recursive greps with no --include and no source-directory argument; flags the ones cut at the 5,000-character cap."""
    import re
    print("\n## Unscoped recursive greps (split-v2 baseline)\n")
    total = capped = 0
    for m in ms:
        if m["run"] != NEW:
            continue
        for s in m["trace"]["steps"][2:]:
            for tc in s.get("tool_calls") or []:
                if tc["function_name"] != "run_command":
                    continue
                c = tc["arguments"].get("command", "")
                if re.search(r"grep\s+(-\w*r\w*|--recursive)", c) and "--include" not in c and not re.search(
                        r"grep\s+-\w+\s+(\"[^\"]*\"|\S+)\s+(fastapi|rich|src|tests|\./fastapi|\./rich)", c):
                    try:
                        out = json.loads(s["observation"]["content"]).get("stdout", "")
                    except Exception:
                        out = ""
                    total += 1
                    if len(out) >= 5000:
                        capped += 1
                        print(f"- {m['iid']} step {s['step_id']}: `{c[:60]}` -> {len(out)} chars (cap), no truncation flag in the result; "
                              f"'tests/' in kept part: {'tests/' in out}")
    print(f"\n{total} unscoped recursive greps, {capped} cut at the cap.")


def edit_strategy(ms):
    print("\n## edit_file strategies in the split-v2 baseline (successful edits)\n")
    c = Counter()
    per = defaultdict(Counter)
    for m in ms:
        if m["run"] != NEW:
            continue
        for s in m["trace"]["steps"]:
            for tc in s.get("tool_calls") or []:
                if tc["function_name"] == "edit_file" and s.get("observation"):
                    try:
                        o = json.loads(s["observation"]["content"])
                    except Exception:
                        continue
                    if o.get("status") == "ok":
                        c[o.get("strategy")] += 1
                        per[m["iid"]][o.get("strategy")] += 1
    print(dict(c))
    print({k: dict(v) for k, v in per.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    ms = run_all()
    # sanity: reconstructed file count vs CSV files_changed (checks file lists only, not contents).
    # Overflow rows are excluded: the harness discards their patch, so the CSV says 0 files by design.
    checked = [m for m in ms if m["out"] != "overflow"]
    bad = [(m["run"], m["iid"], m["recon_files_changed"], m["files_changed_csv"]) for m in checked
           if m["recon_files_changed"] != m["files_changed_csv"]]
    ovf = [(m["run"], m["iid"], m["recon_files_changed"], m["files_changed_csv"]) for m in ms if m["out"] == "overflow"]
    print(f"rebuilt file count equals CSV files_changed in {len(checked) - len(bad)} of {len(checked)} non-overflow task-runs; "
          f"mismatches: {bad}")
    print(f"overflow task-runs (rebuilt, CSV): {ovf}")
    if args.quiet:
        return
    print()
    table(sorted(ms, key=lambda m: (m["iid"] not in FAILED, FAILED.index(m["iid"]) if m["iid"] in FAILED else 99,
                                    [r[0] for r in RUNS].index(m["run"]))))
    pattern_stats(ms)
    overflow_arithmetic([m for m in ms if m["run"] == NEW])
    long_generation_table(ms)
    unscoped_greps(ms)
    replay_rich_4006()
    edit_strategy(ms)


if __name__ == "__main__":
    main()
