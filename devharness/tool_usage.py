#!/usr/bin/env python3
"""Which tools did the agent actually call? Read from a run's trace files.

The harness writes one trace per task (results/traces/trace_<instance_id>.json, schema
ATIF-v1.7). Each agent step lists its tool calls with the function name and the agent
that made the call. This tallies them across a run.

It exists to answer one question before spending a submission slot on an A/B: does the
agent use the graph tools and the analyzer sub-agent at all? If it never calls them,
removing them can only change the prompt, and a large effect is unlikely.

Usage:  python3 devharness/tool_usage.py eval/<run>-traces
"""

from __future__ import annotations

import json
import os
import statistics
import sys
from collections import Counter

GRAPH_TOOLS = ("get_code_neighbors", "search_similar_code", "get_code_subgraph")
# The sample agent.yaml's plain tools. Any other function name is a sub-agent
# (an agent_tool is called by its agent's name) or something this script has not seen.
PLAIN_TOOLS = ("run_command", "read_file", "edit_file", "write_file", "get_status", "submit_patch")


def load_traces(trace_dir: str) -> dict[str, dict]:
    """{instance_id: trace} for every trace_<instance_id>.json in the directory."""
    traces = {}
    for name in sorted(os.listdir(trace_dir)):
        if name.startswith("trace_") and name.endswith(".json"):
            with open(os.path.join(trace_dir, name), encoding="utf-8") as fh:
                traces[name[len("trace_"):-len(".json")]] = json.load(fh)
    return traces


def tally(trace: dict) -> dict:
    """One task: calls per tool, calls per calling agent, agent seconds, total tokens."""
    calls: Counter = Counter()
    authors: Counter = Counter()
    last_elapsed = 0.0
    for step in trace.get("steps", []):
        last_elapsed = max(last_elapsed, float((step.get("extra") or {}).get("elapsed_s") or 0.0))
        for call in step.get("tool_calls") or []:
            calls[call.get("function_name", "?")] += 1
            authors[(call.get("extra") or {}).get("author", "?")] += 1
    return {
        "calls": dict(calls),
        "authors": dict(authors),
        "agent_seconds": last_elapsed,
        "tokens": (trace.get("final_metrics") or {}).get("total_tokens", 0),
    }


def summarise(traces: dict[str, dict]) -> dict:
    per_task = {task: tally(trace) for task, trace in traces.items()}
    calls: Counter = Counter()
    authors: Counter = Counter()
    tasks_using: Counter = Counter()
    for result in per_task.values():
        calls.update(result["calls"])
        authors.update(result["authors"])
        tasks_using.update(result["calls"].keys())
    return {
        "tasks": len(per_task),
        "per_task": per_task,
        "calls": dict(calls),
        "authors": dict(authors),
        "tasks_using": dict(tasks_using),
        "graph_calls": sum(calls[tool] for tool in GRAPH_TOOLS),
        "tasks_using_graph": sum(
            1 for r in per_task.values() if any(tool in r["calls"] for tool in GRAPH_TOOLS)),
        "other_tools": {name: n for name, n in calls.items()
                        if name not in GRAPH_TOOLS and name not in PLAIN_TOOLS},
    }


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    summary = summarise(load_traces(sys.argv[1]))
    n = summary["tasks"]
    if not n:
        print(f"no trace_*.json files in {sys.argv[1]}")
        return 1

    print(f"tool usage across {n} tasks  ({sys.argv[1]})\n")
    print(f"  {'tool':24s}{'calls':>7s}   tasks")
    for name, count in sorted(summary["calls"].items(), key=lambda kv: -kv[1]):
        print(f"  {name:24s}{count:7d}   {summary['tasks_using'][name]}/{n}")
    for name in GRAPH_TOOLS:
        if name not in summary["calls"]:
            print(f"  {name:24s}{0:7d}   0/{n}")

    print(f"\n  graph tools      : {summary['graph_calls']} calls in "
          f"{summary['tasks_using_graph']}/{n} tasks")
    other = summary["other_tools"]
    print("  sub-agents/other : " + (", ".join(f"{k} x{v}" for k, v in other.items()) or "none called"))
    print("  calls by agent   : " + ", ".join(f"{k} x{v}" for k, v in summary["authors"].items()))
    seconds = [r["agent_seconds"] for r in summary["per_task"].values()]
    tokens = [r["tokens"] for r in summary["per_task"].values()]
    print(f"  agent time       : median {statistics.median(seconds):.0f}s  max {max(seconds):.0f}s")
    print(f"  tokens per task  : median {statistics.median(tokens):,.0f}  max {max(tokens):,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
