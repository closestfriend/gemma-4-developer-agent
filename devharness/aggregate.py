"""Describe dev-harness results, paired differences, uncertainty, and local cost.

Each comparison uses one observation per task from one selected repeat per input.
Statistical summaries do not decide whether to submit or establish hidden-set transfer.

Usage:
    python3 devharness/aggregate.py eval/run_a.csv eval/run_b.csv
    python3 devharness/aggregate.py eval/run_a.csv --summary
    python3 devharness/aggregate.py eval/a.csv eval/b.csv --repeat-a r1 --repeat-b r1
"""

from __future__ import annotations

import argparse
import statistics
import csv
import os
import sys
from collections import Counter, defaultdict
from math import comb, isfinite

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from instrument import is_budget_error  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

OUTCOME_ORDER = ("resolved", "failed", "no_patch", "budget_exhausted", "error")


def load(path: str) -> list[dict]:
    if not os.path.exists(path):
        sys.exit(f"no such results file: {path}")
    with open(path, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("instance_id")]
    for r in rows:
        r["resolved"] = r.get("resolved") in ("1", "True", "true")
        # Runs recorded before instrument.classify knew the harness's cap messages
        # labelled them "error". The CSV stays as recorded; the label is corrected here.
        if r.get("outcome") == "error" and is_budget_error(r.get("error")):
            r["outcome"] = "budget_exhausted"
    return rows


def by_repeat(rows: list[dict]) -> dict[str, dict[str, dict]]:
    """Retain every observation; ambiguous duplicate keys are an input error."""
    out: dict[str, dict[str, dict]] = {}
    for r in rows:
        repeat = r.get("repeat_id", "").strip() or r.get("run_id", "").strip() or "<legacy>"
        tasks = out.setdefault(repeat, {})
        task = r["instance_id"]
        if task in tasks:
            raise ValueError(f"duplicate task {task!r} in repeat {repeat!r}; "
                             "assign distinct repeat_id values to real repeats, "
                             "or resolve duplicate records explicitly")
        tasks[task] = r
    return out


def select_repeat(rows: list[dict], repeat: str | None, side: str) -> tuple[str, dict]:
    groups = by_repeat(rows)
    if repeat is None and len(groups) == 1:
        repeat = next(iter(groups))
    if repeat not in groups:
        raise ValueError(f"{side}: choose --repeat-{side.lower()} from "
                         f"{sorted(groups)} (requested {repeat!r})")
    return repeat, groups[repeat]


def binomial_interval(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Clopper-Pearson interval by inversion of the binomial CDF.

    Reference and validation example (8/30):
    https://www.itl.nist.gov/div898/software/dataplot/refman1/auxillar/propconf.htm
    Intended for the small development sets, with no scipy dependency.
    """
    if n < 1 or not 0 <= k <= n or not 0 < alpha < 1:
        raise ValueError("need n >= 1, 0 <= k <= n, and 0 < alpha < 1")

    def inverse_cdf(count: int, target: float) -> float:
        left, right = 0.0, 1.0
        for _ in range(60):
            p = (left + right) / 2
            cdf = sum(comb(n, i) * p**i * (1-p)**(n-i) for i in range(count + 1))
            if cdf > target:
                left = p
            else:
                right = p
        return (left + right) / 2

    lower = 0.0 if k == 0 else inverse_cdf(k - 1, 1 - alpha / 2)
    upper = 1.0 if k == n else inverse_cdf(k, alpha / 2)
    return lower, upper


def paired_interval(gained: int, lost: int, n: int) -> tuple[float, float]:
    """Conservative >=95% interval for P(gain)-P(loss) under iid task sampling.

    Two 97.5% marginal binomial intervals cover jointly with probability >=95%
    by the union bound. Their difference bounds account for pairing through the
    gain/loss categories. They are deliberately conservative, and not an inversion
    of McNemar's test. Selection and repository dependence are not corrected here.
    """
    if gained < 0 or lost < 0 or gained + lost > n:
        raise ValueError("gain/loss counts must be nonnegative and sum to at most n")
    gl, gu = binomial_interval(gained, n, alpha=0.025)
    ll, lu = binomial_interval(lost, n, alpha=0.025)
    return max(-1.0, gl - lu), min(1.0, gu - ll)


def timing(row: dict, field: str) -> float | None:
    try:
        value = float(row.get(field, ""))
    except (TypeError, ValueError):
        return None
    return value if isfinite(value) and value >= 0 else None


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact p-value for b+c discordant pairs under a fair-coin null."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def outcome_table(rows: list[dict]) -> Counter:
    return Counter(r.get("outcome") or "unknown" for r in rows)


def min_clean_flips() -> int:
    """Fewest all-one-way flips that reach p<0.05. Six, regardless of set size."""
    for b in range(1, 40):
        if mcnemar_exact(b, 0) < 0.05:
            return b
    return 40


def summarise(path: str) -> int:
    rows = load(path)
    repeats = by_repeat(rows)
    n = len(rows)
    res = sum(1 for r in rows if r["resolved"])
    counts = outcome_table(rows)
    times = [t for r in rows if (t := timing(r, "wall_clock_s")) is not None]
    print(f"{os.path.basename(path)}")
    print(f"  tasks    : {len({r['instance_id'] for r in rows})}")
    print(f"  observations: {n} in {len(repeats)} repeat(s)")
    print(f"  resolved : {res}/{n}" + (f"  ({100*res/n:.1f}%)" if n else ""))
    for repeat, tasks in sorted(repeats.items()):
        print(f"  repeat {repeat}: {sum(r['resolved'] for r in tasks.values())}/{len(tasks)}")
    if len(repeats) > 1:
        print("  Overall rate weights observations; repeats are dependent. Compare repeats separately.")
    print("  outcomes : " + ", ".join(
        f"{k}={counts[k]}" for k in OUTCOME_ORDER if counts[k]) + (
        f", other={sum(v for k,v in counts.items() if k not in OUTCOME_ORDER)}"
        if any(k not in OUTCOME_ORDER for k in counts) else ""))
    if times:
        times.sort()
        print(f"  wall clk : median {statistics.median(times):.0f}s  max {times[-1]:.0f}s  "
              f"total {sum(times)/60:.1f}m ({len(times)}/{n} observations)")
    calls = [r.get("tool_calls") for r in rows if r.get("tool_calls")]
    if calls:
        nums = sorted(int(c) for c in calls)
        print(f"  toolcall : median {statistics.median(nums):g}  max {nums[-1]}")
    hashes = {r.get("eval_config_hash") for r in rows if r.get("eval_config_hash")}
    if len(hashes) == 1:
        print(f"  budgets  : {hashes.pop()} (identical across rows)")
    elif len(hashes) > 1:
        print(f"  budgets  : WARNING {len(hashes)} distinct hashes {sorted(hashes)} "
              f"-- rows used different eval_config values")
    return res


def compare(a_path: str, b_path: str, repeat_a: str | None = None,
            repeat_b: str | None = None) -> int:
    a_repeat, a = select_repeat(load(a_path), repeat_a, "A")
    b_repeat, b = select_repeat(load(b_path), repeat_b, "B")

    common = sorted(set(a) & set(b))
    only_a = sorted(set(a) - set(b))
    only_b = sorted(set(b) - set(a))
    for label, ids in (("only in A", only_a), ("only in B", only_b)):
        if ids:
            print(f"  {label}: {len(ids)} task(s) -- not comparable: {', '.join(ids[:6])}"
                  + (" ..." if len(ids) > 6 else ""))
    if not common:
        raise ValueError("no overlapping task ids; the two runs are not comparable")

    a_res = sum(1 for t in common if a[t]["resolved"])
    b_res = sum(1 for t in common if b[t]["resolved"])
    gained = [t for t in common if b[t]["resolved"] and not a[t]["resolved"]]
    lost = [t for t in common if a[t]["resolved"] and not b[t]["resolved"]]

    print(f"\nCOMPARISON on {len(common)} shared tasks")
    print(f"  A {os.path.basename(a_path):<28} {a_res}/{len(common)}")
    print(f"  B {os.path.basename(b_path):<28} {b_res}/{len(common)}")
    print(f"  repeats: A {a_repeat}, B {b_repeat}")
    print(f"  delta {b_res - a_res:+d}   (gained {len(gained)}, lost {len(lost)})")
    print(f"  effect: {100*(b_res-a_res)/len(common):+.1f} percentage points on these tasks")

    low, high = paired_interval(len(gained), len(lost), len(common))
    print(f"  conservative 95% interval: [{100*low:+.1f}, {100*high:+.1f}] percentage points")
    print("  Method: simultaneous exact binomial bounds on gains/losses (Bonferroni).")
    print("  Assumes independent task pairs sampled from the target population; selection,")
    print("  shared repositories, and repeat variability are not covered. No hidden-set forecast.")

    p = mcnemar_exact(len(gained), len(lost))
    print(f"\n  McNemar exact p = {p:.3f}  (discordant pairs: {len(gained)+len(lost)})")
    print("  Descriptive test of symmetric gain/loss probabilities; it does not establish")
    print("  equivalence, causal benefit, or practical value. Submission decisions also need")
    print("  effect size, applicability, runtime and cost. Repeated comparisons are unadjusted.")

    if gained:
        print("\n  gained:")
        for t in gained:
            print(f"    + {t:<24} {b[t].get('outcome')}")
    if lost:
        print("\n  lost:")
        for t in lost:
            print(f"    - {t:<24} {b[t].get('outcome')}")

    by_outcome: dict[str, Counter] = defaultdict(Counter)
    for t in common:
        by_outcome[a[t].get("outcome", "?")][b[t].get("outcome", "?")] += 1
    print("\n  outcome transitions (A -> B):")
    for src in OUTCOME_ORDER:
        if src not in by_outcome:
            continue
        for dst, cnt in sorted(by_outcome[src].items(), key=lambda kv: -kv[1]):
            print(f"    {src:<17} -> {dst:<17} {cnt}")

    print("\n  Measured local timings (only pairs with finite, nonnegative values on both sides):")
    for field in ("wall_clock_s", "phase1_s"):
        pairs = [(timing(a[t], field), timing(b[t], field)) for t in common]
        pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
        print(f"  {field}: {len(pairs)}/{len(common)} pairs", end="")
        if pairs:
            ta = sum(x for x, _ in pairs)
            tb = sum(y for _, y in pairs)
            print(f"; A {ta:.1f}s -> B {tb:.1f}s; delta {tb-ta:+.1f}s "
                  f"(mean {(tb-ta)/len(pairs):+.1f}s/pair)")
        else:
            print("; no paired measurements")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", help="baseline results CSV")
    ap.add_argument("b", nargs="?", help="candidate results CSV")
    ap.add_argument("--summary", action="store_true", help="summarise A only")
    ap.add_argument("--repeat-a", help="repeat_id (or run_id) to compare from A")
    ap.add_argument("--repeat-b", help="repeat_id (or run_id) to compare from B")
    args = ap.parse_args()

    if not os.path.isabs(args.a):
        args.a = os.path.join(ROOT, args.a)
    if args.b and not os.path.isabs(args.b):
        args.b = os.path.join(ROOT, args.b)

    if args.summary and args.b:
        ap.error("--summary takes one CSV; omit it to compare two files")
    if (args.repeat_a or args.repeat_b) and not args.b:
        ap.error("repeat selection requires two CSVs")
    try:
        print()
        summarise(args.a)
        if args.b:
            print()
            summarise(args.b)
            return compare(args.a, args.b, args.repeat_a, args.repeat_b)
    except ValueError as exc:
        ap.error(str(exc))
    if not args.summary:
        print("\n  pass a second CSV to compare, or --summary to suppress this hint")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
