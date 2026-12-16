# devharness

Measurement plumbing for gemma-4-developer-agent. Four pieces, split by what can actually
run where.

| File | Runs on | Purpose |
|---|---|---|
| `select.py` | **your Mac, CPU, no deps** | Stratified dev/held-out split, deterministic, hashed |
| `instrument.py` | **Kaggle notebook, L4×4, internet off** | Per-task CSV, one flushed row per task |
| `aggregate.py` | **your Mac, CPU** | Describe repeat-specific differences, uncertainty, and local cost |
| `tool_usage.py` | **your Mac, CPU** | Which tools the agent called, from a run's trace files |

## The problem this solves

Development results help screen changes and identify failures. The report describes
what happened on the observed tasks and what the sampling model assumes. It does not
automatically recommend submissions or predict scores on hidden repositories.

## Quickstart

```bash
# 1. Build the split (once; deterministic thereafter)
python3 devharness/select.py                    # writes devharness/split.json

# 2. On Kaggle: run the generated notebook (see notebook/README.md). It embeds
#    instrument.py verbatim and writes /kaggle/working/eval/results.csv.
python3 scripts/build_notebook.py

# 3. Back on the Mac
python3 devharness/aggregate.py eval/run_a.csv
python3 devharness/aggregate.py eval/run_a.csv eval/run_b.csv
```

## What the comparison means

The report shows paired solves, gains/losses, percentage-point difference, and an
uncertainty interval. Its conservative 95% interval subtracts simultaneous 97.5%
exact binomial bounds for gain and loss probabilities (Bonferroni). The binomial
calculation follows [NIST's Clopper–Pearson construction](https://www.itl.nist.gov/div898/software/dataplot/refman1/auxillar/propconf.htm).
This avoids a zero-width interval when no flips are observed, but can be wide.

The interval assumes independent task pairs sampled from a common target population.
Selection based on earlier results, shared repositories, environment filtering, and
stochastic reruns limit that interpretation. It is not a forecast for hidden tasks.
McNemar's exact p-value is also printed descriptively. It tests symmetry of gains and
losses; it does not establish equivalence, practical value, or causality. The interval
is conservative and is not the inversion of that test; they need not agree about zero.
Repeated comparisons are not adjusted for multiplicity.

Six all-one-way flips are sufficient for a two-sided exact McNemar p-value below 0.05.
That arithmetic is not a power calculation or a minimum useful improvement. Decide
whether to submit from observed effect, uncertainty, applicability, runtime, and cost.

Only overlapping task IDs are compared; unmatched IDs are reported. Local timings
use pairs with finite, nonnegative measurements on both sides and print coverage
counts for `wall_clock_s` and `phase1_s` separately. No hidden-set runtime is projected.

## Splits and repeats

The current v2 split uses tasks whose reference fix passed in an older development
environment. That makes it useful for screening, but its solve rate cannot estimate
performance on hidden private repositories. `select.py` hashes the split and fixes
its selection seed. This does not make model outputs deterministic. The four-budget
`eval_config_hash` does not identify a full bundle or execution environment.

Every observation is retained. A CSV may identify repeats using `repeat_id`, falling
back to `run_id` from `RunRecorder`. Each (repeat, task) key must be unique. Legacy
CSVs without either identifier are accepted when each task occurs once; ambiguous
duplicates fail with an error instead of overwriting earlier results. Preserve raw
files and assign repeat identities in a derived CSV if historical rows need them.

Summaries show each repeat and an overall observation-weighted rate. Comparisons
require one selected repeat per input when multiple repeats are present:

```bash
python3 devharness/aggregate.py eval/a.csv eval/b.csv --repeat-a baseline-1 --repeat-b candidate-1
```

Repeat labels identify observations, not a matching seed or experimental control.
Choose comparisons from the actual run design. The tool does not pool repeat pairs
as independent tasks. Both generated notebook types now write structured manifests with seed/repeat policy
and actual task hashes under `eval/<run_id>/`; see [notebook docs](../notebook/README.md).

## Outcome taxonomy

Five outcomes, not two, because they call for opposite responses:

| Outcome | Meaning | What to do |
|---|---|---|
| `resolved` | pytest exit 0, no failures/errors, nothing skipped | done |
| `failed` | ran to a verdict, tests didn't pass | prompt or capability problem |
| `no_patch` | finished with an empty diff | scored 0 regardless — check the agent didn't decide there was nothing to do |
| `budget_exhausted` | hit a tool-call/turn/time cap | inspect the trace and budget before choosing an intervention |
| `error` | harness or container fault | infrastructure, not your agent |

Conflating `no_patch` with `failed` is the most common way to misdiagnose a regression.

## Two entry points, one of them vestigial

The notebook drives tasks through `make_evaluator_runner()` + `run_with_runner()`, which use
the confirmed `Evaluator.evaluate_task(task=, task_index=, total_tasks=)` signature.

`instrument.py` also still carries its original command-line path (`main()` → `run_tasks()`
→ `_invoke()`), written before that signature was known. `_invoke` raises
`NotImplementedError`, so only `--dry-run` works there. It is kept, not deleted, pending a
decision; nothing calls it. Because the file is pasted into a notebook cell, its main-guard
skips the CLI when running under a Jupyter kernel.

## Tests

```bash
python3 tests/test_devharness.py     # 48 CPU tests
python3 tests/test_provenance.py     # 11 provenance tests
LITELLM_LOCAL_MODEL_COST_MAP=True .harness-venv/bin/python tests/test_devharness.py --require-real-harness
.harness-venv/bin/python tests/test_harness_integration.py  # real evaluator construction, no inference
```
