# Google — The Gemma 4 Developer Agent Competition

**Final Result:** **Solo Gold Medal — #12 / 7,238 teams (top 0.17%)** (`doozyguy`), **0.20 public / 0.20 private parity (+314 private shakeup, #326 → #12)** across 7 scored submissions (Sep – Dec 2026).

This public repository contains the declarative Google ADK agent variants, local evaluation/ablation harness (`devharness/`), failure-mode analysis scripts (`experiments/`), notebook build scripts (`scripts/`), and unit tests (`tests/`) developed for the competition.

> **Competition data notice:** Kaggle competition files (`tasks.jsonl`, `HARNESS_README.md`, sandbox Dockerfiles, and packaged submission `.zip` bundles) are intentionally omitted from this public release in accordance with Kaggle competition data rules.

## What Drove the Result

1. **Pre-tuning Corpus Audit:** Before modifying prompts or configs, audited the 129-task local dev split (`experiments/gold_patch_control.py`, `experiments/failure_modes.py`), finding **54/129 reference fixes failing inside the offline sandbox** (42 blocked by missing dependencies / offline HTTP fixtures).
2. **Single-Lever Declarative ADK Ablations (`0.08 → 0.20`):**
   - Controlled context reservation (`variants/out-8k`, `variants/think-1k`, `variants/no-graph`, `variants/diag-8min`) so output/thinking reservations did not silently truncate prompts inside the 32,768-token window.
   - Isolated where extra repair instructions widened diffs and exhausted per-task tool-call budgets (`calls-40` discipline in `experiments/calls40-*`).
3. **Zero Shakeup Drop:** Held exact **0.20 public → 0.20 private** parity with `calls-40`, climbing **+314 places** into Gold while overfit public-notebook prompt patches fell to 0.15 on the private split.

## Repository Structure

- `variants/` — Declarative Google ADK YAML configs and prompt variants (`out-8k`, `think-1k`, `no-graph`, `diag-8min`).
- `devharness/` — Split definitions, provenance tracking, trace aggregation, and tool-usage instrumentation.
- `experiments/` — Single-lever ablation builders (`calls40-editfix-20261130`, `calls40-lb022-20261201`, `paired-split2-20261127`), failure-mode classifiers, and gold-patch controls.
- `scripts/` — Reproducible Kaggle notebook generation and provenance verification scripts.
- `tests/` — Unit tests for the dev harness, provenance checks, and experiment builders.

## Related Links

- Writeup & overview: [hnsk.site/gemma-4-developer-agent](https://hnsk.site/gemma-4-developer-agent)
