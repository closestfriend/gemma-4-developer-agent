# Curated repair: infrastructure pilot

Home base for extending Hunter's human-directed data-authoring method to Gemma software
repair. Start with the [design](../../docs/superpowers/specs/2026-10-31-curated-repair-pilot-design.md)
and [implementation plan](../../docs/superpowers/plans/2026-10-31-curated-repair-pilot.md).
This milestone prepares evidence; it does not generate training examples or train a model.

## Keeper inputs

- Private HF dataset `closestfriend/swe-bench-python-bugfixes`, revision
  `aa4852a00194f1a1963ff520a9fd163dfffe5168`, 55 tasks / 21 repositories.
- Source `data/tasks.jsonl` SHA-256:
  `1521acdecaf12910b47d1c078f1f684d5712d2d5b7d692dcb70e00081c01184b`.
- Current scored baseline: calls-40 bundle `4d79be90ffd0`, submission 57497335,
  public score 0.20. The recovered earlier two-task smoke used **budget-fit / 28 calls**,
  bundle `87a5f0f4973c`; its 2/2 result is execution/provenance evidence only.
- Private inputs and runtime evidence are ignored under
  `eval/curated-repair/20261031-preflight/`. Original source rows remain unchanged.

## Prepare metadata and repository roles

Use an exclusive output directory; reruns must choose a new directory.

```sh
python3 experiments/curated_repair/prepare_external.py \
  --source eval/curated-repair/20261031-preflight/source/data/tasks.jsonl \
  --expected-sha256 1521acdecaf12910b47d1c078f1f684d5712d2d5b7d692dcb70e00081c01184b \
  --revision aa4852a00194f1a1963ff520a9fd163dfffe5168 \
  --out eval/curated-repair/NEW-RUN/prepared
```

The utility produces an audit, repository/task roles, six pilot IDs, verifier-only
records, and source/output hashes. Seed 20261031 assigns 30 tasks / 11 repositories
to authoring, 11 / 5 to development, and 14 / 5 to heldout. Tomlkit is forced into
authoring because this conversation already inspected one issue. Whole-repository
separation prevents our own direct task leakage; it does not establish absence of
base-model pretraining exposure or shared code across related projects.

Pilot selection prioritizes absent residual-failure warnings and is deterministic.
This is an infrastructure sample. Neither that prioritization nor a source `verified`
flag establishes benchmark eligibility. Keep reference fixes/test patches out of all
agent-visible inputs. Exported uppercase `FAIL_TO_PASS` carries individual source node
labels. Two source tasks instead name a complete test file (`structlog_812`, `arrow_1201`);
the harness does not accept those as individual required nodes. For those, the export
uses an empty uppercase list, invoking the harness's existing test-patch-function fallback.
All changed test files must still pass. Original lowercase annotations are preserved and
the manifest records the policy per pilot task. Initial `prepared/` preserves the first
direct mapping; `prepared-v2/` records this compatibility correction, with identical splits.

## Runtime

OrbStack provides the Docker engine. The pilot checked Linux AMD64 on this ARM64 Mac,
network `none`, 4 GiB memory, and a two-CPU cgroup quota. The base image is built from
the downloaded official `docker/Dockerfile.sandbox`, `imp.py`, and `telnetlib.py`.
It is **not** a byte-identical reconstruction of the scored environment: the official
Dockerfile uses a floating Python base and unpinned package installation. The public
wheel-cache image was not built; external dependency preparation is separate.

The optional supplemented image `gemma-external-control:20261031` installs public
dependencies from an offline wheel cache. Its Dockerfile, package list, wheel hashes
and image identity belong with results. It is an external-task development environment,
not proof of hidden-scorer compatibility. Before agent trace collection, audit that
installed packages and accessible wheel caches do not reveal fixed versions of target
projects; a positive/negative reference control alone is not that leakage audit.

The existing Homebrew Python 3.12 cannot load the OS Expat library's required symbols.
Homebrew Expat 2.9.0 was installed alongside the OS library; the following environment
override fixes XML grading for this command only. No shell startup file was changed.

```sh
DYLD_LIBRARY_PATH=/opt/homebrew/opt/expat/lib \
LITELLM_LOCAL_MODEL_COST_MAP=True \
.harness-venv/bin/python experiments/gold_patch_control.py \
  --data eval/curated-repair/20261031-preflight/pilot-control-data \
  --tasks-path eval/curated-repair/20261031-preflight/pilot-control-data/tasks.jsonl \
  --tasks all --sandbox docker --image gemma-external-control:20261031 \
  --out-dir eval/curated-repair/NEW-RUN/controls --timeout 120
```

Do not reuse an old controls directory for changed images, inputs, commands or dependencies:
the legacy control runner resumes by task ID/patch kind and does not hash its inputs.
Its `all` selection executes IDs in sorted order; preserve that order in run metadata.
Check full test output and counts, not the CSV's resolved boolean alone.

## Checks and delegation

```sh
python3 -m unittest discover -s tests -p test_curated_repair_prepare.py -v
DYLD_LIBRARY_PATH=/opt/homebrew/opt/expat/lib LITELLM_LOCAL_MODEL_COST_MAP=True \
  .harness-venv/bin/python tests/test_devharness.py --require-real-harness
```

OpenCode free models were used for a draft utility and review suggestions. The draft
was not promoted: orchestration review found incorrect selection ordering, invalid
fixtures and hash/export defects, and produced the corrected small utility here.
One free provider returned 503 (no upstream); this was not a quota-cap observation.
Other review suggestions included false positives (e.g. mistaking list membership for
substring matching); none were accepted without checking the code. Preserve logs and
reported token/cost totals under the private run directory. No paid API fallback has
been used. Authorization: free models first, then at most $10 paid OpenRouter total
after a confirmed free-tier cap; paid GPU compute remains separate.

## Isolation and compact model proxy

`isolation_inputs.py` exports only five agent-facing fields and inventories base tar
members without extraction. `audit_agent_environment.py` checks actual Docker
preparation on all six pilot tasks, including package-origin, base-history and
host-mount checks. Private evidence is in `20261031-isolation/`.

`run_local_proxy.py` reuses the canonical agent loop and separate verifier, using
Google's official E2B Q4_0 GGUF via existing Ollama. It requires completed isolation
evidence, the exact imported model, and passing reference/empty controls on the
cleaned images. It changes only the frozen bundle's model alias and records the
actual backend. It refuses to overwrite an output directory. Example:

```sh
DYLD_LIBRARY_PATH=/opt/homebrew/opt/expat/lib LITELLM_LOCAL_MODEL_COST_MAP=True \
  .harness-venv/bin/python -u experiments/curated_repair/run_local_proxy.py \
  --out eval/curated-repair/20261031-local-e2b/repair-proxy-NEW
```

This is a local engineering proxy; GGUF results do not establish competition CT
checkpoint performance. `build_e2b_backend_smoke.py` builds a separate private
Kaggle notebook for a synthetic exact-checkpoint tool call. See
[the compact model note](../../notes/compact-model-pilot-2026-10-31.md) for bounds,
input separation, model hashes, and the free-compute policy.
