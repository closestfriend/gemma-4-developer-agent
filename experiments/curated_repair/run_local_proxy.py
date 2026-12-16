#!/usr/bin/env python3
"""Bounded local GGUF proxy experiment using canonical SWEGemma agent/verifier loops.

Agent containers receive sanitized task metadata and base snapshots only. Reference
patches/tests remain host-side until a separate grading container is started.
This runner does not establish competition-checkpoint performance or eligibility.
"""
from __future__ import annotations
import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import shutil
import time
from pathlib import Path

ALIAS = 'gemma-4-e2b-it-qat-w4a16-ct'
ACTUAL = 'openai/gemma4-e2b-qat-pilot:20261031'
IDS = ['tomlkit_610', 'click_3769']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, default=str) + '\n')


async def run(root: Path, out: Path, ids: list[str]):
    from adk_submission import ModelRegistry
    from google.adk.models.lite_llm import LiteLlm
    from google.adk.agents.context_cache_config import ContextCacheConfig
    from google.adk.apps._configs import EventsCompactionConfig
    from swegemma.config import EvalConfig
    from swegemma.evaluate import Evaluator
    from swegemma.models import Task, load_tasks
    from swegemma.harness.agent_runner import run_agent_sandbox
    from swegemma.harness.verification import verify_task
    from isolation_inputs import agent_task
    import litellm

    isolation = root / 'eval/curated-repair/20261031-isolation'
    preflight = root / 'eval/curated-repair/20261031-preflight'
    inputs = isolation / 'agent-inputs'
    safe_rows = {r['instance_id']: r for r in map(json.loads, (inputs/'tasks.jsonl').read_text().splitlines())}
    audit = {r['instance_id']: r for r in json.loads((isolation/'audit.json').read_text())['results']}
    for tid in ids:
        assert safe_rows[tid] == agent_task(safe_rows[tid])
        assert audit[tid]['passed']
        assert sha(inputs/'snapshots'/f'{tid}.tgz') == audit[tid]['snapshot_sha256']
    # Require independently verified controls for these exact cleaned images.
    import csv
    for tid in ids:
        target = {'tomlkit_610':'tomlkit', 'click_3769':'click'}[tid]
        controls = list((root/f'eval/curated-repair/20261031-local-e2b/clean-control-{target}').glob('*.csv'))
        assert len(controls) == 1
        rows = list(csv.DictReader(controls[0].open()))
        assert {(r['patch'], r['resolved']) for r in rows if r['instance_id']==tid} == {('gold','1'),('empty','0')}
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(Path(__file__), out/'runner.py')
    bundle = out/'bundle'
    shutil.copytree(isolation/'bundle', bundle)
    original = (bundle/'agent.yaml').read_text()
    assert original.count('gemma-4-31b-it-qat-w4a16-ct') == 1
    (bundle/'agent.yaml').write_text(original.replace('gemma-4-31b-it-qat-w4a16-ct', ALIAS))
    litellm.drop_params = True
    models = ModelRegistry()
    models.register(ALIAS, LiteLlm(model=ACTUAL, api_base='http://127.0.0.1:11434/v1', api_key='EMPTY', timeout=120))
    manifest = dict(status='running', role='GGUF local engineering proxy; not CT checkpoint evaluation',
        task_ids=ids, agent_model_alias=ALIAS, actual_transport_model=ACTUAL,
        local_model=json.loads((isolation/'local-e2b-model.json').read_text()),
        budget=dict(timeout_seconds=240,max_time_minutes=8,max_tool_calls=40,max_turns=80),
        bundle_sha256={str(p.relative_to(bundle)):sha(p) for p in bundle.rglob('*') if p.is_file()},
        runner_sha256=sha(Path(__file__)), input_sha256=sha(inputs/'tasks.jsonl'),
        versions={k:importlib.metadata.version(k) for k in ['swegemma','google-adk','litellm']},
        caveat='Ollama GGUF/ADK parameter mapping differs from official vLLM CT runtime; thinking budget not proven equivalent.', results=[])
    write(out/'manifest.json', manifest)
    try:
        for index, tid in enumerate(ids, 1):
            task = Task(**safe_rows[tid])
            assert not task.patch and not task.test_patch and not task.FAIL_TO_PASS
            config = EvalConfig(tasks_path=inputs/'tasks.jsonl',snapshots_dir=inputs/'snapshots',
                results_dir=out/tid/'agent',submission_dir=bundle,models=models,
                sandbox='docker',image=audit[tid]['image_id'],wheels_dir=preflight/'pilot-control-data/wheels',
                graph_dir=str(inputs/'absent-graphs'),embeddings_dir=str(inputs/'absent-embeddings'),
                context_cache_config=ContextCacheConfig(min_tokens=2048,ttl_seconds=1800,cache_intervals=10),
                events_compaction_config=EventsCompactionConfig(compaction_interval=15,overlap_size=2,token_threshold=14336,event_retention_size=5),
                display_mode='quiet',**manifest['budget'])
            start=time.perf_counter()
            print(f'START {tid}',flush=True)
            patch,error,trace = await asyncio.wait_for(run_agent_sandbox(Evaluator(config).docker,config,task,
                inputs/'snapshots'/f'{tid}.tgz',task_index=index,total_tasks=len(ids)), timeout=660)
            agent_seconds=time.perf_counter()-start
            (out/tid/'agent.patch').write_text(patch)
            # Load reference records only after the agent sandbox has been stopped.
            full={t.instance_id:t for t in load_tasks(preflight/'prepared-v2/pilot-tasks.jsonl')}
            grading=EvalConfig(tasks_path=preflight/'prepared-v2/pilot-tasks.jsonl',
                snapshots_dir=inputs/'snapshots',results_dir=out/tid/'grading',submission_dir=bundle,
                models=ModelRegistry(),image=audit[tid]['image_id'],sandbox='docker',
                wheels_dir=preflight/'pilot-control-data/wheels',timeout_seconds=240,display_mode='quiet')
            result=await verify_task(Evaluator(grading).docker,grading,full[tid],inputs/'snapshots'/f'{tid}.tgz',
                agent_patch=patch,agent_error=error,trace=trace,start_time=start)
            record=dict(instance_id=tid,resolved=bool(result.resolved),agent_error=error,
                error=result.error,test_exit_code=result.test_exit_code,agent_seconds=agent_seconds,
                total_seconds=time.perf_counter()-start,patch_sha256=sha(out/tid/'agent.patch'),
                patch_bytes=len(patch.encode()),image_id=audit[tid]['image_id'])
            (out/tid/'test-output.txt').write_text(result.test_output or '')
            write(out/tid/'result.json',record)
            manifest['results'].append(record)
            write(out/'manifest.json',manifest)
            print(json.dumps(record),flush=True)
            expected_budget_stop = bool(error and error.startswith('Agent exceeded '))
            if error and not expected_budget_stop:
                raise RuntimeError('Agent/runtime error; stop before next task: '+error)
        manifest['status']='complete'
    except BaseException as exc:
        manifest['status']='error';manifest['error']=f'{type(exc).__name__}: {exc}'
        raise
    finally:
        write(out/'manifest.json',manifest)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--tasks',nargs='+',choices=IDS,default=IDS)
    args=p.parse_args()
    if len(set(args.tasks)) != len(args.tasks):
        p.error('duplicate task IDs')
    asyncio.run(run(Path(__file__).resolve().parents[2],args.out.resolve(),args.tasks))
