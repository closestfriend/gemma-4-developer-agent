#!/usr/bin/env python3
"""Build a private, synthetic-only E2B CUDA/tool-parser smoke notebook and metadata."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_SOURCE = "google/gemma-4/Other/gemma-4-e2b-it-qat-w4a16-ct/2"

SMOKE = r'''
import hashlib, json, time, uuid
from importlib.metadata import version
import torch
from adk_submission import VllmConfig, VllmServer
from openai import OpenAI

MODEL = Path('/kaggle/input/models/google/gemma-4/other/gemma-4-e2b-it-qat-w4a16-ct/2')
OUT = Path('/kaggle/working') / ('e2b-backend-smoke-' + uuid.uuid4().hex)
OUT.mkdir()
report = {'purpose': 'synthetic backend smoke, not repair evaluation or training data',
          'model_source': 'google/gemma-4/Other/gemma-4-e2b-it-qat-w4a16-ct/2',
          'status': 'starting', 'tensor_parallel_size': 1, 'max_model_len': 32768,
          'weight_identity_policy': 'pinned Kaggle model version and file sizes; config SHA256; no full weight reread',
          'versions': {p: version(p) for p in ['torch', 'transformers', 'vllm', 'adk-submission']}}
def save():
    (OUT / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
save()
server = None
try:
    assert torch.cuda.is_available(), 'CUDA unavailable'
    assert (MODEL / 'config.json').is_file(), f'Expected model input missing: {MODEL}'
    cfg = json.loads((MODEL / 'config.json').read_text())
    report['config_sha256'] = hashlib.sha256((MODEL / 'config.json').read_bytes()).hexdigest()
    report['weight_files'] = {p.name: p.stat().st_size for p in MODEL.glob('*.safetensors')}
    assert report['weight_files'], 'No model weights attached'
    report['gpu_names'] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    save()
    # E2B is served on one GPU. Do not inherit the 31B notebook's automatic TP=4.
    settings = VllmConfig(model=str(MODEL), port=8000, host='127.0.0.1',
                          tool_call_parser='gemma4', reasoning_parser='gemma4',
                          max_model_len=32768, dtype='bfloat16',
                          gpu_memory_utilization=0.85, enable_auto_tool_choice=True,
                          enable_lora=True, max_loras=8, max_lora_rank=128,
                          tensor_parallel_size=1, startup_timeout=600)
    server = VllmServer(settings)
    started = time.perf_counter()
    server.start()
    report['server_startup_seconds'] = time.perf_counter() - started
    client = OpenAI(base_url=server.base_url, api_key='EMPTY', timeout=90)
    available = client.models.list()
    report['served_model_ids'] = [m.id for m in available.data]
    assert report['served_model_ids'], 'No model registered'
    response = client.chat.completions.create(
        model=report['served_model_ids'][0], temperature=0, max_tokens=512,
        messages=[{'role':'system','content':'You are checking a tool interface. Call the requested tool exactly once.'},
                  {'role':'user','content':'Call read_file with filepath exactly example.py. Do not answer without calling the tool.'}],
        tools=[{'type':'function','function':{'name':'read_file', 'description':'Read a file for this synthetic interface probe.',
                'parameters':{'type':'object','properties':{'filepath':{'type':'string'}},'required':['filepath']}}}],
        tool_choice='auto', extra_body={'chat_template_kwargs': {'enable_thinking': False}})
    report['response'] = response.model_dump()
    calls = response.choices[0].message.tool_calls or []
    report['tool_call_valid'] = bool(calls and calls[0].function.name == 'read_file'
                                    and json.loads(calls[0].function.arguments).get('filepath') == 'example.py')
    assert report['tool_call_valid'], 'Synthetic auto tool-call probe failed'
    report['status'] = 'complete'
    print(json.dumps({k: report[k] for k in ['status','gpu_names','server_startup_seconds','tool_call_valid']}, indent=2))
except Exception as exc:
    report['status'] = 'error'
    report['error'] = type(exc).__name__ + ': ' + str(exc)
    raise
finally:
    save()
    if server is not None:
        server.stop()
    print('Saved backend-only smoke artifacts:', OUT)
'''


def build(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    official = json.loads((ROOT / "evidence/official-getting-started.ipynb").read_text())
    install = "".join(official["cells"][2]["source"])
    for source in (install, SMOKE):
        compile(source, "<smoke-cell>", "exec")
    cells = [{"cell_type": "markdown", "metadata": {}, "source":
              "# E2B exact-checkpoint backend smoke\nPrivate, synthetic-only CUDA/serving/tool-parser check. "
              "No bugfix dataset, reference fixes, repair scores, training or competition submission. "
              "Hard session cap: 1800 seconds. Uses official wheelhouse installer; E2B on one GPU.\n"}]
    for index, source in enumerate((install, SMOKE)):
        cells.append({"cell_type": "code", "id": f"smoke-{index}", "metadata": {},
                      "execution_count": None, "outputs": [], "source": source})
    notebook = {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}}
    path = out / "e2b-backend-smoke.ipynb"
    path.write_text(json.dumps(notebook, indent=1) + "\n")
    metadata = json.loads((ROOT / "evidence/official-kernel-metadata.json").read_text())
    metadata.update(id="doozyguy/gemma4-e2b-backend-smoke-20261031", title="Gemma4 E2B Backend Smoke 20261031",
                    code_file=path.name, is_private=True, model_sources=[MODEL_SOURCE], kernel_sources=[])
    metadata.pop("id_no", None)
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (out / "launch-contract.json").write_text(json.dumps({"session_timeout_seconds": 1800,
        "estimated_wall_minutes": [5, 15], "purpose": "backend_smoke_only", "private": True,
        "model_source": MODEL_SOURCE, "kaggle_model_version_id": 897269,
        "private_authoring_dataset_attached": False, "scored_submission": False,
        "notebook_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}, indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    build(parser.parse_args().out)
