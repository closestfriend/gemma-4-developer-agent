"""Shared generated cells for the two inference notebook builders."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROVENANCE_PATH = ROOT / 'devharness/provenance.py'


def module_cell():
    return PROVENANCE_PATH.read_text(encoding='utf-8')


def replace_once(code, old, new):
    if code.count(old) != 1:
        raise ValueError(f'expected exactly one notebook hook: {old!r}')
    return code.replace(old, new)


def source_record(paths, code):
    paths = {PROVENANCE_PATH, Path(__file__), *(Path(p) for p in paths)}
    return {
        'files': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)},
        'generated_code_sha256': hashlib.sha256(json.dumps(code, sort_keys=True).encode()).hexdigest(),
        'code_hash_scope': 'generated cells before SOURCE_PROVENANCE assignment',
    }


def guarded_eval(code):
    return ("if (EVAL_DIR / 'results.csv').exists():\n"
            "    raise FileExistsError('Run already has results; start a new run to repeat it.')\n"
            "try:\n" + '\n'.join('    ' + line for line in code.splitlines()) +
            "\n    RUN_MANIFEST.checkpoint('complete')\n"
            "except BaseException as _run_error:\n"
            "    RUN_MANIFEST.checkpoint('failed', error=f'{type(_run_error).__name__}: {_run_error}')\n"
            "    raise\n")


def before_server(*, working, data, wheelhouse, task_ids, server, budgets):
    return f'''
# Inventory inputs before inference. Full content hashing includes weights and wheels.
from dataclasses import asdict
RUN_MANIFEST = RunManifest.create(
    output_root={working} / 'eval', task_ids={task_ids}, bundle_dir=AGENT_DIR,
    input_roots={{'model': MODEL_PATH, 'competition_data': {data}, 'wheelhouse': {wheelhouse}}},
    settings={{'model_name': TARGET_MODEL_NAME, 'model_mount': str(MODEL_PATH),
              'model_revision': MODEL_PATH.name,
              'dataset_revision': None, 'wheelhouse_revision': None,
              'revision_note': 'dataset version IDs unavailable in notebook; exact content hashes recorded',
              'sandbox': 'subprocess', 'budgets': {budgets}, 'serving': asdict(vllm_cfg),
              'seed_policy': 'No seed override; unchanged bundle sampling and recorded serving defaults. Repeats are not deterministic.'}},
    source=SOURCE_PROVENANCE, repeat_id=REPEAT_ID,
)
EVAL_DIR = RUN_MANIFEST.directory
print('Run artifacts:', EVAL_DIR)
print('Actual ordered task hash:', RUN_MANIFEST.data['task_ids_sha256'])
RUN_MANIFEST.checkpoint('starting_server')
_server_start = time.perf_counter()
try:
    {server}.start()
except BaseException as _server_error:
    RUN_MANIFEST.checkpoint('failed', error=f'{{type(_server_error).__name__}}: {{_server_error}}')
    raise
RUN_MANIFEST.checkpoint('ready', server_startup_seconds=time.perf_counter() - _server_start)
'''
