"""Run provenance, embedded verbatim in inference notebooks; standard library only."""
from __future__ import annotations

import hashlib
import dataclasses
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path


def ordered_task_hash(task_ids: list[str]) -> str:
    if not task_ids or any(not isinstance(i, str) or not i.strip() for i in task_ids):
        raise ValueError('task IDs must be nonempty strings in a nonempty list')
    if len(set(task_ids)) != len(task_ids):
        raise ValueError('duplicate task IDs in one repeat')
    return hashlib.sha256(json.dumps(task_ids, separators=(',', ':')).encode()).hexdigest()


def fingerprint_tree(root: Path) -> dict:
    """Hash every byte, streaming large weights/wheels; digest matches bundle convention."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(root)
    paths = sorted(root.rglob('*')) if root.is_dir() else [root]
    digest = hashlib.sha256()
    files = []
    for path in paths:
        if path.is_symlink() and (path.is_dir() or not path.exists()):
            raise ValueError(f'cannot fully inventory linked directory or broken link: {path}')
        if not path.is_file():
            continue
        name = path.relative_to(root).as_posix() if root.is_dir() else path.name
        file_digest = hashlib.sha256()
        size = 0
        digest.update(name.encode() + b'\0')
        with path.open('rb') as fh:
            for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b''):
                file_digest.update(chunk)
                digest.update(chunk)
                size += len(chunk)
        digest.update(b'\0')
        files.append({'path': name, 'bytes': size, 'sha256': file_digest.hexdigest()})
    if not files:
        raise ValueError(f'input has no files: {root}')
    return {'path': str(root), 'sha256': digest.hexdigest(), 'files': files}


def execution_environment() -> dict:
    try:
        gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version',
                              '--format=csv,noheader'], capture_output=True, text=True, timeout=10)
        hardware = {'gpu_query_returncode': gpu.returncode, 'gpus': gpu.stdout.strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        hardware = {'gpus': None, 'query_error': type(exc).__name__}
    hardware.update(machine=platform.machine(), cpu_count=os.cpu_count())
    # Do not capture credentials, URLs, or the full process environment.
    safe_env = ('LITELLM_LOCAL_MODEL_COST_MAP', 'TRANSFORMERS_NO_TF',
                'VLLM_WORKER_MULTIPROC_METHOD', 'VLLM_ENGINE_READY_TIMEOUT_S',
                'VLLM_NO_USAGE_STATS', 'OTEL_SDK_DISABLED', 'PYTORCH_CUDA_ALLOC_CONF',
                'VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS')
    packages = sorted(({'name': d.metadata['Name'], 'version': d.version}
                       for d in importlib.metadata.distributions()), key=lambda d: (d['name'] or '', d['version']))
    return {'python': sys.version, 'platform': platform.platform(), 'hardware': hardware,
            'distributions': packages, 'environment': {k: os.environ.get(k) for k in safe_env}}


def evaluation_record(config) -> dict:
    """Effective evaluator budgets and policies, excluding model clients and secrets."""
    def plain(value):
        if dataclasses.is_dataclass(value):
            return plain(dataclasses.asdict(value))
        if hasattr(value, 'model_dump'):
            return value.model_dump(mode='json')
        if isinstance(value, dict):
            return {k: plain(v) for k, v in value.items()}
        if isinstance(value, (list, tuple, set, frozenset)):
            return [plain(v) for v in value]
        if isinstance(value, Path):
            return str(value)
        return value
    return {name: plain(getattr(config, name)) for name in (
        'sandbox', 'budget', 'harness', 'limits', 'generation_constraints',
        'context_cache_config', 'events_compaction_config', 'concurrency',
        'enable_sandbox_testing')}


class RunManifest:
    def __init__(self, directory: Path, data: dict):
        self.directory, self.data = directory, data

    @classmethod
    def create(cls, *, output_root: Path, task_ids: list[str], bundle_dir: Path,
               input_roots: dict, settings: dict, source: dict,
               repeat_id: str | None = None, run_id: str | None = None):
        task_hash = ordered_task_hash(task_ids)
        run_id = run_id or uuid.uuid4().hex
        if not run_id or run_id in ('.', '..') or Path(run_id).name != run_id:
            raise ValueError('run_id must be one path component')
        directory = Path(output_root) / run_id
        directory.mkdir(parents=True, exist_ok=False)
        data = {'schema_version': 1, 'run_id': run_id, 'repeat_id': repeat_id or run_id,
                'started_at': datetime.now(timezone.utc).isoformat(),
                'task_ids': list(task_ids), 'task_ids_sha256': task_hash,
                'completed_task_ids': [], 'settings': settings, 'source': source,
                'status': 'collecting', 'results_csv': 'results.csv',
                'harness_results': 'harness-results'}
        obj = cls(directory, data)
        obj.checkpoint('collecting')
        start = time.perf_counter()
        try:
            obj.data['bundle'] = fingerprint_tree(bundle_dir)
            with zipfile.ZipFile(directory / 'bundle.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
                for file in obj.data['bundle']['files']:
                    archive.write(Path(bundle_dir) / file['path'], file['path'])
            obj.data['sampling_files'] = {
                f['path']: (Path(bundle_dir) / f['path']).read_text(encoding='utf-8')
                for f in obj.data['bundle']['files'] if 'sampling' in f['path'] and f['path'].endswith(('.yaml', '.yml'))}
            obj.data['inputs'] = {name: fingerprint_tree(path) for name, path in sorted(input_roots.items())}
            obj.data['environment'] = execution_environment()
            obj.data['hashing_seconds'] = time.perf_counter() - start
            obj.checkpoint('prepared')
        except BaseException as exc:
            obj.checkpoint('failed', error=f'{type(exc).__name__}: {exc}')
            raise
        return obj

    def checkpoint(self, status: str, completed_task: str | None = None, **details) -> None:
        completed = list(self.data['completed_task_ids'])
        if completed_task is not None:
            if completed != self.data['task_ids'][:len(completed)] or self.data['task_ids'][len(completed):len(completed)+1] != [completed_task]:
                raise ValueError('completed tasks must match the declared run order exactly')
            completed.append(completed_task)
        if status == 'complete' and completed != self.data['task_ids']:
            raise ValueError('cannot complete a run with unrecorded tasks')
        data = dict(self.data, **details, status=status, completed_task_ids=completed,
                    updated_at=datetime.now(timezone.utc).isoformat())
        encoded = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n'
        temp = self.directory / '.run_meta.json.tmp'
        with temp.open('w', encoding='utf-8') as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(temp, self.directory / 'run_meta.json')
        self.data = data
