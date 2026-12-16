"""CPU-only provenance and generated-run tests: python3 tests/test_provenance.py."""
import hashlib
import ast
import asyncio
import contextlib
import csv
import io
import json
import os
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'devharness'))
sys.path.insert(0, str(ROOT / 'scripts'))


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        import provenance
        self.p = provenance
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.bundle = self.root / 'bundle'
        self.bundle.mkdir()
        (self.bundle / 'agent.yaml').write_text('model: example\n')
        (self.bundle / 'sampling.yaml').write_text('temperature: 0.2\n')
        self.data = self.root / 'data'
        self.data.mkdir()
        (self.data / 'tasks.jsonl').write_text('{}\n')

    def create(self, **overrides):
        kwargs = dict(output_root=self.root / 'eval', task_ids=['b', 'a'],
                      bundle_dir=self.bundle, input_roots={'dataset': self.data},
                      settings={'sandbox': 'subprocess', 'seed_policy': 'not explicitly set'},
                      source={'generator_sha256': 'fixture'}, repeat_id='trial-1')
        kwargs.update(overrides)
        return self.p.RunManifest.create(**kwargs)

    def test_ordered_actual_task_hash_and_repeat_identity(self):
        m = self.create()
        saved = json.loads((m.directory / 'run_meta.json').read_text())
        self.assertEqual(saved['task_ids'], ['b', 'a'])
        self.assertEqual(saved['task_ids_sha256'], hashlib.sha256(b'["b","a"]').hexdigest())
        self.assertEqual(saved['repeat_id'], 'trial-1')
        self.assertNotEqual(saved['task_ids_sha256'], self.create(task_ids=['a', 'b']).data['task_ids_sha256'])
        self.assertNotEqual(saved['task_ids_sha256'], self.create(task_ids=['b']).data['task_ids_sha256'])

    def test_content_fingerprints_change_with_bundle_and_input_bytes(self):
        first = self.create().data
        (self.bundle / 'agent.yaml').write_text('model: changed\n')
        (self.data / 'tasks.jsonl').write_text('{"changed":true}\n')
        second = self.create().data
        self.assertNotEqual(first['bundle']['sha256'], second['bundle']['sha256'])
        self.assertNotEqual(first['inputs']['dataset']['sha256'], second['inputs']['dataset']['sha256'])
        self.assertEqual(first['bundle']['files'][1]['sha256'], hashlib.sha256(b'temperature: 0.2\n').hexdigest())
        self.assertIn('distributions', first['environment'])
        self.assertIn('hardware', first['environment'])

    def test_missing_inputs_and_duplicate_tasks_fail(self):
        with self.assertRaises(FileNotFoundError):
            self.create(input_roots={'missing': self.root / 'absent'})
        for ids in ([], ['a', 'a'], ['']):
            with self.assertRaises(ValueError):
                self.create(task_ids=ids)

    def test_progress_failure_and_exclusive_run_directories(self):
        m = self.create(run_id='fixed')
        with self.assertRaises(FileExistsError):
            self.create(run_id='fixed')
        m.checkpoint('running', completed_task='b')
        with self.assertRaises(ValueError):
            m.checkpoint('complete')
        m.checkpoint('failed', error='test interruption')
        saved = json.loads((m.directory / 'run_meta.json').read_text())
        self.assertEqual(saved['completed_task_ids'], ['b'])
        self.assertEqual(saved['status'], 'failed')
        self.assertEqual(saved['error'], 'test interruption')
        self.assertEqual(list(m.directory.glob('*.tmp')), [])

    def test_complete_requires_all_tasks_in_order(self):
        m = self.create()
        with self.assertRaises(ValueError):
            m.checkpoint('running', completed_task='a')
        m.checkpoint('running', completed_task='b')
        m.checkpoint('running', completed_task='a')
        m.checkpoint('complete')
        self.assertEqual(json.loads((m.directory / 'run_meta.json').read_text())['status'], 'complete')

    def test_packaged_selection_rejects_bad_limits_duplicates_and_unknown_ids(self):
        import build_bundle_run_notebook as builder
        for kwargs in ({'limit': 0}, {'limit': -1}, {'ids': []},
                       {'ids': ['rich_3905', 'rich_3905']}, {'ids': ['missing']}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                builder.build(**kwargs)

    def test_provenance_hooks_fail_on_missing_or_ambiguous_source(self):
        from notebook_provenance import replace_once
        for code in ("changed()", "start()\nstart()"):
            with self.assertRaises(ValueError):
                replace_once(code, "start()", "record_then_start()")
        self.assertEqual(replace_once("start()", "start()", "record_then_start()"),
                         "record_then_start()")

    def test_packaged_notebooks_match_generator_and_define_dependencies(self):
        import build_bundle_run_notebook as builder
        from test_devharness import _free_reads, _bindings
        variants = {
            "gemma4-run-budget-fit.ipynb": {},
            "gemma4-run-budget-fit-smoke.ipynb": {"limit": 2},
            "gemma4-run-budget-fit-unassigned.ipynb": {"task_set": "unassigned"},
            "gemma4-run-calls-40-capped.ipynb": {
                "variant": "calls-40",
                "ids": ["rich_3061", "fastapi_14306", "fastapi_14986", "fastapi_14487",
                        "fastapi_14873", "rich_3063", "rich_3470", "rich_3471", "rich_3472",
                        "rich_4076", "rich_4079", "rich_3905", "fastapi_5077"]},
        }
        for name, kwargs in variants.items():
            with self.subTest(notebook=name):
                notebook = builder.build(**kwargs)
                self.assertEqual(json.loads((ROOT / "notebook" / name).read_text()), notebook)
                available = set()
                for cell in notebook["cells"]:
                    if cell["cell_type"] != "code":
                        continue
                    tree = ast.parse(cell["source"])
                    self.assertFalse(_free_reads(tree) - available,
                                     f"undefined: {_free_reads(tree) - available}")
                    available |= _bindings(tree, module_level=True)

    def test_packaged_loop_checkpoints_flushed_rows_and_preserves_failure(self):
        import build_bundle_run_notebook as builder
        import notebook_provenance
        for fail_second in (False, True):
            m = self.create()
            class FakeEvaluator:
                def __init__(self, config):
                    pass

                async def _run_agent_sandbox(self):
                    return None

                async def evaluate_task(self, *, task, task_index, total_tasks):
                    if fail_second and task_index == 2:
                        raise RuntimeError('inference boundary failed')
                    await self._run_agent_sandbox()
                    return types.SimpleNamespace(resolved=True, status='SUCCESS', test_exit_code=0,
                        agent_patch='patch', tool_calls=1, total_llm_calls=1, total_tokens=10)

            config = types.SimpleNamespace(**dict.fromkeys([
                'sandbox', 'budget', 'harness', 'limits', 'generation_constraints',
                'context_cache_config', 'events_compaction_config', 'concurrency',
                'enable_sandbox_testing']))
            ns = {'RUN_MANIFEST': m, 'EVAL_DIR': m.directory, 'eval_config': config,
                  'Evaluator': FakeEvaluator, 'time': time, 'os': os,
                  'evaluation_record': self.p.evaluation_record,
                  'run_sync': lambda fn, **kw: asyncio.run(fn(**kw)),
                  'SAMPLE_TASKS': [types.SimpleNamespace(instance_id=i, repo='fixture') for i in ['b','a']],
                  'pd': types.SimpleNamespace(DataFrame=lambda *a, **kw: None), 'display': lambda x: None}
            code = notebook_provenance.guarded_eval(builder.LOOP)
            with contextlib.redirect_stdout(io.StringIO()):
                if fail_second:
                    with self.assertRaisesRegex(RuntimeError, 'inference boundary'):
                        exec(code, ns)
                else:
                    exec(code, ns)
            saved = json.loads((m.directory / 'run_meta.json').read_text())
            with (m.directory / 'results.csv').open() as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(saved['completed_task_ids'], [r['instance_id'] for r in rows])
            self.assertEqual(len(rows), 1 if fail_second else 2)
            self.assertEqual(saved['status'], 'failed' if fail_second else 'complete')
            self.assertEqual(rows[0]['run_id'], saved['run_id'])
            self.assertEqual(rows[0]['repeat_id'], 'trial-1')
            before = (m.directory / 'run_meta.json').read_bytes()
            with self.assertRaises(FileExistsError):
                exec(code, ns)
            self.assertEqual((m.directory / 'run_meta.json').read_bytes(), before)

    def test_legacy_checkpoint_failure_preserves_one_row_and_repeat_label(self):
        import build_notebook
        import instrument
        manifest = self.create()
        scope = {"RunRecorder": instrument.RunRecorder, "RUN_MANIFEST": manifest}
        tree = ast.parse(build_notebook.EVAL)
        recorder_class = next(n for n in tree.body
                              if isinstance(n, ast.ClassDef) and n.name == "ManifestRecorder")
        exec(compile(ast.Module(body=[recorder_class], type_ignores=[]), "<recorder>", "exec"), scope)
        recorder = scope["ManifestRecorder"](
            str(manifest.directory / "results.csv"), run_id=manifest.data["run_id"],
            repeat_id=manifest.data["repeat_id"], task_ids_sha256=manifest.data["task_ids_sha256"])
        self.addCleanup(recorder.close)
        original_checkpoint = manifest.checkpoint
        calls = []
        def fail_once(*args, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                raise OSError("checkpoint failed")
            original_checkpoint(*args, **kwargs)
        manifest.checkpoint = fail_once
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(OSError, "checkpoint failed"):
            instrument.run_with_runner(
                lambda *args: {"resolved": True, "agent_patch": "patch", "test_exit_code": 0},
                ["b", "a"], {}, recorder)
        with (manifest.directory / "results.csv").open() as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual([(r["instance_id"], r["resolved"]) for r in rows], [("b", "1")])
        self.assertEqual(rows[0]["repeat_id"], "trial-1")
        self.assertEqual(rows[0]["task_ids_sha256"], manifest.data["task_ids_sha256"])

    def test_server_failure_is_recorded_before_inference(self):
        import dataclasses
        import notebook_provenance
        @dataclasses.dataclass
        class Config:
            model: str = 'fixture'
        class Server:
            def start(self):
                raise RuntimeError('server failed')
        ns = {'RunManifest': self.p.RunManifest, 'WORK': self.root / 'work',
              'DATA': self.data, 'WHEELS': self.data, 'MODEL_PATH': self.data,
              'AGENT_DIR': self.bundle, 'TARGET_MODEL_NAME': 'fixture', 'IDS': ['b','a'],
              'SOURCE_PROVENANCE': {'source': 'fixture'}, 'REPEAT_ID': 'trial-1',
              'vllm_cfg': Config(), 'server': Server(), 'time': time}
        code = notebook_provenance.before_server(working='WORK', data='DATA', wheelhouse='WHEELS',
                   task_ids='IDS', server='server', budgets="{'max_tool_calls': 28}")
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, 'server failed'):
            exec(code, ns)
        saved = json.loads((ns['EVAL_DIR'] / 'run_meta.json').read_text())
        self.assertEqual(saved['status'], 'failed')
        self.assertIn('server failed', saved['error'])
        self.assertEqual(saved['completed_task_ids'], [])


if __name__ == '__main__':
    unittest.main()
