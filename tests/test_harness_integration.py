"""Construct both generated evaluators with installed packages, without inference.

Run with LITELLM_LOCAL_MODEL_COST_MAP=True .harness-venv/bin/python
tests/test_harness_integration.py. Missing/incompatible packages fail; no stand-ins.
"""
import ast
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_notebook
import build_bundle_run_notebook
from adk_submission import ModelRegistry
from swegemma.evaluate import Evaluator


class HarnessIntegrationTests(unittest.TestCase):
    def test_generated_evaluator_configs_and_manifest_serialization(self):
        for builder in (build_notebook, build_bundle_run_notebook):
            with self.subTest(builder=builder.__name__), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                bundle = root / "bundle"
                bundle.mkdir()
                (bundle / "agent.yaml").write_text("model: fixture\n")
                (bundle / "eval_config.yaml").write_text(
                    "evaluation:\n  max_time_minutes: 4\n  max_tool_calls: 60\n"
                    "  timeout_seconds: 120\n  max_turns: 100\n")
                scope = dict(
                    AGENT_DIR=bundle, TASKS_PATH=ROOT / "evidence/tasks.jsonl",
                    DATA=root, DATA_DIR=root, WORKING_DIR=root, models=ModelRegistry(),
                    adapters=[], GRAPH_DIR=None, EMBEDDINGS_DIR=None, RUN_TASKS=[],
                )
                exec(build_notebook.notebook_provenance.module_cell(), scope)
                manifest = scope["RunManifest"].create(
                    output_root=root / "eval", task_ids=["fixture"],
                    bundle_dir=bundle, input_roots={"bundle": bundle}, settings={}, source={})
                scope.update(RUN_MANIFEST=manifest, EVAL_DIR=manifest.directory)
                cells = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"]
                         for c in builder.build()["cells"] if c["cell_type"] == "code"]
                evaluation = next(c for c in cells if "evaluator = Evaluator(eval_config)" in c)
                tree = ast.parse(evaluation)
                body = next(n.body for n in tree.body if isinstance(n, ast.Try))
                # Run the exact generated imports/configuration and Evaluator constructor.
                # Stop before the inference loop; model clients and server are not started.
                cutoff = next(i for i, n in enumerate(body)
                              if isinstance(n, ast.Assign) and any(
                                  isinstance(t, ast.Name) and t.id == "evaluator" for t in n.targets))
                exec(compile(ast.Module(body=body[:cutoff + 1], type_ignores=[]),
                             "<generated-evaluator>", "exec"), scope)
                self.assertIsInstance(scope["evaluator"], Evaluator)
                config = scope["eval_config"]
                record = scope["evaluation_record"](config)
                manifest.checkpoint("running", evaluation=record)
                saved = json.loads((manifest.directory / "run_meta.json").read_text())
                self.assertEqual(saved["evaluation"], record)
                self.assertEqual(config.results_dir, manifest.directory / "harness-results")
                self.assertEqual(config.sandbox, "subprocess")
                self.assertEqual(config.budget.tool_calls, 60)


if __name__ == "__main__":
    unittest.main(verbosity=2)
