"""Unit and real-harness integration checks for experiments/paired-split2-20261127/build.py."""
from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "devharness"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))


def load_builder():
    spec = importlib.util.spec_from_file_location(
        "paired_split2_build", ROOT / "experiments/paired-split2-20261127/build.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class PairedSplit2Tests(unittest.TestCase):
    def setUp(self):
        self.b = load_builder()

    def test_calls40_ref_matches_frozen_archive_byte_for_byte(self):
        files, digest = self.b.arm_files("calls40-ref")
        self.assertEqual(
            digest, "4d79be90ffd08f594f8ade725995c52a32eac89dcbcedec9a12a7999cea9fc49"
        )
        with zipfile.ZipFile(ROOT / "eval/submission-2026-10-22/submission.zip") as zf:
            for name in zf.namelist():
                self.assertEqual(files[name].encode("utf-8"), zf.read(name))

    def test_v6_frozen_matches_preflight_archive_byte_for_byte(self):
        files, digest = self.b.arm_files("v6-31b-frozen")
        self.assertEqual(
            digest, "0a2eb7f2e567ad25d9d98026de8a340ef49d5dc2f039bd80975aa7e7e2914a98"
        )
        with tempfile.TemporaryDirectory() as td:
            zp = Path(td) / "submission.zip"
            sha = self.b.write_deterministic_zip(zp, files)
            self.assertEqual(
                sha, "b6e22d62b83fa679cf68c5a65c9889246717aa82beb2593b25b01effeb3d80fd"
            )

    def test_v6r_repairs_tmp_and_budget_exceeded_and_validates_in_real_harness(self):
        from adk_submission import (
            ModelRegistry,
            ToolRegistry,
            compile_submission,
            discover_declared_models,
            validate_directory,
        )
        from swegemma.config import EvalConfig, build_submission_limits

        files, digest = self.b.arm_files("v6r-31b")
        self.assertNotEqual(digest[:12], "0a2eb7f2e567")
        prompt = files["prompts/system.md"]
        # Verify all trace-identified defects are addressed
        self.assertNotIn("Scratch files go in /tmp only", prompt)
        self.assertIn("ONLY accept paths inside `/workspace`", prompt)
        self.assertIn("BudgetExceeded", prompt)
        self.assertIn("pyproject.toml", prompt)
        self.assertIn("never draft code blocks in thoughts", prompt)
        self.assertNotIn("{", prompt)
        self.assertNotIn("}", prompt)

        ec = yaml.safe_load(files["eval_config.yaml"])["evaluation"]
        self.assertEqual(
            ec,
            {
                "timeout_seconds": 240,
                "max_tool_calls": 34,
                "max_time_minutes": 6.0,
                "max_turns": 80,
            },
        )

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            zp = td_p / "submission.zip"
            self.b.write_deterministic_zip(zp, files)
            bundle_dir = td_p / "bundle"
            with zipfile.ZipFile(zp) as zf:
                zf.extractall(bundle_dir)
            limits, gen_constraints = build_submission_limits()
            validate_directory(bundle_dir, limits=limits)
            self.assertEqual(
                discover_declared_models(bundle_dir), {"gemma-4-31b-it-qat-w4a16-ct"}
            )
            tr = ToolRegistry()
            for t in (
                "run_command",
                "read_file",
                "edit_file",
                "write_file",
                "get_status",
                "submit_patch",
                "get_code_neighbors",
                "search_similar_code",
                "get_code_subgraph",
            ):
                tr.register(t, lambda **kw: "ok")
            mr = ModelRegistry()
            mr.register("gemma-4-31b-it-qat-w4a16-ct", "openai/mock")
            agent = compile_submission(
                bundle_dir,
                tool_registry=tr,
                model_registry=mr,
                limits=limits,
                generation_constraints=gen_constraints,
            )
            self.assertEqual(agent.name, "swe_agent")
            cfg = EvalConfig(
                tasks_path=ROOT / "evidence/tasks.jsonl",
                snapshots_dir=td_p,
                results_dir=td_p / "res",
                submission_dir=bundle_dir,
                models=mr,
                **ec,
            )
            self.assertEqual(cfg.budget.time_minutes, 6.0)
            self.assertEqual(cfg.budget.tool_calls, 34)
            self.assertEqual(cfg.harness.command_timeout_seconds, 240)

    def test_generated_notebooks_define_all_names_and_select_exact_split_v2_order(self):
        from test_devharness import _bindings, _free_reads

        split = json.loads((ROOT / "devharness/split.json").read_text())
        expected_ids = [t["instance_id"] for t in split["dev"]]
        self.assertEqual(len(expected_ids), 16)

        for arm in ("calls40-ref", "v6r-31b", "v6-31b-frozen"):
            nb, meta, files, digest = self.b.build_arm_notebook(arm)
            self.assertTrue(meta["is_private"])
            self.assertFalse(meta["enable_internet"])
            self.assertEqual(meta["machine_shape"], "NvidiaL4")

            available: set[str] = set()
            for cell in nb["cells"]:
                if cell["cell_type"] != "code":
                    continue
                tree = ast.parse(cell["source"])
                missing = _free_reads(tree) - available
                self.assertFalse(missing, f"{arm}: undefined names {missing}")
                available |= _bindings(tree, module_level=True)

            # Execute cell 0 (constants) and cell 3 (packaging) in a temp dir
            ns: dict = {}
            exec(nb["cells"][1]["source"], ns)
            self.assertEqual(ns["RUN_IDS"], expected_ids)
            self.assertIsNone(ns["RUN_LIMIT"])
            with tempfile.TemporaryDirectory() as td:
                import os

                old_cwd = os.getcwd()
                os.chdir(td)
                try:
                    pkg_ns: dict = {}
                    exec(nb["cells"][4]["source"], pkg_ns)
                    self.assertEqual(pkg_ns["BUNDLE_HASH"], digest[:12])
                    self.assertTrue((Path(td) / "submission.zip").is_file())
                finally:
                    os.chdir(old_cwd)


if __name__ == "__main__":
    unittest.main()
