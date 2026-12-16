"""Protect split independence, source identity, and private grading-input integrity."""
import copy
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

MODULE = Path(__file__).resolve().parents[1] / "experiments/curated_repair/prepare_external.py"
spec = importlib.util.spec_from_file_location("prepare_external", MODULE)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def tasks():
    return [{"instance_id": f"task_{i}", "repo": f"owner/repo_{i // 2}", "base_commit": "a" * 40,
             "problem_statement": "Find the bug", "patch": "source diff", "test_patch": "test diff",
             "verified": True, "fail_to_pass": ["tests/test_x.py::test_x"], "notes": ""}
            for i in range(42)]


class PreparationTests(unittest.TestCase):
    def test_input_validation_and_original_preservation(self):
        rows = tasks()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tasks.jsonl"
            p.write_text("\n" + "\n".join(json.dumps(r) for r in rows))
            self.assertEqual(m.load_records(p), rows)
            for field, value in [("instance_id", "../x"), ("repo", "../repo"), ("repo", "owner/."),
                                 ("base_commit", "A" * 40), ("test_patch", " "), ("verified", 1),
                                 ("fail_to_pass", []), ("patch", None)]:
                with self.subTest(field=field, value=value):
                    broken = dict(rows[0], **{field: value})
                    p.write_text(json.dumps(broken))
                    with self.assertRaisesRegex(ValueError, "line 1"):
                        m.load_records(p)
            for raw in ["[]", "null", "not-json", "", json.dumps(rows[0]) + "\n" + json.dumps(rows[0])]:
                p.write_text(raw)
                with self.assertRaises(ValueError):
                    m.load_records(p)

    def test_deterministic_repository_disjoint_split(self):
        rows = tasks()
        before = copy.deepcopy(rows)
        split = m.make_split(rows)
        self.assertEqual(split, m.make_split(list(reversed(rows))))
        self.assertEqual(rows, before)
        groups = list(split["roles"].values())
        self.assertEqual([len(g["repos"]) for g in groups], [11, 5, 5])
        for i, group in enumerate(groups):
            for other in groups[i + 1:]:
                self.assertFalse(set(group["repos"]) & set(other["repos"]))
                self.assertFalse(set(group["task_ids"]) & set(other["task_ids"]))
        self.assertEqual(sorted(t for g in groups for t in g["task_ids"]), sorted(r["instance_id"] for r in rows))
        rows[0]["repo"] = "python-poetry/tomlkit"
        self.assertEqual(m.make_split(rows)["roles"]["authoring"]["repos"][0], "python-poetry/tomlkit")
        with self.assertRaises(ValueError):
            m.make_split(rows + [rows[0]])
        with self.assertRaises(ValueError):
            m.make_split(tasks()[:2])

    def test_pilot_is_authoring_only_and_prioritizes_clean_notes(self):
        rows = tasks()
        split = m.make_split(rows)
        pilot = m.select_pilot(rows, split)
        self.assertEqual(len(pilot), 6)
        self.assertEqual(pilot, m.select_pilot(list(reversed(rows)), split))
        self.assertTrue(set(pilot) <= set(split["roles"]["authoring"]["task_ids"]))
        repo = split["roles"]["authoring"]["repos"][0]
        candidates = [r for r in rows if r["repo"] == repo]
        candidates[0]["notes"] = "tests still failing after fix"
        self.assertEqual(m.select_pilot(rows, split, 1), [candidates[1]["instance_id"]])
        for limit in [0, -1, 12, True]:
            with self.assertRaises(ValueError):
                m.select_pilot(rows, split, limit)
        corrupt = copy.deepcopy(split)
        corrupt["roles"]["authoring"]["task_ids"] = []
        with self.assertRaises(ValueError):
            m.select_pilot(rows, corrupt)

    def test_export_hashes_fail_closed_and_overwrite_refusal(self):
        rows = tasks()
        with tempfile.TemporaryDirectory() as tmp:
            source, out = Path(tmp) / "source.jsonl", Path(tmp) / "out"
            source.write_text("".join(json.dumps(r) + "\n" for r in rows))
            raw = source.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            for bad in ["0" * 64, "A" * 64, "short"]:
                with self.assertRaises(ValueError):
                    m.prepare(source, bad, "revision", out)
                self.assertFalse(out.exists())
            with self.assertRaises(ValueError):
                m.prepare(source, digest, "revision", out, pilot_size=99)
            self.assertFalse(out.exists())
            manifest = m.prepare(source, digest, "revision", out)
            self.assertEqual(source.read_bytes(), raw)
            self.assertEqual(manifest["sha256"], digest)
            self.assertNotIn("source_manifest.json", manifest["output_file_sha256"])
            for name, expected in manifest["output_file_sha256"].items():
                self.assertEqual(hashlib.sha256((out / name).read_bytes()).hexdigest(), expected)
            ids = json.loads((out / "pilot-task-ids.json").read_text())
            exported = [json.loads(line) for line in (out / "pilot-tasks.jsonl").read_text().splitlines()]
            self.assertEqual([r["instance_id"] for r in exported], ids)
            original = {r["instance_id"]: r for r in rows}
            for row in exported:
                self.assertEqual(row.pop("FAIL_TO_PASS"), row["fail_to_pass"])
                self.assertEqual(row, original[row["instance_id"]])
            snapshot = {p.name: p.read_bytes() for p in out.iterdir()}
            with self.assertRaises(FileExistsError):
                m.prepare(source, digest, "revision", out)
            self.assertEqual(snapshot, {p.name: p.read_bytes() for p in out.iterdir()})

    def test_audit_is_descriptive(self):
        rows = tasks()
        rows[0]["notes"] = "tests still failing after fix"
        audit = m.audit_records(rows)
        self.assertEqual(audit["tasks_with_residual_failure"], ["task_0"])
        self.assertEqual(audit["missing_python_version_count"], 42)
        self.assertEqual(sum(audit["per_repo_counts"].values()), 42)

    def test_file_level_labels_use_documented_harness_fallback(self):
        rows = tasks()
        rows[0]["repo"] = "python-poetry/tomlkit"  # Ensure pilot includes this row.
        rows[0]["fail_to_pass"] = ["tests/test_x.py"]
        with tempfile.TemporaryDirectory() as tmp:
            source, out = Path(tmp) / "source.jsonl", Path(tmp) / "out"
            source.write_text("".join(json.dumps(r) + "\n" for r in rows))
            manifest = m.prepare(source, m.sha256(source.read_bytes()), "revision", out)
            exported = [json.loads(s) for s in (out / "pilot-tasks.jsonl").read_text().splitlines()]
            self.assertEqual(exported[0]["fail_to_pass"], ["tests/test_x.py"])
            self.assertEqual(exported[0]["FAIL_TO_PASS"], [])
            self.assertEqual(manifest["verifier_label_policy"]["task_0"],
                             "test_patch_function_fallback_for_file_level_source_labels")
            self.assertEqual(json.loads((out / "audit.json").read_text())["tasks_with_file_level_labels"], ["task_0"])


if __name__ == "__main__":
    unittest.main()
