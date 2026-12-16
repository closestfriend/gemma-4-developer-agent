"""Leakage-oriented regressions for phase-one input construction."""
import copy
import hashlib
import importlib.util
import io
import tarfile
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("isolation_inputs", ROOT / "experiments/curated_repair/isolation_inputs.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def task():
    return {"instance_id": "x_1", "repo": "owner/repo", "base_commit": "a" * 40,
            "problem_statement": "issue", "patch": "GOLD_SENTINEL", "test_patch": "TEST_SENTINEL",
            "fix_commit": "b" * 40, "FAIL_TO_PASS": ["test_secret"], "source_files": ["answer.py"]}


class IsolationTests(unittest.TestCase):
    def archive(self, members):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "snapshot.tgz"
            with tarfile.open(p, "w:gz") as out:
                for name, kind, content in members:
                    info = tarfile.TarInfo(name)
                    info.type = kind
                    if kind == tarfile.REGTYPE:
                        info.size = len(content)
                        out.addfile(info, io.BytesIO(content))
                    else:
                        info.linkname = "target"
                        out.addfile(info)
            return m.archive_inventory(p)

    def test_task_allowlist_preserves_original_and_defaults(self):
        row = task(); original = copy.deepcopy(row)
        out = m.agent_task(row)
        self.assertEqual(set(out), {"instance_id", "repo", "base_commit", "problem_statement", "hints_text"})
        self.assertEqual(out["hints_text"], "")
        self.assertNotIn("SENTINEL", str(out))
        self.assertEqual(row, original)
        for key in ["instance_id", "repo", "base_commit", "problem_statement"]:
            for bad in [None, "", " ", 1]:
                with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                    m.agent_task(dict(row, **{key: bad}))
        with self.assertRaises(ValueError):
            m.agent_task(dict(row, hints_text=None))

    def test_inventory_preserves_base_git_and_normalizes_paths(self):
        files = [(".", tarfile.DIRTYPE, b""), ("./.git/config", tarfile.REGTYPE, b"base config"),
                 ("././src/a.py", tarfile.REGTYPE, b"base source")]
        out = self.archive(files)
        self.assertEqual(out, {".git/config": hashlib.sha256(b"base config").hexdigest(),
                               "src/a.py": hashlib.sha256(b"base source").hexdigest()})

    def test_links_and_special_nodes_fail_closed(self):
        for kind in [tarfile.SYMTYPE, tarfile.LNKTYPE, tarfile.FIFOTYPE, tarfile.CHRTYPE, tarfile.BLKTYPE]:
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                self.archive([("legit.py", tarfile.REGTYPE, b"base"), ("unsafe", kind, b"")])

    def test_unsafe_paths_and_normalized_duplicates_rejected(self):
        for path in ["../x", "/x", "./../x", "C:/x", "C:x", "a\\..\\x"]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.archive([(path, tarfile.REGTYPE, b"bad")])
        with self.assertRaises(ValueError):
            self.archive([("./a", tarfile.REGTYPE, b"x"), ("././a", tarfile.REGTYPE, b"y")])
        for members in [[], [(".", tarfile.DIRTYPE, b"")]]:
            with self.assertRaises(ValueError):
                self.archive(members)


if __name__ == "__main__":
    unittest.main()
