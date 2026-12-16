#!/usr/bin/env python3
"""Build the calls40-editfix submission: the frozen 0.20 calls-40 bundle plus
prompt-only repairs for measured failure modes.

Changes from the frozen calls-40 bundle (bundle 4d79be90ffd0):
1. Budget text corrected from 28 to 40 tool calls, with the same pacing target
   (edit by call 12, no new exploration after call 28). The harness already
   enforced 40; the prompt previously told the model 28.
2. Edit-recovery rule for schema-rejected / no-match / multi-match edit_file
   calls, with a write_file fallback. This targets the 48 refused calls and
   ~400 s of model time measured across the 45-task traces.
3. Parallel-implementation rule borrowed from the 0.24 public v6 prompt
   (sync/async, Client/AsyncClient, overloads, __all__), without v6's long
   ceremonial verification procedure.
4. Scratch-file prohibition and explicit submit-on-broken-environment rule,
   targeting empty patches and /workspace pollution.

Caps are unchanged: 8 min / 40 calls / 80 turns / 240 s command ceiling.
The output is a deterministic submission.zip and a CPU packaging notebook.
"""

from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CALLS40_ZIP = ROOT / "eval/submission-2026-10-22/submission.zip"
OFFICIAL_METADATA = ROOT / "evidence/official-kernel-metadata.json"
OUT = ROOT / "eval/calls40-editfix-20261130"

sys.path.insert(0, str(ROOT / "scripts"))
import build_bundle_run_notebook as runner  # noqa: E402


def read_zip_files(zip_path: Path) -> dict[str, str]:
    with zipfile.ZipFile(zip_path) as zf:
        assert zf.testzip() is None, f"corrupt archive: {zip_path}"
        return {
            name: zf.read(name).decode("utf-8")
            for name in sorted(zf.namelist())
            if not name.endswith("/")
        }


def replace_once(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, f"expected exactly one match, found {text.count(old)}: {old[:80]!r}"
    return text.replace(old, new, 1)


def bundle_digest(files: dict[str, str]) -> str:
    digest = hashlib.sha256()
    for name in sorted(files):
        digest.update(name.encode("utf-8") + b"\0" + files[name].encode("utf-8") + b"\0")
    return digest.hexdigest()


def edit_files() -> dict[str, str]:
    files = read_zip_files(CALLS40_ZIP)
    assert bundle_digest(files).startswith("4d79be90ffd0"), "unexpected calls-40 base"

    p = files["prompts/system.md"]
    p = replace_once(
        p,
        "- Apply the minimal necessary fix or feature directly to the source files using `edit_file` or `write_file`.\n"
        "- Strictly adhere to specified error strings, exception types, HTTP status codes, and API signatures.\n"
        "- For documentation code tasks (e.g. FastAPI), edit executable code under `docs_src/`.",
        "- Apply the minimal necessary fix or feature directly to the source files using `edit_file` or `write_file`.\n"
        "- Copy `old_string` exactly from the file, including whitespace. If `edit_file` is rejected for missing or invalid arguments, or reports no match or multiple matches: do not resend the same call. Re-read the exact region and retry with a shorter unique snippet. After two failures, use `write_file` with the complete corrected file, or an inline `python3 -c` replacement via `run_command` that asserts the old text occurs exactly once.\n"
        "- If the same behaviour has parallel implementations (sync and async variants, Client and AsyncClient, several backends or transports, typing overloads, re-exports in `__init__.py` or `__all__`), apply the change to every one of them. Hidden tests often exercise more than one.\n"
        "- Do not create scratch files under `/workspace`; any untracked file becomes part of the graded patch. Use inline `python3 -c` via `run_command` for throwaway checks.\n"
        "- Strictly adhere to specified error strings, exception types, HTTP status codes, and API signatures.\n"
        "- For documentation code tasks (e.g. FastAPI), edit executable code under `docs_src/`.",
    )
    p = replace_once(
        p,
        "## Budget: 28 tool calls, 8 minutes\n"
        "- You have at most 28 tool calls and 8 minutes for this task. When either runs out, the working tree is graded as it is, so an edit made in time counts even if you never reach `submit_patch`.\n"
        "- Use at most about 10 tool calls to find and read the code.\n"
        "- By your 12th tool call you must have edited a source file. If you have not, stop exploring and make your best-guess edit in the most likely place now. Runs that are still only reading after 12 calls almost never succeed; more reading does not help.\n"
        "- After your edit: one compile check or one targeted test, a correction if needed, then `submit_patch`. Do not start new exploration after your 20th tool call.",
        "## Budget: 40 tool calls, 8 minutes\n"
        "- You have at most 40 tool calls and 8 minutes for this task. When either runs out, the working tree is graded as it is, so an edit made in time counts even if you never reach `submit_patch`.\n"
        "- Use at most about 10 tool calls to find and read the code.\n"
        "- By your 12th tool call you must have edited a source file. If you have not, stop exploring and make your best-guess edit in the most likely place now. Runs that are still only reading after 12 calls almost never succeed; more reading does not help.\n"
        "- After your edit: one compile check or one targeted test, a correction if needed, then `submit_patch`. Do not start new exploration after your 28th tool call.",
    )
    p = replace_once(
        p,
        "- Once your targeted test passes:\n"
        "  1. Call `submit_patch` immediately.\n"
        "  2. Verify `patch_size > 0` and `files_changed > 0`.\n"
        "  3. Output a short summary of the fix to end the session.",
        "- Once your targeted test passes:\n"
        "  1. Call `submit_patch` immediately.\n"
        "  2. Verify `patch_size > 0` and `files_changed > 0`.\n"
        "  3. Output a short summary of the fix to end the session.\n"
        "- `submit_patch` does not count toward the 40-call limit. Call it as soon as a source edit exists; if you still have calls, continue improving and submit again.\n"
        "- If no targeted test can run because of pre-existing missing fixtures or import errors, submit the source edit anyway. Do not repair the test environment.",
    )
    assert "{" not in p and "}" not in p, "ADK template braces must not appear in system.md"
    files["prompts/system.md"] = p
    return files


def package_cell_code(files: dict[str, str], expected_digest: str) -> str:
    payload = json.dumps(files, sort_keys=True)
    return (
        "import hashlib, json, zipfile\n"
        "from pathlib import Path\n\n"
        f"FILES = json.loads({payload!r})\n"
        f"EXPECTED_BUNDLE_SHA256 = {expected_digest!r}\n"
        "assert '{' not in FILES['prompts/system.md'] and '}' not in FILES['prompts/system.md']\n"
        "out = Path('/kaggle/working') if Path('/kaggle/working').is_dir() else Path.cwd()\n"
        "zip_path = out / 'submission.zip'\n"
        "with zipfile.ZipFile(zip_path, 'w') as zf:\n"
        "    for name, content in sorted(FILES.items()):\n"
        "        info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))\n"
        "        info.compress_type = zipfile.ZIP_DEFLATED\n"
        "        info.external_attr = 0o100644 << 16\n"
        "        zf.writestr(info, content.encode('utf-8'))\n"
        "_digest = hashlib.sha256()\n"
        "with zipfile.ZipFile(zip_path) as zf:\n"
        "    assert zf.testzip() is None and set(zf.namelist()) == set(FILES)\n"
        "    for _n in sorted(zf.namelist()):\n"
        "        _digest.update(_n.encode('utf-8') + b'\\0' + zf.read(_n) + b'\\0')\n"
        "assert _digest.hexdigest() == EXPECTED_BUNDLE_SHA256, (\n"
        "    f'bundle content hash mismatch: {_digest.hexdigest()} != {EXPECTED_BUNDLE_SHA256}')\n"
        "BUNDLE_HASH = _digest.hexdigest()[:12]\n"
        "ZIP_SHA256 = hashlib.sha256(zip_path.read_bytes()).hexdigest()\n"
        "print('Submission:', zip_path)\n"
        "print('Bundle content hash:', BUNDLE_HASH)\n"
        "print('ZIP SHA-256:', ZIP_SHA256)\n"
    )


def write_deterministic_zip(zip_path: Path, files: dict[str, str]) -> str:
    with zipfile.ZipFile(zip_path, "w") as zf:
        for name, content in sorted(files.items()):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            zf.writestr(info, content.encode("utf-8"))
    with zipfile.ZipFile(zip_path) as zf:
        assert zf.testzip() is None and set(zf.namelist()) == set(files)
    return hashlib.sha256(zip_path.read_bytes()).hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    files = edit_files()
    digest = bundle_digest(files)
    zip_sha = write_deterministic_zip(OUT / "calls40-editfix-submission.zip", files)
    (OUT / "bundle-files").mkdir(exist_ok=True)
    for name, content in files.items():
        path = OUT / "bundle-files" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    pkg_code = package_cell_code(files, digest)
    pkg_nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "cells": [
            dict(
                runner._markdown(
                    "# CPU Packaging Notebook: `calls40-editfix`\n\n"
                    f"Bundle content hash: `{digest[:12]}` · Deterministic ZIP SHA-256: `{zip_sha}`\n\n"
                    "Frozen calls-40 caps (8 min / 40 calls / 80 turns / 240 s) with prompt-only "
                    "repairs for the measured edit-failure and pacing modes. No GPU work."
                ),
                id="pkg-intro",
            ),
            dict(runner._code(pkg_code), id="pkg-code"),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
    }
    (OUT / "calls40-editfix-package.ipynb").write_text(
        json.dumps(pkg_nb, indent=1) + "\n", encoding="utf-8"
    )

    metadata = json.loads(OFFICIAL_METADATA.read_text(encoding="utf-8"))
    metadata.update(
        id="doozyguy/gemma4-calls40-editfix-package-20261130",
        title="Gemma4 Calls40 Editfix Package 20261130",
        code_file="calls40-editfix-package.ipynb",
        is_private=True,
        enable_gpu=False,
        enable_internet=False,
    )
    metadata.pop("id_no", None)
    (OUT / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "base_bundle_sha256": "4d79be90ffd08f594f8ade725995c52a32eac89dcbcedec9a12a7999cea9fc49",
        "bundle_content_sha256": digest,
        "bundle_hash_12": digest[:12],
        "deterministic_zip_sha256": zip_sha,
        "prompt_words": len(files["prompts/system.md"].split()),
        "caps": {"max_time_minutes": 8, "max_tool_calls": 40, "max_turns": 80, "timeout_seconds": 240},
        "package_notebook": "eval/calls40-editfix-20261130/calls40-editfix-package.ipynb",
        "kernel_id": metadata["id"],
    }
    (OUT / "build-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
