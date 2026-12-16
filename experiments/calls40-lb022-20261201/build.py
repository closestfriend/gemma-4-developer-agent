#!/usr/bin/env python3
"""Build the `calls40-lb022` submission: our frozen 0.20 calls-40 bundle plus the
three changes from the public 0.22 notebook
`bliverrigpdoge/lb-0-22-3-tweaks-40-tool-calls-no-training`.

That notebook is byte-identical to our bundle in agent.yaml, configs/sampling.yaml
and eval_config.yaml. Only prompts/system.md differs. Its author lists three changes:

1. 40 tool calls instead of 28 (our eval_config already enforces 40; the prompt text
   still said 28, so the budget paragraph is corrected to match the harness).
2. Fast exit: after submit_patch reply with the single word "Done" rather than a
   summary, and submit at once when a tool reply says the call budget is exhausted.
3. Issue pinning: append the verbatim task statement to the end of the system prompt
   so it survives history compaction.

Nothing else changes. No new rules, no edit-recovery paragraph, no parallel-
implementation rule -- the opposite of calls40-editfix, which scored 0.18.

Caps are unchanged: 8 min / 40 calls / 80 turns / 240 s.
Output is a deterministic submission.zip and a CPU packaging notebook.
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
OUT = ROOT / "eval/calls40-lb022-20261201"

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

    # 1. Fast exit: one word, and submit immediately on an exhausted budget.
    p = replace_once(
        p,
        "  3. Output a short summary of the fix to end the session.",
        '  3. Then reply with the single word Done.',
    )
    p = replace_once(
        p,
        "- After your edit: one compile check or one targeted test, a correction if needed, then `submit_patch`. Do not start new exploration after your 20th tool call.",
        "- After your edit: one compile check or one targeted test, a correction if needed, then `submit_patch`. Do not start new exploration after your 20th tool call.\n"
        "- If a tool reply says the call budget is exhausted, call submit_patch at once; no other tool will run.",
    )

    # 2. Budget text corrected from 28 to 40 to match eval_config.yaml.
    p = replace_once(
        p,
        "## Budget: 28 tool calls, 8 minutes\n"
        "- You have at most 28 tool calls and 8 minutes for this task.",
        "## Budget: 40 tool calls, 8 minutes\n"
        "- You have at most 40 tool calls and 8 minutes for this task.",
    )

    # 3. Issue pinning: the verbatim task statement at the end of the prompt.
    assert p.endswith("is an anti-pattern.\n"), "unexpected prompt tail"
    p = p + "## The task statement, verbatim\n{problem_description}\n{hints?}\n"

    files["prompts/system.md"] = p
    return files


def package_cell_code(files: dict[str, str], expected_digest: str) -> str:
    payload = json.dumps(files, sort_keys=True)
    return (
        "import hashlib, json, zipfile\n"
        "from pathlib import Path\n\n"
        f"FILES = json.loads({payload!r})\n"
        f"EXPECTED_BUNDLE_SHA256 = {expected_digest!r}\n"
        "assert '{problem_description}' in FILES['prompts/system.md']\n"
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
    zip_sha = write_deterministic_zip(OUT / "calls40-lb022-submission.zip", files)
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
                    "# CPU Packaging Notebook: `calls40-lb022`\n\n"
                    f"Bundle content hash: `{digest[:12]}` · Deterministic ZIP SHA-256: `{zip_sha}`\n\n"
                    "Our frozen 0.20 calls-40 bundle plus the three changes from the public 0.22 "
                    "notebook `bliverrigpdoge/lb-0-22-3-tweaks-40-tool-calls-no-training`: budget "
                    "text 28→40, fast exit (one-word reply, submit on exhausted budget), and the "
                    "verbatim task statement pinned at the end of the prompt. No GPU work."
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
    (OUT / "calls40-lb022-package.ipynb").write_text(
        json.dumps(pkg_nb, indent=1) + "\n", encoding="utf-8"
    )

    metadata = json.loads(OFFICIAL_METADATA.read_text(encoding="utf-8"))
    metadata.update(
        id="doozyguy/gemma4-calls40-lb022-package-20261201",
        title="Gemma4 Calls40 Lb022 Package 20261201",
        code_file="calls40-lb022-package.ipynb",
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
        "package_notebook": "eval/calls40-lb022-20261201/calls40-lb022-package.ipynb",
        "kernel_id": metadata["id"],
        "source_notebook": "bliverrigpdoge/lb-0-22-3-tweaks-40-tool-calls-no-training",
        "changes": [
            "budget text 28 -> 40 calls (eval_config already enforced 40)",
            "fast exit: reply with the single word Done; submit at once on exhausted budget",
            "issue pinning: verbatim {problem_description} and {hints?} at the end of the prompt",
        ],
    }
    (OUT / "build-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()