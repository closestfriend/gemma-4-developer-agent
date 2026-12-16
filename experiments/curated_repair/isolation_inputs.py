"""Allowlisted phase-one records and fail-closed snapshot inventory."""
from __future__ import annotations

import hashlib
import re
import tarfile
from pathlib import Path, PurePosixPath


def agent_task(row: dict) -> dict:
    fields = ("instance_id", "repo", "base_commit", "problem_statement")
    for field in fields:
        if not isinstance(row.get(field), str) or not row[field].strip():
            raise ValueError(f"missing or invalid {field}")
    hints = row.get("hints_text", "")
    if not isinstance(hints, str):
        raise ValueError("hints_text must be a string")
    return {**{field: row[field] for field in fields}, "hints_text": hints}


def archive_inventory(path: Path) -> dict[str, str]:
    files, seen = {}, set()
    with tarfile.open(path, "r:gz") as archive:
        for entry in archive:
            name = entry.name
            if (name.startswith("/") or "\\" in name or re.match(r"^[A-Za-z]:", name)
                    or ".." in PurePosixPath(name).parts):
                raise ValueError(f"unsafe archive path: {name!r}")
            normalized = str(PurePosixPath(name))
            if normalized == "." and entry.isdir():
                continue
            if normalized in seen:
                raise ValueError(f"duplicate archive path: {name!r}")
            seen.add(normalized)
            if entry.isdir():
                continue
            if not entry.isfile() or normalized == ".":
                raise ValueError(f"non-regular archive member: {name!r}")
            stream = archive.extractfile(entry)
            if stream is None:
                raise ValueError(f"unreadable archive member: {name!r}")
            digest = hashlib.sha256()
            with stream:
                for chunk in iter(lambda: stream.read(65536), b""):
                    digest.update(chunk)
            files[normalized] = digest.hexdigest()
    if not files:
        raise ValueError("archive contains no regular files")
    return dict(sorted(files.items()))
