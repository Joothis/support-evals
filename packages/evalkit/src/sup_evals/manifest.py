"""Dataset versioning: MANIFEST.json with content hashes, counts and a changelog.

Every result file records `dataset_version` and `dataset_hash`, so a score can always be traced to
the exact cases it was computed on. CI runs `manifest --check`: editing a case without regenerating
the manifest fails the build, so nobody can change a frozen version without it being visible.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from sup_evals.dataset import DATASETS_ROOT, TASK_FILES, load, version_dir

MANIFEST = "MANIFEST.json"


def _sha(path: Path) -> str:
    # Normalise line endings so the hash is the same on Windows and Linux checkouts.
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def build(version: str, root: Path = DATASETS_ROOT) -> dict[str, Any]:
    vdir = version_dir(version, root)
    cases = load(version, root)
    files = {name: _sha(vdir / name) for name in sorted(TASK_FILES.values()) if (vdir / name).exists()}
    dataset_hash = hashlib.sha256("".join(f"{k}:{v}\n" for k, v in files.items()).encode()).hexdigest()
    existing = read(version, root)
    return {
        "version": version,
        "dataset_hash": dataset_hash[:16],
        "n_cases": len(cases),
        "files": files,
        "by_task_slice": {t: dict(sorted(Counter(c.slice for c in cases if c.task == t).items())) for t in TASK_FILES},
        "by_source": dict(sorted(Counter(c.source for c in cases).items())),
        "changelog": existing.get("changelog", []) if existing else [],
    }


def read(version: str, root: Path = DATASETS_ROOT) -> dict[str, Any] | None:
    path = version_dir(version, root) / MANIFEST
    return dict(json.loads(path.read_text(encoding="utf-8"))) if path.exists() else None


def write(version: str, root: Path = DATASETS_ROOT, note: str | None = None) -> dict[str, Any]:
    m = build(version, root)
    if note:
        m["changelog"].append({"dataset_hash": m["dataset_hash"], "n_cases": m["n_cases"], "note": note})
    (version_dir(version, root) / MANIFEST).write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
    return m


def check(version: str, root: Path = DATASETS_ROOT) -> list[str]:
    """Differences between the committed manifest and the files on disk (empty = current)."""
    current, built = read(version, root), build(version, root)
    if current is None:
        return [f"{version}: no {MANIFEST}; run `sup-evals dataset manifest --version {version}`"]
    return [
        f"{version}: {key} changed ({current.get(key)!r} -> {built[key]!r})"
        for key in ("dataset_hash", "n_cases", "files", "by_task_slice", "by_source")
        if current.get(key) != built[key]
    ]


def new_version(new: str, base: str, note: str, root: Path = DATASETS_ROOT) -> dict[str, Any]:
    src, dst = version_dir(base, root), version_dir(new, root)
    if dst.exists():
        raise FileExistsError(f"{dst} already exists")
    shutil.copytree(src, dst)
    (dst / MANIFEST).unlink(missing_ok=True)
    m = build(new, root)
    m["changelog"] = [*(read(base, root) or {}).get("changelog", [])]
    (dst / MANIFEST).write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
    return write(new, root, note=f"{note} (from {base})")
