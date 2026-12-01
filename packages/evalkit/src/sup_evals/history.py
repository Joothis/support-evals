"""Score history: a compact summary per graded run, committed under results/history/, read by the
dashboard to plot trends across dataset versions, prompt versions, models and commits."""

from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any

HISTORY_DIR = Path("results/history")


def _git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "nogit"


def add(
    graded: dict[str, Any], label: str = "", history_dir: Path = HISTORY_DIR, gate_passed: bool | None = None
) -> Path:
    h = graded["header"]
    entry = {
        "created_unix": int(time.time()),
        "git_sha": _git_sha(),
        "label": label,
        "dataset_version": h.get("dataset_version"),
        "dataset_hash": h.get("dataset_hash"),
        "model": h.get("model"),
        "prompt_version": h.get("prompt_version"),
        "judges": h.get("judges", {}),
        "gate_passed": gate_passed,
        "metrics": graded["summary"]["metrics"],
        "ops": graded["summary"]["ops"],
    }
    history_dir.mkdir(parents=True, exist_ok=True)
    tag = re.sub(r"[^A-Za-z0-9.-]+", "-", label or h.get("prompt_version") or "run").strip("-")
    path = history_dir / f"{entry['created_unix']}-{entry['git_sha']}-{tag}.json"
    path.write_text(json.dumps(entry, indent=1), encoding="utf-8")
    return path


def load_all(history_dir: Path = HISTORY_DIR) -> list[dict[str, Any]]:
    return sorted(
        (json.loads(p.read_text(encoding="utf-8")) for p in history_dir.glob("*.json")),
        key=lambda e: e["created_unix"],
    )
