"""Run the assistant over a dataset version and save raw responses (grading happens separately).

Responses are cached on disk by (model, prompt hash, task, input), so re-grading, re-running after
a grader change, and PR runs that don't touch the prompt or model cost nothing.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from sup_assistant.assistant import Assistant, prompt_hash
from sup_assistant.helpdesk import Helpdesk
from sup_assistant.schemas import Response, Task
from sup_evals import manifest
from sup_evals.dataset import ExtractCase, RagCase, ToolsCase

CACHE_DIR = Path(".cache/responses")


def cache_key(model: str, prompt_version: str, task: Task, text: str) -> str:
    h = hashlib.sha256(f"{model}\n{prompt_hash(prompt_version, task)}\n{task}\n{text}".encode()).hexdigest()
    return h[:32]


async def run_cases(
    bot: Assistant,
    cases: Sequence[RagCase | ToolsCase | ExtractCase],
    concurrency: int = 4,
    cache_dir: Path | None = CACHE_DIR,
) -> list[dict[str, Any]]:
    sem = asyncio.Semaphore(concurrency)

    async def one(c: RagCase | ToolsCase | ExtractCase) -> dict[str, Any]:
        key = cache_key(bot.llm.name, bot.prompt_version, c.task, c.input)
        path = cache_dir / f"{key}.json" if cache_dir else None
        cached = path is not None and path.exists()
        if path is not None and cached:
            resp = Response.model_validate_json(path.read_text(encoding="utf-8"))
        else:
            async with sem:
                resp = await bot.run(c.task, c.input, Helpdesk() if c.task == "tools" else None)
            if path is not None and resp.error is None:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(resp.model_dump_json(), encoding="utf-8")
        return {"case_id": c.id, "task": c.task, "slice": c.slice, "cached": cached, "response": resp.model_dump()}

    return list(await asyncio.gather(*(one(c) for c in cases)))


def write_run(
    out: Path, version: str, bot: Assistant, rows: list[dict[str, Any]], extra: dict[str, Any] | None = None
) -> Path:
    m = manifest.read(version) or {}
    header = {
        "type": "run",
        "dataset_version": version,
        "dataset_hash": m.get("dataset_hash"),
        "model": bot.llm.name,
        "prompt_version": bot.prompt_version,
        "created_unix": int(time.time()),
        "n": len(rows),
        **(extra or {}),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        f.write(json.dumps(header) + "\n")
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
    return out
