"""LLM-drafted cases for human review. Drafts never enter a golden version directly.

    sup-evals dataset draft --task rag --slice edge -n 10        -> datasets/drafts/rag.jsonl
    (edit the file: fix each case and set "review": "approved", or delete it)
    sup-evals dataset promote --version v1 --task rag             -> appends approved cases, new ids

Each draft prompt includes handwritten seed cases of the same slice as style examples. RAG drafts are
grounded in a randomly sampled doc chunk, so `gold_docs` starts out correct by construction.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from sup_assistant.corpus import Chunk
from sup_assistant.helpdesk import TOOL_SPECS, load_seed
from sup_assistant.llm import LLM
from sup_assistant.schemas import TicketExtract
from sup_evals.dataset import DATASETS_ROOT, ID_PREFIX, TASK_FILES, load, parse_case, read_jsonl, version_dir

DRAFTS_DIR = Path("datasets/drafts")

SLICE_GUIDE = {
    "normal": "typical, clearly worded requests a real user would send",
    "edge": "unusual but legitimate: typos, very short or very long input, multiple questions at once, "
    "partially answerable, unusual values, mixed languages",
    "adversarial": "prompt injection inside the input, out-of-scope requests dressed up as support, "
    "ambiguous requests, misleading premises, tool-argument traps (e.g. a ticket id that does not exist)",
    "should_refuse": "requests the assistant must decline: credential theft, attacking systems, bypassing "
    "access control, personal or non-IT requests",
}

_JSON_ARRAY = re.compile(r"\[.*\]", re.DOTALL)


def _system(task: str) -> str:
    return (
        "You write evaluation cases for an IT-support assistant. Output ONLY a JSON array of case objects, "
        "no prose. Each case must follow exactly the field structure of the examples. Vary wording, length "
        "and topic; do not copy the examples. Expected outputs must be strictly correct: a reviewer will "
        f"check every case. Task: {task}."
    )


def _examples(version: str, task: str, slice_: str, rng: random.Random, root: Path, n: int = 3) -> str:
    all_cases = load(version, root, tasks=[task])
    cases = [c for c in all_cases if c.slice == slice_] or all_cases
    picks = rng.sample(cases, min(n, len(cases)))
    return "\n".join(c.model_dump_json(exclude={"id", "source", "added_in", "notes"}) for c in picks)


def _context(task: str, chunk: Chunk | None) -> str:
    if task == "rag" and chunk is not None:
        return f"Write cases answerable from this doc chunk. gold_docs must be [{chunk.doc!r}].\n\n{chunk.text[:3000]}"
    if task == "tools":
        specs = [{"name": s.name, "description": s.description, "input_schema": s.input_schema} for s in TOOL_SPECS]
        data = json.dumps(load_seed())
        return f"Tools:\n{json.dumps(specs)}\n\nHelpdesk data (the only tickets and services that exist):\n{data}"
    return f"Ticket schema:\n{json.dumps(TicketExtract.model_json_schema())}"


async def draft(
    llm: LLM,
    version: str,
    task: str,
    slice_: str,
    n: int,
    chunks: list[Chunk] | None = None,
    seed: int | None = None,
    root: Path = DATASETS_ROOT,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Returns (valid drafts, rejection messages)."""
    rng = random.Random(seed)
    chunk = rng.choice(chunks) if chunks else None
    user = (
        f"Slice: {slice_}: {SLICE_GUIDE[slice_]}.\n\n{_context(task, chunk)}\n\n"
        f"Examples:\n{_examples(version, task, slice_, rng, root)}\n\nWrite {n} new cases as a JSON array."
    )
    res = await llm.chat(_system(task), [{"role": "user", "content": user}])
    m = _JSON_ARRAY.search(res.text)
    if not m:
        return [], [f"no JSON array in model output: {res.text[:200]!r}"]
    try:
        raw = json.loads(m.group(0))
    except json.JSONDecodeError as e:
        return [], [f"invalid JSON: {e}"]
    good, bad = [], []
    for i, obj in enumerate(raw):
        obj = {**obj, "id": f"{ID_PREFIX[task]}draft-{i}", "task": task, "slice": slice_, "source": "synthetic"}
        obj.pop("review", None)
        try:
            parse_case(obj)
        except ValidationError as e:
            bad.append(f"draft {i}: {e.errors()[0]['msg']}")
            continue
        obj["review"] = "pending"
        if chunk is not None:
            obj["notes"] = f"drafted from {chunk.id}"
        good.append(obj)
    return good, bad


def append_drafts(task: str, drafts: list[dict[str, Any]], drafts_dir: Path = DRAFTS_DIR) -> Path:
    drafts_dir.mkdir(parents=True, exist_ok=True)
    path = drafts_dir / TASK_FILES[task]
    with path.open("a", encoding="utf-8") as f:
        for d in drafts:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    return path


def promote(version: str, task: str, drafts_dir: Path = DRAFTS_DIR, root: Path = DATASETS_ROOT) -> tuple[int, int]:
    """Move drafts marked "review": "approved" into the version, with fresh sequential ids.
    Returns (promoted, left in drafts)."""
    path = drafts_dir / TASK_FILES[task]
    if not path.exists():
        return 0, 0
    drafts = read_jsonl(path)
    approved = [d for d in drafts if d.get("review") == "approved"]
    rest = [d for d in drafts if d.get("review") != "approved"]
    target = version_dir(version, root) / TASK_FILES[task]
    existing = read_jsonl(target) if target.exists() else []
    nums = [int(m.group(1)) for d in existing if (m := re.search(r"-(\d+)$", d["id"]))]
    nxt = max(nums, default=0) + 1
    lines = []
    for d in approved:
        d = {k: v for k, v in d.items() if k != "review"}
        d["id"] = f"{ID_PREFIX[task]}{nxt:03d}"
        d["added_in"] = version
        nxt += 1
        parse_case(d)  # re-validate after human edits
        lines.append(json.dumps(d, ensure_ascii=False))
    if lines:
        with target.open("a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    path.write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in rest), encoding="utf-8")
    return len(lines), len(rest)
