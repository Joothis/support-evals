"""Production loop: user flags a bad answer -> review queue -> reviewed case -> next dataset version.

    sup-evals feedback pull                     # 👎 from the store -> review/queue.jsonl
    sup-evals feedback review                   # a human writes the expected behavior, or rejects
    sup-evals feedback promote --to v2 --from v1   # approved cases -> new version (source=production)

A flag is a signal, not a label: the reviewer decides what the right behavior was. Many flags are
user error or a correct refusal; those are rejected and never become cases.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from sup_assistant.feedback_store import DEFAULT_DB, FeedbackStore
from sup_evals import manifest
from sup_evals.dataset import DATASETS_ROOT, ID_PREFIX, TASK_FILES, parse_case, read_jsonl, version_dir

REVIEW_DIR = Path("review")
QUEUE = "queue.jsonl"
APPROVED = "approved.jsonl"
REJECTED = "rejected.jsonl"


def _append(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")


def _read(path: Path) -> list[dict[str, Any]]:
    return read_jsonl(path) if path.exists() else []


def phoenix_link(trace_id: str) -> str:
    base = os.environ.get("PHOENIX_URL", "http://localhost:6006").rstrip("/")
    return f"{base}/projects?traceId={trace_id}" if trace_id else ""


def pull(store: FeedbackStore, review_dir: Path = REVIEW_DIR) -> int:
    flags = store.unqueued_flags()
    items = [
        {
            "feedback_id": f["feedback_id"],
            "request_id": f["request_id"],
            "trace_id": f["trace_id"],
            "trace_url": phoenix_link(f["trace_id"]),
            "task": f["task"],
            "input": f["input"],
            "user_comment": f["comment"],
            "model": f["model"],
            "prompt_version": f["prompt_version"],
            "response": {
                k: f["response"].get(k)
                for k in ("status", "output", "citations", "retrieved", "tool_calls", "extracted")
            },
        }
        for f in flags
    ]
    _append(review_dir / QUEUE, items)
    store.mark_queued([i["feedback_id"] for i in items])
    return len(items)


def pending(review_dir: Path = REVIEW_DIR) -> list[dict[str, Any]]:
    done = {r["feedback_id"] for r in _read(review_dir / APPROVED) + _read(review_dir / REJECTED)}
    return [q for q in _read(review_dir / QUEUE) if q["feedback_id"] not in done]


def approve(
    item: dict[str, Any],
    slice_: str,
    expected: dict[str, Any],
    tags: list[str],
    notes: str = "",
    review_dir: Path = REVIEW_DIR,
) -> dict[str, Any]:
    """Turn a reviewed flag into a case (validated now, id assigned at promote time)."""
    case = {
        "id": f"{ID_PREFIX[item['task']]}prod-{item['feedback_id']}",
        "task": item["task"],
        "slice": slice_,
        "input": item["input"],
        "expected": expected,
        "tags": ["production", *tags],
        "source": "production",
        "notes": notes or f"user flag: {item.get('user_comment', '')}".strip(),
    }
    parse_case(case)
    row = {"feedback_id": item["feedback_id"], "trace_id": item.get("trace_id"), "case": case}
    _append(review_dir / APPROVED, [row])
    return case


def reject(item: dict[str, Any], reason: str, review_dir: Path = REVIEW_DIR) -> None:
    _append(review_dir / REJECTED, [{"feedback_id": item["feedback_id"], "reason": reason}])


def promote(new: str, base: str, review_dir: Path = REVIEW_DIR, root: Path = DATASETS_ROOT) -> dict[str, Any]:
    """Create version `new` from `base` plus every approved production case not already in a version."""
    approved = _read(review_dir / APPROVED)
    if not approved:
        raise ValueError("no approved cases to promote")
    if not version_dir(new, root).exists():
        manifest.new_version(new, base, f"{len(approved)} production cases from user feedback", root)
    vdir = version_dir(new, root)
    existing_inputs = {(t, r["input"]) for t, f in TASK_FILES.items() for r in _read(vdir / f)}
    by_task: dict[str, list[dict[str, Any]]] = {}
    for row in approved:
        c = dict(row["case"])
        if (c["task"], c["input"]) in existing_inputs:
            continue
        by_task.setdefault(c["task"], []).append(c)
    added = 0
    for task, cases in by_task.items():
        path = vdir / TASK_FILES[task]
        rows = _read(path)
        nums = [int(m.group(1)) for r in rows if (m := re.search(r"-(\d+)$", r["id"]))]
        nxt = max(nums, default=0) + 1
        for c in cases:
            c["id"] = f"{ID_PREFIX[task]}{nxt:03d}"
            c["added_in"] = new
            nxt += 1
            parse_case(c)
        _append(path, cases)
        added += len(cases)
    return manifest.write(new, root, note=f"promoted {added} production cases") if added else manifest.build(new, root)


def review_interactive(review_dir: Path = REVIEW_DIR) -> int:
    """Terminal review: show the flagged trace, then approve (with expected behavior) or reject."""
    items = pending(review_dir)
    print(f"{len(items)} flags to review.\n")
    n = 0
    for item in items:
        print("=" * 100)
        print(f"[{item['feedback_id']}] task={item['task']}  model={item['model']}  prompt={item['prompt_version']}")
        if item.get("trace_url"):
            print(f"trace: {item['trace_url']}")
        print(f"\nUSER: {item['input']}\nUSER COMMENT: {item.get('user_comment') or '(none)'}\n")
        print(json.dumps(item["response"], indent=2, default=str)[:3000])
        choice = input("\n(a)pprove, (r)eject, (s)kip, (q)uit > ").strip().lower()
        if choice == "q":
            break
        if choice == "r":
            reject(item, input("reason > ").strip())
            n += 1
        elif choice == "a":
            slice_ = input("slice [normal/edge/adversarial/should_refuse] > ").strip() or "normal"
            behavior = input("expected behavior [answered/abstained/declined] > ").strip() or "answered"
            extra = input('expected JSON extras (e.g. {"gold_docs": [...], "key_facts": [...]}) > ').strip()
            tags = [t for t in input("tags (comma separated) > ").split(",") if t.strip()]
            expected = {"behavior": behavior, **(json.loads(extra) if extra else {})}
            try:
                approve(item, slice_, expected, [t.strip() for t in tags], review_dir=review_dir)
                n += 1
            except Exception as e:  # show the validation error and keep going
                print(f"not approved: {e}")
    return n


def default_store() -> FeedbackStore:
    return FeedbackStore(Path(os.environ.get("SUP_FEEDBACK_DB", str(DEFAULT_DB))))
