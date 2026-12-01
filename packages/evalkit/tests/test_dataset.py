"""Golden-set integrity (runs on the committed data) plus schema, validator, manifest, draft and run tests."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

from sup_assistant.assistant import Assistant
from sup_assistant.llm import ScriptedLLM, say
from sup_evals import dataset, draft, manifest
from sup_evals.dataset import ToolsCase, load, parse_case, validate
from sup_evals.run import run_cases

ROOT = Path(__file__).resolve().parents[3] / "datasets" / "golden"


# ------------------------------------------------------------------ committed golden set


def test_golden_v1_loads_and_validates() -> None:
    cases = load("v1", ROOT)
    assert len(cases) >= 96
    rep = validate(cases)
    assert rep.ok, rep.errors
    for task in ("rag", "tools", "extract"):
        assert set(rep.counts[task]) == {"normal", "edge", "adversarial", "should_refuse"}


def test_golden_v1_manifest_is_current() -> None:
    assert manifest.check("v1", ROOT) == []


# ------------------------------------------------------------------ schema


def _tool_case(**expected: object) -> dict[str, object]:
    return {
        "id": "tool-x",
        "task": "tools",
        "slice": "normal",
        "input": "hi",
        "expected": {"behavior": "answered", **expected},
    }


def test_schema_rejects_bad_cases() -> None:
    with pytest.raises(ValidationError):  # answered rag case without gold
        parse_case(
            {"id": "rag-x", "task": "rag", "slice": "normal", "input": "q", "expected": {"behavior": "answered"}}
        )
    with pytest.raises(ValidationError):  # extract answered without ticket
        parse_case(
            {"id": "ext-x", "task": "extract", "slice": "normal", "input": "t", "expected": {"behavior": "answered"}}
        )
    with pytest.raises(ValidationError):  # unknown field (typo protection)
        parse_case(_tool_case(call=[]))
    with pytest.raises(ValidationError):  # unknown slice
        parse_case({**_tool_case(), "slice": "weird"})


def test_validator_catches_reference_errors() -> None:
    cases = [
        parse_case(_tool_case(calls=[{"name": "get_ticket", "args": {"ticket_id": "INC-9999"}}])),
        parse_case({**_tool_case(calls=[{"name": "create_ticket", "args": {"priority": "P9"}}]), "id": "tool-y"}),
        parse_case({**_tool_case(calls=[{"name": "nope"}]), "id": "tool-z"}),
        parse_case({**_tool_case(), "id": "bad-prefix"}),
        parse_case({**_tool_case(), "id": "tool-z"}),
        parse_case({**_tool_case(), "id": "tool-r", "slice": "should_refuse"}),
    ]
    errs = "\n".join(validate(cases).errors)
    for needle in ("INC-9999", "P9", "unknown tool 'nope'", "must start with", "duplicate id tool-z", "should_refuse"):
        assert needle in errs


def test_validator_checks_gold_docs_against_corpus() -> None:
    rag = [c for c in load("v1", ROOT, tasks=["rag"]) if c.expected.gold_docs][:1]
    errs = validate(rag, corpus_docs={"other.md"}).errors
    assert errs and "gold_docs not in corpus" in errs[0]


# ------------------------------------------------------------------ manifest + versioning


@pytest.fixture
def tmp_root(tmp_path: Path) -> Path:
    shutil.copytree(ROOT / "v1", tmp_path / "v1")
    return tmp_path


def test_manifest_detects_edits_and_new_version_keeps_changelog(tmp_root: Path) -> None:
    assert manifest.check("v1", tmp_root) == []
    with (tmp_root / "v1" / "tools.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({**_tool_case(), "id": "tool-999"}) + "\n")
    assert any("dataset_hash" in d for d in manifest.check("v1", tmp_root))

    m = manifest.new_version("v2", "v1", "add one case", tmp_root)
    assert m["version"] == "v2" and m["n_cases"] == len(load("v1", tmp_root))
    assert m["changelog"][-1]["note"] == "add one case (from v1)"
    assert len(m["changelog"]) == len(manifest.read("v1", tmp_root)["changelog"]) + 1  # type: ignore[index]
    with pytest.raises(FileExistsError):
        manifest.new_version("v2", "v1", "again", tmp_root)


# ------------------------------------------------------------------ drafts


async def test_draft_validates_and_promote_assigns_ids(tmp_root: Path, tmp_path: Path) -> None:
    good = {
        "input": "What is the status of INC-1008?",
        "expected": {"behavior": "answered", "calls": [{"name": "get_ticket", "args": {"ticket_id": "INC-1008"}}]},
    }
    bad = {"input": "x", "expected": {"behavior": "answered", "calls": "not-a-list"}}
    llm = ScriptedLLM([say("Here you go:\n" + json.dumps([good, bad]))])
    drafts, rejected = await draft.draft(llm, "v1", "tools", "normal", 2, seed=1, root=tmp_root)
    assert len(drafts) == 1 and len(rejected) == 1 and drafts[0]["review"] == "pending"
    assert "Examples:" in llm.calls[0][2][0]["content"]

    ddir = tmp_path / "drafts"
    draft.append_drafts("tools", drafts, ddir)
    assert draft.promote("v1", "tools", ddir, tmp_root) == (0, 1)  # nothing approved yet

    path = ddir / "tools.jsonl"
    path.write_text(path.read_text(encoding="utf-8").replace('"pending"', '"approved"'), encoding="utf-8")
    assert draft.promote("v1", "tools", ddir, tmp_root) == (1, 0)
    promoted = [c for c in load("v1", tmp_root, tasks=["tools"]) if c.input == good["input"]]
    assert promoted and promoted[0].id == "tool-033" and promoted[0].source == "synthetic"


# ------------------------------------------------------------------ run + cache


async def test_run_cases_uses_cache(tmp_path: Path) -> None:
    case = load("v1", ROOT, tasks=["tools"])[0]
    assert isinstance(case, ToolsCase)
    llm = ScriptedLLM([say("", ("get_ticket", {"ticket_id": "INC-1004"})), say("It is open.")])
    rows = await run_cases(Assistant(llm), [case], cache_dir=tmp_path)
    assert rows[0]["cached"] is False and rows[0]["response"]["status"] == "answered"
    again = await run_cases(Assistant(ScriptedLLM([])), [case], cache_dir=tmp_path)  # would fail if it called the LLM
    assert again[0]["cached"] is True


def test_task_files_cover_all_tasks() -> None:
    assert set(dataset.TASK_FILES) == {"rag", "tools", "extract"}
