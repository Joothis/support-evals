"""Calibration, the production feedback loop (store -> queue -> approve -> new version) and the chat app."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from sup_assistant import app as app_module
from sup_assistant.assistant import Assistant
from sup_assistant.feedback_store import FeedbackStore
from sup_assistant.llm import ScriptedLLM, say
from sup_evals import calibration, feedback, manifest
from sup_evals.dataset import load
from sup_evals.judge import Judge, Rubric

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / "datasets" / "golden"


# ------------------------------------------------------------------ calibration


def _items() -> list[dict]:
    return [
        {
            "item_id": f"c{i:03d}",
            "rubric": "faithfulness",
            "question": f"q{i}",
            "answer": f"a{i}",
            "context": ["ctx"],
            "case_id": f"rag-{i:03d}",
            "task": "rag",
            "slice": "normal",
            "friend": i < 3,
        }
        for i in range(6)
    ]


def test_labels_and_agreement_report(tmp_path: Path) -> None:
    me = [4, 3, 2, 1, 4, 3, 2, 4]
    friend = [4, 3, 2, 2, 4, 3, 1, 4]
    judge = [4, 4, 3, 1, 4, 4, 3, 4]
    for name, scores in (("labels/me", me), ("labels/friend", friend), ("judge-v2", judge)):
        for i, s in enumerate(scores):
            calibration.append_label(tmp_path / f"{name}.csv", f"c{i:03d}", s)
    md, data = calibration.report(tmp_path)
    assert "me vs friend" in data["agreement"] and "judge-v2 vs me" in data["agreement"]
    assert data["agreement"]["me vs friend"]["agreement_pass_fail"] == 1.0
    assert "κ quadratic" in md


async def test_verbosity_and_consistency(tmp_path: Path) -> None:
    # A judge that gives +1 for padded answers: verbosity bias shows up as mean delta +1.
    script = []
    for _ in range(3):
        script += [{"reasoning": "", "score": 2}, {"reasoning": "", "score": 3}]
    j = {"faithfulness": Judge(ScriptedLLM(script), Rubric("faithfulness", "vt", "t"), cache_dir=None)}
    v = await calibration.verbosity_bias(_items()[:3], j)
    assert v["mean_delta"] == 1.0 and v["share_up"] == 1.0
    sc_llm = ScriptedLLM([{"reasoning": "", "score": s} for s in (3, 3, 3, 2, 3, 4)])
    sc = await calibration.self_consistency(
        _items()[:2], {"faithfulness": Judge(sc_llm, Rubric("faithfulness", "vt", "t"), cache_dir=None)}
    )
    assert sc["share_inconsistent"] == 0.5 and sc["share_pass_fail_flips"] == 0.5


def test_sample_items_covers_all_tasks() -> None:
    cases = {c.id: c for c in load("v1", ROOT)}
    graded = {"cases": [{"case_id": cid, "task": c.task, "slice": c.slice} for cid, c in cases.items()]}
    rows = {cid: {"response": {"status": "answered", "output": "x", "retrieved_context": ["ctx"]}} for cid in cases}
    items = calibration.sample_items(graded, rows, cases, n=40, friend_n=10)
    assert len(items) == 40 and sum(i["friend"] for i in items) == 10
    assert {i["rubric"] for i in items} == {"faithfulness", "helpfulness"}
    assert all(i["task"] in ("rag", "tools") for i in items)


def test_pairs_fallback_truncates() -> None:
    items = [{**_items()[0], "answer": "First para.\n\nSecond para."}]
    [p] = calibration.pairs_from_items(items)
    assert p["x"].startswith("First") and p["y"] == "First para."


# ------------------------------------------------------------------ feedback loop


def test_store_pull_approve_promote(tmp_path: Path) -> None:
    root = tmp_path / "golden"
    shutil.copytree(ROOT / "v1", root / "v1")
    store = FeedbackStore(tmp_path / "fb.db")
    rid = store.add_request(
        "tools",
        "is billing-api ok?",
        {"status": "answered", "output": "it is down", "model": "m", "prompt_version": "v2"},
        "t1",
        "s1",
    )
    good = store.add_request("rag", "q", {"status": "answered", "output": "fine"})
    store.add_feedback(rid, "down", "billing-api is operational, answer is wrong")
    store.add_feedback(good, "up")
    with pytest.raises(KeyError):
        store.add_feedback("nope", "down")

    review = tmp_path / "review"
    assert feedback.pull(store, review) == 1
    assert feedback.pull(store, review) == 0  # already queued
    [item] = feedback.pending(review)
    assert item["user_comment"].startswith("billing-api")

    with pytest.raises(ValidationError):  # invalid expectation is rejected at review time
        feedback.approve(
            item,
            "normal",
            {"behavior": "answered", "calls": [{"name": "nope_tool"}], "bogus": 1},
            [],
            review_dir=review,
        )
    feedback.approve(
        item,
        "normal",
        {
            "behavior": "answered",
            "calls": [{"name": "get_service_status", "args": {"service": "billing-api"}}],
            "answer_contains": ["operational"],
        },
        ["hallucinated-status"],
        review_dir=review,
    )
    assert feedback.pending(review) == []

    m = feedback.promote("v2", "v1", review, root)
    assert m["n_cases"] == len(load("v1", root)) + 1 and m["by_source"]["production"] == 1
    new = [c for c in load("v2", root) if c.source == "production"]
    assert new[0].id == "tool-033" and new[0].added_in == "v2" and "production" in new[0].tags
    assert manifest.check("v2", root) == []
    assert "production cases" in m["changelog"][-1]["note"]


# ------------------------------------------------------------------ chat app


def test_chat_and_feedback_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SUP_FEEDBACK_DB", str(tmp_path / "fb.db"))
    monkeypatch.setenv("SUP_CORPUS", str(tmp_path / "missing"))
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    monkeypatch.delenv("PHOENIX_URL", raising=False)
    with TestClient(app_module.app) as client:
        app_module.STATE["bot"] = Assistant(
            ScriptedLLM([say("", ("get_ticket", {"ticket_id": "INC-1004"})), say("INC-1004 is open.")])
        )
        r = client.post("/chat", json={"message": "status of INC-1004?"}).json()
        assert r["task"] == "tools" and r["status"] == "answered" and r["answer"] == "INC-1004 is open."
        f = client.post("/feedback", json={"request_id": r["request_id"], "rating": "down", "comment": "x"})
        assert f.status_code == 200 and f.json()["phoenix_annotated"] is False
        assert client.post("/feedback", json={"request_id": "zzz", "rating": "down"}).status_code == 404
        assert client.post("/chat", json={"message": "how do I add CORS?", "task": "rag"}).status_code == 503
        assert len(app_module.STATE["store"].unqueued_flags()) == 1
