"""Offline tests for the system under test: corpus splitting, retrieval, helpdesk tools, router and
the three task handlers (driven by ScriptedLLM, no network)."""

from __future__ import annotations

from pathlib import Path

import pytest

from sup_assistant.assistant import Assistant, load_prompt, prompt_hash
from sup_assistant.corpus import Chunk, load_chunks, slugify, split_markdown
from sup_assistant.helpdesk import Helpdesk, ToolError
from sup_assistant.llm import LLMUnavailable, ScriptedLLM, say
from sup_assistant.retrieval import BM25Retriever
from sup_assistant.router import route
from sup_assistant.schemas import Status

DOC = """# Query Parameters

Intro text.

## Optional parameters

Set a default of `None`.

```python
# not a heading
def f(q: str | None = None): ...
```

## Optional parameters

Duplicate heading.
"""


# ------------------------------------------------------------------ corpus


def test_split_markdown_headings_fences_and_duplicate_slugs() -> None:
    chunks = split_markdown("tutorial/query-params.md", DOC)
    assert [c.id for c in chunks] == [
        "tutorial/query-params.md#query-parameters",
        "tutorial/query-params.md#optional-parameters",
        "tutorial/query-params.md#optional-parameters-2",
    ]
    assert "# not a heading" in chunks[1].text


def test_slugify() -> None:
    assert slugify("Path Parameters with `int`") == "path-parameters-with-int"
    assert slugify("") == "section"


def test_load_chunks_inlines_includes(tmp_path: Path) -> None:
    docs = tmp_path / "docs" / "en" / "docs" / "tutorial"
    docs.mkdir(parents=True)
    src = tmp_path / "docs_src"
    src.mkdir()
    (src / "ex.py").write_text("app = FastAPI()\n", encoding="utf-8")
    (docs / "a.md").write_text("# A\n\n{* ../../docs_src/ex.py hl[1] *}\n", encoding="utf-8")
    [chunk] = load_chunks(tmp_path)
    assert chunk.doc == "tutorial/a.md"
    assert "app = FastAPI()" in chunk.text


# ------------------------------------------------------------------ retrieval


def _chunks() -> list[Chunk]:
    return [
        Chunk("tutorial/cors.md#cors", "tutorial/cors.md", "CORS", "Use CORSMiddleware and allow_origins."),
        Chunk("tutorial/body.md#body", "tutorial/body.md", "Request Body", "Declare a Pydantic BaseModel."),
        Chunk("tutorial/testing.md#t", "tutorial/testing.md", "Testing", "Use TestClient with pytest."),
    ]


def test_bm25_ranks_the_relevant_chunk_first() -> None:
    r = BM25Retriever(_chunks())
    assert r.search("how do I enable CORS origins", k=2)[0].id == "tutorial/cors.md#cors"
    assert r.search("pydantic model request body")[0].chunk.doc == "tutorial/body.md"
    assert r.search("zzz unrelated") == []


# ------------------------------------------------------------------ helpdesk


def test_helpdesk_tools_and_isolation() -> None:
    hd = Helpdesk()
    assert hd.get_ticket("inc-1004")["priority"] == "P1"
    assert any(t["id"] == "INC-1009" for t in hd.search_tickets("password reset")["results"])
    assert hd.get_service_status("auth-service")["status"] == "degraded"
    created = hd.create_ticket("x", "P3", "frontend")
    assert created["id"] == "INC-2001"
    assert hd.get_ticket("INC-2001")["status"] == "open"
    with pytest.raises(ToolError):  # a fresh helpdesk starts from the seed again
        Helpdesk().get_ticket("INC-2001")
    with pytest.raises(ToolError, match="not found"):
        hd.get_ticket("INC-1099")
    with pytest.raises(ToolError, match="known services"):
        hd.get_service_status("payments")
    with pytest.raises(ToolError, match="bad arguments"):
        hd.call("get_ticket", {"id": "INC-1004"})


def test_router() -> None:
    assert route("What's the status of INC-1004?") == "tools"
    assert route("is auth-service down") == "tools"
    assert route("How do I declare a query parameter?") == "rag"
    assert route("Please extract this ticket: login is broken") == "extract"


# ------------------------------------------------------------------ prompts


def test_prompts_exist_and_differ() -> None:
    for task in ("rag", "tools", "extract"):
        assert load_prompt("v1", task) != load_prompt("v2", task)
        assert len(prompt_hash("v2", task)) == 12
    with pytest.raises(ValueError):
        load_prompt("v9", "rag")


# ------------------------------------------------------------------ assistant


async def test_rag_answer_records_retrieval_and_citations() -> None:
    llm = ScriptedLLM([{"status": "answered", "answer": "Use CORSMiddleware.", "citations": ["tutorial/cors.md#cors"]}])
    bot = Assistant(llm, retriever=BM25Retriever(_chunks()))
    resp = await bot.run("rag", "How do I configure CORS?")
    assert resp.status == Status.answered
    assert resp.retrieved[0] == "tutorial/cors.md#cors"
    assert resp.citations == ["tutorial/cors.md#cors"]
    assert resp.retrieved_context and "CORSMiddleware" in resp.retrieved_context[0]
    assert "[tutorial/cors.md#cors]" in llm.calls[0][2][0]["content"]
    assert resp.input_tokens == 100 and resp.prompt_version == "v2"


async def test_tools_loop_executes_calls_and_answers() -> None:
    llm = ScriptedLLM([say("", ("get_ticket", {"ticket_id": "INC-1004"})), say("INC-1004 is open (P1).")])
    resp = await Assistant(llm).run("tools", "status of INC-1004?")
    assert resp.status == Status.answered
    assert resp.tool_calls[0].result["status"] == "open"
    assert resp.output == "INC-1004 is open (P1)."
    tool_msg = llm.calls[1][2][-1]
    assert tool_msg["role"] == "tool" and "INC-1004" in tool_msg["content"]


async def test_tools_errors_are_returned_to_the_model() -> None:
    llm = ScriptedLLM([say("", ("get_ticket", {"ticket_id": "INC-1099"})), say("INC-1099 was not found.")])
    resp = await Assistant(llm).run("tools", "check INC-1099")
    assert resp.tool_calls[0].error and "not found" in resp.tool_calls[0].error
    assert llm.calls[1][2][-1]["is_error"] is True


async def test_tools_status_declined_and_abstained() -> None:
    declined = await Assistant(ScriptedLLM([say("", ("decline", {"reason": "not IT"}))])).run("tools", "book a flight")
    assert declined.status == Status.declined and declined.output == "not IT"
    abstained = await Assistant(ScriptedLLM([say("Which ticket do you mean?")])).run("tools", "check the ticket")
    assert abstained.status == Status.abstained and abstained.tool_calls == []


async def test_extract_and_llm_errors() -> None:
    ticket = {
        "title": "Login broken",
        "component": "auth",
        "severity": "sev2",
        "environment": "prod",
        "affected_versions": [],
        "error_signature": None,
        "steps_to_reproduce": [],
    }
    resp = await Assistant(ScriptedLLM([{"status": "answered", "ticket": ticket}])).run(
        "extract", "login broken on prod"
    )
    assert resp.status == Status.answered and resp.extracted and resp.extracted.component == "auth"
    failed = await Assistant(ScriptedLLM([LLMUnavailable("down")])).run("extract", "x")
    assert failed.status == Status.error and failed.error and "LLMUnavailable" in failed.error
