"""The production surface: a small FastAPI chat API with 👍/👎 feedback.

    uv run uvicorn sup_assistant.app:app --port 8000
    POST /chat      {"message": "...", "task": null}   -> answer + request_id + trace_id
    POST /feedback  {"request_id": "...", "rating": "down", "comment": "wrong ticket status"}

Every request is traced (OpenTelemetry -> Phoenix) and stored with its trace id. A 👎 is written to
the local store (source of truth for the review queue) and, best effort, to Phoenix as a span
annotation named `user_feedback`, so reviewers see it on the trace.
"""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import httpx
from fastapi import FastAPI, HTTPException
from opentelemetry import trace
from pydantic import BaseModel

from sup_assistant import corpus
from sup_assistant.assistant import Assistant
from sup_assistant.feedback_store import DEFAULT_DB, FeedbackStore
from sup_assistant.llm import make_llm
from sup_assistant.retrieval import BM25Retriever
from sup_assistant.router import route
from sup_assistant.schemas import Task
from sup_assistant.tracing import setup_tracing, tracer

log = logging.getLogger("sup_assistant.app")
STATE: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    setup_tracing()
    root = Path(os.environ.get("SUP_CORPUS", str(corpus.corpus_dir())))
    retriever = BM25Retriever(corpus.load_chunks(root)) if root.exists() else None
    STATE["bot"] = Assistant(
        make_llm(os.environ.get("SUP_MODEL", "anthropic:claude-haiku-5-5@low")),
        prompt_version=os.environ.get("SUP_PROMPT", "v2"),
        retriever=retriever,
    )
    STATE["store"] = FeedbackStore(Path(os.environ.get("SUP_FEEDBACK_DB", str(DEFAULT_DB))))
    yield
    STATE.clear()


app = FastAPI(title="sup-assistant", lifespan=lifespan)


class ChatIn(BaseModel):
    message: str
    task: Task | None = None


class ChatOut(BaseModel):
    request_id: str
    trace_id: str
    task: Task
    status: str
    answer: str
    citations: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    extracted: dict[str, Any] | None = None


class FeedbackIn(BaseModel):
    request_id: str
    rating: Literal["up", "down"]
    comment: str = ""


@app.post("/chat", response_model=ChatOut)
async def chat(body: ChatIn) -> ChatOut:
    bot: Assistant = STATE["bot"]
    task = body.task or route(body.message)
    if task == "rag" and bot.retriever is None:
        raise HTTPException(503, "docs corpus not loaded; run `sup-assistant fetch-corpus`")
    with tracer().start_as_current_span("chat") as span:
        resp = await bot.run(task, body.message)
        ctx = span.get_span_context()
        trace_id = trace.format_trace_id(ctx.trace_id) if ctx.is_valid else ""
        span_id = trace.format_span_id(ctx.span_id) if ctx.is_valid else ""
    rid = STATE["store"].add_request(task, body.message, resp.model_dump(), trace_id, span_id)
    return ChatOut(
        request_id=rid,
        trace_id=trace_id,
        task=task,
        status=resp.status.value,
        answer=resp.output,
        citations=resp.citations,
        tool_calls=[c.model_dump() for c in resp.tool_calls],
        extracted=resp.extracted.model_dump() if resp.extracted else None,
    )


@app.post("/feedback")
async def feedback(body: FeedbackIn) -> dict[str, Any]:
    store: FeedbackStore = STATE["store"]
    try:
        fid = store.add_feedback(body.request_id, body.rating, body.comment)
    except KeyError as e:
        raise HTTPException(404, "unknown request_id") from e
    req = store.get_request(body.request_id) or {}
    annotated = await annotate_phoenix(req.get("span_id", ""), body.rating, body.comment)
    return {"feedback_id": fid, "phoenix_annotated": annotated}


async def annotate_phoenix(span_id: str, rating: str, comment: str) -> bool:
    """Best effort: POST /v1/span_annotations on the Phoenix server. Never fails the request."""
    base = os.environ.get("PHOENIX_URL") or os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
    if not base or not span_id:
        return False
    payload = {
        "data": [
            {
                "span_id": span_id,
                "name": "user_feedback",
                "annotator_kind": "HUMAN",
                "result": {
                    "label": "good" if rating == "up" else "bad",
                    "score": 1 if rating == "up" else 0,
                    "explanation": comment,
                },
            }
        ]
    }
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            r = await client.post(f"{base.rstrip('/')}/v1/span_annotations", json=payload)
            return r.is_success
    except httpx.HTTPError as e:
        log.warning("phoenix annotation failed: %s", e)
        return False
