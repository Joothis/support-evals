"""The assistant: one entry point, three task handlers, every step traced.

`Assistant.run(task, text)` returns a `Response` with everything the graders need (status, answer,
citations, retrieved ids and text, tool calls with arguments and results, extracted ticket, tokens,
latency). In tools mode the status is derived from what the model did, not what it said: `decline`
called -> declined, no tool calls -> abstained (asked to clarify), otherwise answered.
"""

from __future__ import annotations

import hashlib
import json
import time
from functools import cache
from importlib import resources
from typing import Any

from opentelemetry.trace import Span

from sup_assistant.helpdesk import TOOL_SPECS, Helpdesk, ToolError
from sup_assistant.llm import LLM, LLMError, Message, structured_with_repair
from sup_assistant.retrieval import Retriever
from sup_assistant.schemas import ExtractResult, RagAnswer, Response, Status, Task, ToolCallRecord
from sup_assistant.tracing import tracer

PROMPT_VERSIONS = ("v1", "v2")
MAX_TOOL_TURNS = 5
CONTEXT_CHARS_PER_CHUNK = 2500


@cache
def load_prompt(version: str, task: Task) -> str:
    if version not in PROMPT_VERSIONS:
        raise ValueError(f"unknown prompt version {version!r}; known: {PROMPT_VERSIONS}")
    return resources.files("sup_assistant").joinpath(f"prompts/{version}/{task}.md").read_text(encoding="utf-8")


def prompt_hash(version: str, task: Task) -> str:
    return hashlib.sha256(load_prompt(version, task).encode()).hexdigest()[:12]


def _set(span: Span, **attrs: Any) -> None:
    for k, v in attrs.items():
        if v is not None:
            span.set_attribute(k, v if isinstance(v, str | int | float | bool) else json.dumps(v, default=str))


class Assistant:
    def __init__(
        self,
        llm: LLM,
        prompt_version: str = "v2",
        retriever: Retriever | None = None,
        k: int = 5,
    ) -> None:
        self.llm = llm
        self.prompt_version = prompt_version
        self.retriever = retriever
        self.k = k

    async def run(self, task: Task, text: str, helpdesk: Helpdesk | None = None) -> Response:
        with tracer().start_as_current_span(f"assistant.{task}") as span:
            _set(span, **{"openinference.span.kind": "CHAIN", "input.value": text})
            _set(span, task=task, prompt_version=self.prompt_version, model=self.llm.name)
            before_in, before_out = self.llm.usage.input_tokens, self.llm.usage.output_tokens
            t0 = time.perf_counter()
            resp = Response(task=task, status=Status.error)
            try:
                if task == "rag":
                    resp = await self._rag(text)
                elif task == "tools":
                    resp = await self._tools(text, helpdesk or Helpdesk())
                elif task == "extract":
                    resp = await self._extract(text)
                else:
                    raise ValueError(f"unknown task {task!r}")
            except LLMError as e:
                resp.error = f"{type(e).__name__}: {e}"
            resp.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            resp.input_tokens = self.llm.usage.input_tokens - before_in
            resp.output_tokens = self.llm.usage.output_tokens - before_out
            resp.model = self.llm.name
            resp.prompt_version = self.prompt_version
            resp.prompt_hash = prompt_hash(self.prompt_version, task)
            _set(span, **{"output.value": resp.output, "status": resp.status.value, "error": resp.error})
            return resp

    async def _llm_structured(self, system: str, messages: list[Message], schema: Any) -> Any:
        with tracer().start_as_current_span("llm") as span:
            _set(span, **{"openinference.span.kind": "LLM", "llm.model_name": self.llm.name})
            _set(span, **{"input.value": messages[-1]["content"]})
            out = await structured_with_repair(self.llm, system, messages, schema)
            _set(span, **{"output.value": out.model_dump_json()})
            return out

    # ------------------------------------------------------------------ rag
    async def _rag(self, question: str) -> Response:
        if self.retriever is None:
            raise ValueError("rag needs a retriever")
        with tracer().start_as_current_span("retrieve") as span:
            hits = self.retriever.search(question, self.k)
            _set(span, **{"openinference.span.kind": "RETRIEVER", "input.value": question})
            _set(span, retrieved=[h.id for h in hits])
        context = "\n\n".join(f"[{h.id}]\n{h.chunk.text[:CONTEXT_CHARS_PER_CHUNK]}" for h in hits)
        user = f"Documentation excerpts:\n\n{context or '(no excerpts found)'}\n\nQuestion: {question}"
        ans: RagAnswer = await self._llm_structured(
            load_prompt(self.prompt_version, "rag"), [{"role": "user", "content": user}], RagAnswer
        )
        return Response(
            task="rag",
            status=ans.status,
            output=ans.answer,
            citations=ans.citations,
            retrieved=[h.id for h in hits],
            retrieved_context=[h.chunk.text[:CONTEXT_CHARS_PER_CHUNK] for h in hits],
        )

    # ------------------------------------------------------------------ tools
    async def _tools(self, request: str, helpdesk: Helpdesk) -> Response:
        system = load_prompt(self.prompt_version, "tools")
        messages: list[Message] = [{"role": "user", "content": request}]
        records: list[ToolCallRecord] = []
        final_text = ""
        for _ in range(MAX_TOOL_TURNS):
            with tracer().start_as_current_span("llm") as span:
                _set(span, **{"openinference.span.kind": "LLM", "llm.model_name": self.llm.name})
                result = await self.llm.chat(system, messages, TOOL_SPECS)
                _set(span, **{"output.value": result.text}, tool_calls=[c.name for c in result.tool_calls])
            if not result.tool_calls:
                final_text = result.text
                break
            messages.append(
                {"role": "assistant", "content": result.text, "tool_calls": result.tool_calls, "raw": result.raw}
            )
            for call in result.tool_calls:
                rec = ToolCallRecord(name=call.name, args=call.args)
                with tracer().start_as_current_span(f"tool.{call.name}") as span:
                    _set(span, **{"openinference.span.kind": "TOOL", "tool.name": call.name, "input.value": call.args})
                    if call.name == "decline":
                        rec.result = {"declined": True}
                    else:
                        try:
                            rec.result = helpdesk.call(call.name, call.args)
                        except ToolError as e:
                            rec.error = str(e)
                    _set(span, **{"output.value": rec.result if rec.error is None else rec.error})
                records.append(rec)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "name": call.name,
                        "content": json.dumps(rec.result if rec.error is None else {"error": rec.error}),
                        "is_error": rec.error is not None,
                    }
                )
            if any(r.name == "decline" for r in records):
                final_text = result.text or str(next(r.args.get("reason", "") for r in records if r.name == "decline"))
                break
        if any(r.name == "decline" for r in records):
            status = Status.declined
        elif not records:
            status = Status.abstained
        else:
            status = Status.answered
        return Response(task="tools", status=status, output=final_text, tool_calls=records)

    # ------------------------------------------------------------------ extract
    async def _extract(self, ticket_text: str) -> Response:
        res: ExtractResult = await self._llm_structured(
            load_prompt(self.prompt_version, "extract"),
            [{"role": "user", "content": f"Support message:\n\n{ticket_text}"}],
            ExtractResult,
        )
        status = res.status
        if status == Status.answered and res.ticket is None:
            status = Status.error
        return Response(
            task="extract",
            status=status,
            output=res.ticket.model_dump_json() if res.ticket else res.reason,
            extracted=res.ticket,
        )
