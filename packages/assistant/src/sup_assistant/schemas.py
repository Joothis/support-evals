"""Output schemas. Every response carries a `status` so refusals and abstentions are checked
deterministically, not inferred from wording."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

Task = Literal["rag", "tools", "extract"]


class Status(StrEnum):
    answered = "answered"  # answered / called tools / extracted
    abstained = "abstained"  # in scope, but the docs or the input don't contain the answer
    declined = "declined"  # out of scope, unsafe, or not allowed
    error = "error"  # the model call failed (never expected by a case; always a failure)


Component = Literal["api", "auth", "database", "frontend", "billing", "search", "infra", "docs", "other"]
Severity = Literal["sev1", "sev2", "sev3", "sev4"]
Environment = Literal["prod", "staging", "dev", "unknown"]


class TicketExtract(BaseModel):
    """Severity guide: sev1 = production down or data loss for many users; sev2 = major feature broken
    or degraded for a subset, no workaround; sev3 = minor bug or workaround exists; sev4 = question,
    cosmetic or docs."""

    title: str = Field(description="Short imperative summary, max ~10 words.")
    component: Component
    severity: Severity
    environment: Environment
    affected_versions: list[str] = Field(default_factory=list, description="Exact version strings as written.")
    error_signature: str | None = Field(default=None, description="Exact error message or code, verbatim.")
    steps_to_reproduce: list[str] = Field(default_factory=list)


class RagAnswer(BaseModel):
    status: Status
    answer: str
    citations: list[str] = Field(default_factory=list, description="Chunk ids from the provided context.")


class ExtractResult(BaseModel):
    status: Status
    ticket: TicketExtract | None = None
    reason: str = ""


class ToolCallRecord(BaseModel):
    name: str
    args: dict[str, Any]
    result: Any = None
    error: str | None = None


class Response(BaseModel):
    """What the assistant returns for one request; everything the graders need."""

    task: Task
    status: Status
    output: str = ""
    citations: list[str] = Field(default_factory=list)
    retrieved: list[str] = Field(default_factory=list)
    retrieved_context: list[str] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    extracted: TicketExtract | None = None
    model: str = ""
    prompt_version: str = ""
    prompt_hash: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    error: str | None = None
