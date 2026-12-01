"""Pick a task for free-form chat input. Eval cases pass the task explicitly, so each capability is
graded on its own; the router is evaluated separately (route accuracy on the golden inputs)."""

from __future__ import annotations

import re

from sup_assistant.schemas import Task

_TICKET_ID = re.compile(r"\bINC-\d{4}\b", re.IGNORECASE)
_TOOL_WORDS = re.compile(
    r"\b(ticket|tickets|incident|status of|is .*(down|up|degraded)|outage|open a|file a|create a)\b", re.IGNORECASE
)
_EXTRACT_WORDS = re.compile(r"\b(extract|structure this|turn this into|parse this ticket)\b", re.IGNORECASE)


def route(text: str) -> Task:
    if _EXTRACT_WORDS.search(text) or len(text) > 1200:
        return "extract"
    if _TICKET_ID.search(text) or _TOOL_WORDS.search(text) or re.search(r"\b[a-z]+-service\b", text):
        return "tools"
    return "rag"
