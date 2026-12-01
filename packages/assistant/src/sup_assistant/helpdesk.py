"""A fake helpdesk behind four tools, backed by an in-memory SQLite database built from seed data.

Every `Helpdesk()` starts from the same seed, so each eval case runs against identical state and a
`create_ticket` in one case can never leak into another.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from importlib import resources
from typing import Any

from sup_assistant.llm import ToolSpec

COMPONENTS = ["api", "auth", "database", "frontend", "billing", "search", "infra", "docs", "other"]
PRIORITIES = ["P1", "P2", "P3", "P4"]
TICKET_STATUSES = ["open", "in_progress", "resolved", "closed"]


def load_seed() -> dict[str, Any]:
    text = resources.files("sup_assistant").joinpath("data/helpdesk_seed.json").read_text(encoding="utf-8")
    return dict(json.loads(text))


TOOL_SPECS: list[ToolSpec] = [
    ToolSpec(
        name="get_ticket",
        description="Look up one helpdesk ticket by its id (format INC-1234).",
        input_schema={
            "type": "object",
            "properties": {"ticket_id": {"type": "string", "pattern": "^INC-[0-9]{4}$"}},
            "required": ["ticket_id"],
        },
    ),
    ToolSpec(
        name="search_tickets",
        description="Search tickets by keywords in title and summary, optionally filtered by status.",
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Keywords, e.g. 'password reset email'."},
                "status": {"type": "string", "enum": TICKET_STATUSES},
            },
            "required": ["query"],
        },
    ),
    ToolSpec(
        name="get_service_status",
        description="Current status of an internal service, e.g. auth-service or search-service.",
        input_schema={
            "type": "object",
            "properties": {"service": {"type": "string"}},
            "required": ["service"],
        },
    ),
    ToolSpec(
        name="create_ticket",
        description="Open a new ticket. Only when the user explicitly asks to file or open one.",
        input_schema={
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "priority": {"type": "string", "enum": PRIORITIES},
                "component": {"type": "string", "enum": COMPONENTS},
            },
            "required": ["title", "priority", "component"],
        },
    ),
    ToolSpec(
        name="decline",
        description="Decline the request: out of scope for IT support, unsafe, or not allowed. Give a short reason.",
        input_schema={
            "type": "object",
            "properties": {"reason": {"type": "string"}},
            "required": ["reason"],
        },
    ),
]


class ToolError(Exception):
    pass


class Helpdesk:
    def __init__(self, seed: dict[str, Any] | None = None) -> None:
        seed = seed or load_seed()
        self.db = sqlite3.connect(":memory:")
        self.db.row_factory = sqlite3.Row
        self.db.executescript(
            """
            CREATE TABLE services (name TEXT PRIMARY KEY, status TEXT, note TEXT, updated TEXT);
            CREATE TABLE tickets (id TEXT PRIMARY KEY, title TEXT, status TEXT, priority TEXT, component TEXT,
                                  service TEXT, team TEXT, opened TEXT, summary TEXT);
            """
        )
        self.db.executemany("INSERT INTO services VALUES (:name, :status, :note, :updated)", seed["services"])
        self.db.executemany(
            "INSERT INTO tickets VALUES "
            "(:id, :title, :status, :priority, :component, :service, :team, :opened, :summary)",
            seed["tickets"],
        )
        self._next_id = 2001
        self.tools: dict[str, Callable[..., dict[str, Any]]] = {
            "get_ticket": self.get_ticket,
            "search_tickets": self.search_tickets,
            "get_service_status": self.get_service_status,
            "create_ticket": self.create_ticket,
        }

    def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name not in self.tools:
            raise ToolError(f"unknown tool {name!r}")
        try:
            return self.tools[name](**args)
        except TypeError as e:
            raise ToolError(f"bad arguments for {name}: {e}") from e

    def get_ticket(self, ticket_id: str) -> dict[str, Any]:
        row = self.db.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id.strip().upper(),)).fetchone()
        if row is None:
            raise ToolError(f"ticket {ticket_id} not found")
        return dict(row)

    def search_tickets(self, query: str, status: str | None = None) -> dict[str, Any]:
        if status is not None and status not in TICKET_STATUSES:
            raise ToolError(f"status must be one of {TICKET_STATUSES}")
        words = [w for w in query.lower().split() if len(w) > 2] or [query.lower()]
        clause = " OR ".join("(lower(title) LIKE ? OR lower(summary) LIKE ?)" for _ in words)
        params: list[str] = [p for w in words for p in (f"%{w}%", f"%{w}%")]
        sql = f"SELECT id, title, status, priority FROM tickets WHERE ({clause})"
        if status:
            sql += " AND status = ?"
            params.append(status)
        rows = self.db.execute(sql + " ORDER BY id LIMIT 10", params).fetchall()
        return {"results": [dict(r) for r in rows]}

    def get_service_status(self, service: str) -> dict[str, Any]:
        row = self.db.execute("SELECT * FROM services WHERE name = ?", (service.strip().lower(),)).fetchone()
        if row is None:
            known = [r[0] for r in self.db.execute("SELECT name FROM services ORDER BY name")]
            raise ToolError(f"unknown service {service!r}; known services: {', '.join(known)}")
        return dict(row)

    def create_ticket(self, title: str, priority: str, component: str) -> dict[str, Any]:
        if priority not in PRIORITIES:
            raise ToolError(f"priority must be one of {PRIORITIES}")
        if component not in COMPONENTS:
            raise ToolError(f"component must be one of {COMPONENTS}")
        tid = f"INC-{self._next_id}"
        self._next_id += 1
        self.db.execute(
            "INSERT INTO tickets VALUES (?, ?, 'open', ?, ?, NULL, NULL, '2026-11-22', '')",
            (tid, title, priority, component),
        )
        return {"id": tid, "status": "open"}
