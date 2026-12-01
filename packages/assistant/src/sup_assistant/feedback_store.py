"""Local store of production requests and user feedback (SQLite).

The chat app writes every request here with its trace id, and every 👍/👎. Phoenix gets the same
feedback as a span annotation (best effort) so it shows up next to the trace. This store is the
source of truth for the review queue, so the loop still works when Phoenix is down.
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any

DEFAULT_DB = Path("data/feedback.db")


class FeedbackStore:
    def __init__(self, path: Path = DEFAULT_DB) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS requests (
                request_id TEXT PRIMARY KEY, trace_id TEXT, span_id TEXT, created REAL, task TEXT,
                input TEXT, response TEXT, model TEXT, prompt_version TEXT);
            CREATE TABLE IF NOT EXISTS feedback (
                feedback_id TEXT PRIMARY KEY, request_id TEXT, created REAL, rating TEXT, comment TEXT,
                queued INTEGER DEFAULT 0);
            """
        )

    def add_request(self, task: str, text: str, response: dict[str, Any], trace_id: str = "", span_id: str = "") -> str:
        rid = uuid.uuid4().hex[:12]
        self.db.execute(
            "INSERT INTO requests VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                rid,
                trace_id,
                span_id,
                time.time(),
                task,
                text,
                json.dumps(response, default=str),
                response.get("model", ""),
                response.get("prompt_version", ""),
            ),
        )
        self.db.commit()
        return rid

    def add_feedback(self, request_id: str, rating: str, comment: str = "") -> str:
        if rating not in ("up", "down"):
            raise ValueError("rating must be 'up' or 'down'")
        if self.get_request(request_id) is None:
            raise KeyError(request_id)
        fid = uuid.uuid4().hex[:12]
        self.db.execute(
            "INSERT INTO feedback (feedback_id, request_id, created, rating, comment) VALUES (?, ?, ?, ?, ?)",
            (fid, request_id, time.time(), rating, comment),
        )
        self.db.commit()
        return fid

    def get_request(self, request_id: str) -> dict[str, Any] | None:
        row = self.db.execute("SELECT * FROM requests WHERE request_id = ?", (request_id,)).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["response"] = json.loads(d["response"])
        return d

    def unqueued_flags(self) -> list[dict[str, Any]]:
        rows = self.db.execute(
            "SELECT f.feedback_id, f.comment, f.created AS flagged_at, r.* FROM feedback f "
            "JOIN requests r USING (request_id) WHERE f.rating = 'down' AND f.queued = 0 ORDER BY f.created"
        ).fetchall()
        out = []
        for row in rows:
            d = dict(row)
            d["response"] = json.loads(d["response"])
            out.append(d)
        return out

    def mark_queued(self, feedback_ids: list[str]) -> None:
        self.db.executemany("UPDATE feedback SET queued = 1 WHERE feedback_id = ?", [(f,) for f in feedback_ids])
        self.db.commit()
