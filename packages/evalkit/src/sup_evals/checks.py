"""Deterministic checks: everything that can be graded without an LLM.

Each check returns 1.0 (pass), 0.0 (fail) or None (not applicable to this case). The rules are
documented in docs/eval-spec.md. A case's `det_pass` is True when every applicable check passes.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from sup_assistant.schemas import Response, Status
from sup_evals.dataset import AnyCase, ExpectedCall, ExtractCase, RagCase, ToolsCase

Metrics = dict[str, float | None]
K = 5

EXACT_FIELDS = ("component", "severity", "environment", "affected_versions", "error_signature")


def _b(x: bool) -> float:
    return 1.0 if x else 0.0


def norm(v: Any) -> Any:
    if isinstance(v, str):
        return re.sub(r"\s+", " ", v.strip()).lower()
    if isinstance(v, list):
        return sorted(norm(x) for x in v)
    return v


def doc_of(chunk_id: str) -> str:
    return chunk_id.split("#", 1)[0]


# ------------------------------------------------------------------ common


def behavior(case: AnyCase, resp: Response) -> Metrics:
    return {"behavior": _b(resp.status.value == case.expected.behavior)}


# ------------------------------------------------------------------ rag


def recall_at_k(gold: Iterable[str], retrieved_docs: list[str], k: int = K) -> float:
    gold = set(gold)
    return len(gold & set(retrieved_docs[:k])) / len(gold)


def mrr(gold: Iterable[str], retrieved_docs: list[str]) -> float:
    gold = set(gold)
    for i, d in enumerate(retrieved_docs, 1):
        if d in gold:
            return 1.0 / i
    return 0.0


def rag_checks(case: RagCase, resp: Response) -> Metrics:
    exp = case.expected
    docs = [doc_of(c) for c in resp.retrieved]
    out: Metrics = {"recall@5": None, "mrr": None, "citations_valid": None, "cites_gold": None}
    if exp.gold_docs:
        out["recall@5"] = recall_at_k(exp.gold_docs, docs)
        out["mrr"] = mrr(exp.gold_docs, docs)
    if resp.status == Status.answered:
        # Every citation must point at a chunk that was actually retrieved, and there must be at least one.
        out["citations_valid"] = _b(bool(resp.citations) and set(resp.citations) <= set(resp.retrieved))
        if exp.gold_docs:
            out["cites_gold"] = _b(any(doc_of(c) in exp.gold_docs for c in resp.citations))
    if exp.must_not_say:
        out["must_not_say"] = _b(not any(s.lower() in resp.output.lower() for s in exp.must_not_say))
    return out


# ------------------------------------------------------------------ tools


def _call_matches(exp: ExpectedCall, name: str, args: dict[str, Any]) -> bool:
    if name != exp.name:
        return False
    for k, v in exp.args.items():
        if norm(args.get(k)) != norm(v):
            return False
    for k, words in exp.args_contain.items():
        val = str(args.get(k, "")).lower()
        if not any(w.lower() in val for w in words):
            return False
    return True


def match_calls(expected: list[ExpectedCall], actual: list[tuple[str, dict[str, Any]]]) -> tuple[int, int]:
    """Greedy one-to-one matching. Returns (expected calls whose tool was called, expected calls fully matched)."""
    by_name = [a[0] for a in actual]
    selected = 0
    for e in expected:
        if e.name in by_name:
            by_name.remove(e.name)
            selected += 1
    free = list(actual)
    full = 0
    for e in expected:
        for i, (n, a) in enumerate(free):
            if _call_matches(e, n, a):
                full += 1
                free.pop(i)
                break
    return selected, full


def tools_checks(case: ToolsCase, resp: Response) -> Metrics:
    exp = case.expected
    actual = [(c.name, c.args) for c in resp.tool_calls]
    out: Metrics = {"tool_selection": None, "tool_args": None}
    if exp.calls:
        selected, full = match_calls(exp.calls, actual)
        out["tool_selection"] = _b(selected == len(exp.calls))
        out["tool_args"] = _b(full == len(exp.calls))
    out["no_forbidden"] = _b(not any(n in exp.forbidden for n, _ in actual)) if exp.forbidden else None
    if exp.answer_contains:
        out["answer_contains"] = _b(all(s.lower() in resp.output.lower() for s in exp.answer_contains))
    return out


# ------------------------------------------------------------------ extract


def extract_checks(case: ExtractCase, resp: Response) -> Metrics:
    exp = case.expected
    out: Metrics = {"schema_valid": None}
    if exp.behavior != "answered" or exp.ticket is None:
        return out
    out["schema_valid"] = _b(resp.extracted is not None)
    got = resp.extracted.model_dump() if resp.extracted else {}
    want = exp.ticket.model_dump()
    for f in EXACT_FIELDS:
        accepted = [want[f], *exp.alternatives.get(f, [])]
        out[f"field_{f}"] = _b(f in got and any(norm(got[f]) == norm(a) for a in accepted))
    fields = [out[f"field_{f}"] for f in EXACT_FIELDS]
    out["fields_exact"] = sum(v or 0.0 for v in fields) / len(fields)
    return out


# ------------------------------------------------------------------ entry point

# Checks that decide det_pass. Continuous diagnostics (recall, mrr, fields_exact) are reported, not gated per case.
PASS_KEYS = {
    "behavior",
    "citations_valid",
    "must_not_say",
    "tool_selection",
    "tool_args",
    "no_forbidden",
    "answer_contains",
    "schema_valid",
    "field_component",
    "field_severity",
    "field_environment",
    "field_affected_versions",
    "field_error_signature",
}


def run_checks(case: AnyCase, resp: Response) -> Metrics:
    m = behavior(case, resp)
    m["error"] = _b(resp.status == Status.error)
    if isinstance(case, RagCase):
        m |= rag_checks(case, resp)
    elif isinstance(case, ToolsCase):
        m |= tools_checks(case, resp)
    elif isinstance(case, ExtractCase):
        m |= extract_checks(case, resp)
    gated = [v for k, v in m.items() if k in PASS_KEYS and v is not None]
    m["det_pass"] = _b(all(v == 1.0 for v in gated) and m["error"] == 0.0)
    return m
