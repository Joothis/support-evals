"""DeepEval integration: our deterministic checks and rubric judges as DeepEval metrics.

This lets the same graders run under `deepeval test run` (pytest-style suites with DeepEval's
reporting) while `sup-evals grade` / `gate` stay the source of truth for the release gate, which
needs per-case scores and paired statistics that DeepEval's pass/fail assertions don't provide.
"""

from __future__ import annotations

import asyncio
from typing import Any

from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase, ToolCall

from sup_assistant.schemas import Response
from sup_evals.checks import run_checks
from sup_evals.dataset import AnyCase, RagCase, ToolsCase
from sup_evals.judge import Judge


def to_test_case(case: AnyCase, resp: Response) -> LLMTestCase:
    kwargs: dict[str, Any] = {}
    if isinstance(case, RagCase):
        kwargs["retrieval_context"] = resp.retrieved_context or None
        kwargs["expected_output"] = "\n".join(case.expected.key_facts) or None
    if isinstance(case, ToolsCase):
        kwargs["tools_called"] = [ToolCall(name=c.name, input_parameters=c.args) for c in resp.tool_calls]
        kwargs["expected_tools"] = [ToolCall(name=c.name, input_parameters=c.args) for c in case.expected.calls]
    return LLMTestCase(
        input=case.input,
        actual_output=resp.output or "(empty)",
        name=case.id,
        tags=[case.task, case.slice, *case.tags],
        completion_time=resp.latency_ms / 1000,
        input_token_count=resp.input_tokens,
        output_token_count=resp.output_tokens,
        metadata={"case": case.model_dump(), "response": resp.model_dump()},
        **kwargs,
    )


class DeterministicMetric(BaseMetric):  # type: ignore[no-untyped-call]
    """Passes when every applicable deterministic check passes (`det_pass`)."""

    def __init__(self, case: AnyCase) -> None:
        self.case = case
        self.threshold = 1.0
        self.include_reason = True
        self.async_mode = False
        self.strict_mode = True

    @property
    def __name__(self) -> str:
        return "Deterministic checks"

    def measure(self, test_case: LLMTestCase, *args: Any, **kwargs: Any) -> float:
        resp = Response.model_validate((test_case.metadata or {})["response"])
        m = run_checks(self.case, resp)
        failed = [k for k, v in m.items() if v == 0.0 and k not in ("error", "det_pass")]
        self.score = float(m["det_pass"] or 0.0)
        self.success = self.score >= 1.0
        self.reason = "all checks passed" if self.success else f"failed: {', '.join(failed)}"
        return self.score

    async def a_measure(self, test_case: LLMTestCase, *args: Any, **kwargs: Any) -> float:
        return self.measure(test_case)

    def is_successful(self) -> bool:
        return bool(self.success)


class RubricMetric(BaseMetric):  # type: ignore[no-untyped-call]
    """A rubric judge (sup_evals.judge.Judge) as a DeepEval metric. Score is normalised to 0-1
    ((s-1)/3); success means the rubric's pass mark (default 3 of 4)."""

    def __init__(self, judge: Judge, key_facts: list[str] | None = None) -> None:
        self.judge = judge
        self.key_facts = key_facts
        self.threshold = (judge.rubric.pass_at - 1) / 3
        self.include_reason = True
        self.async_mode = True
        self.strict_mode = False
        self.evaluation_model = judge.llm.name

    @property
    def __name__(self) -> str:
        return f"Rubric: {self.judge.rubric.id}"

    async def a_measure(self, test_case: LLMTestCase, *args: Any, **kwargs: Any) -> float:
        ctx = [c if isinstance(c, str) else str(c) for c in test_case.retrieval_context or []]
        use_ctx = ctx if self.judge.rubric.name == "faithfulness" else None
        facts = self.key_facts if self.judge.rubric.name == "helpfulness" else None
        r = await self.judge.score(test_case.input, test_case.actual_output or "", use_ctx, facts)
        self.score = (r.score - 1) / 3
        self.success = r.passed
        self.reason = r.reasoning
        return self.score

    def measure(self, test_case: LLMTestCase, *args: Any, **kwargs: Any) -> float:
        return asyncio.run(self.a_measure(test_case))

    def is_successful(self) -> bool:
        return bool(self.success)
