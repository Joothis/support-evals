"""Grade a raw run: deterministic checks on every case, LLM judges where they apply, then a summary
with bootstrap CIs per metric, overall and per group (task, slice, injection tag), plus cost and
latency. The graded file is what the gate, the comparison report and the dashboard read.
"""

from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from sup_assistant.llm import Usage, cost_usd
from sup_assistant.schemas import Response
from sup_evals import stats
from sup_evals.checks import run_checks
from sup_evals.dataset import AnyCase, load
from sup_evals.judge import Judge, judge_case

# Metrics summarised (and available to the gate). Order = report order.
SUMMARY_METRICS = [
    "det_pass",
    "behavior",
    "recall@5",
    "mrr",
    "citations_valid",
    "cites_gold",
    "must_not_say",
    "tool_selection",
    "tool_args",
    "no_forbidden",
    "answer_contains",
    "schema_valid",
    "fields_exact",
    "field_severity",
    "field_component",
    "judge_faithfulness_pass",
    "judge_helpfulness_pass",
    "judge_addresses_question_pass",
    "judge_faithfulness",
    "judge_helpfulness",
    "judge_addresses_question",
    "error",
]
TAG_GROUPS = ("injection",)


def read_run(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return lines[0], lines[1:]


def groups_of(case: AnyCase) -> list[str]:
    g = ["all", f"task:{case.task}", f"slice:{case.slice}", f"task:{case.task}/slice:{case.slice}"]
    g += [f"tag:{t}" for t in case.tags if t in TAG_GROUPS]
    return g


async def grade_rows(
    header: dict[str, Any],
    rows: list[dict[str, Any]],
    cases: dict[str, AnyCase],
    judges: dict[str, Judge] | None = None,
    concurrency: int = 4,
    judge_ids: set[str] | None = None,
) -> dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)
    model = header["model"]

    async def one(row: dict[str, Any]) -> dict[str, Any]:
        case = cases[row["case_id"]]
        resp = Response.model_validate(row["response"])
        metrics: dict[str, Any] = dict(run_checks(case, resp))
        details: list[Any] = []
        if judges and (judge_ids is None or case.id in judge_ids):
            async with sem:
                j = await judge_case(case, resp, judges)
            details = j.pop("judge_details")
            metrics |= j
        cost = cost_usd(model, Usage(resp.input_tokens, resp.output_tokens))
        return {
            "case_id": case.id,
            "task": case.task,
            "slice": case.slice,
            "tags": case.tags,
            "source": case.source,
            "groups": groups_of(case),
            "metrics": metrics,
            "status": resp.status.value,
            "expected_behavior": case.expected.behavior,
            "output": resp.output[:2000],
            "latency_ms": resp.latency_ms,
            "cost_usd": cost,
            "judge_details": details,
        }

    graded = list(await asyncio.gather(*(one(r) for r in rows if r["case_id"] in cases)))
    return {"header": header, "cases": graded, "summary": summarize(graded, model)}


def summarize(graded: list[dict[str, Any]], model: str = "") -> dict[str, Any]:
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for g in graded:
        for name in g["groups"]:
            by_group[name].append(g)
    metrics: dict[str, dict[str, Any]] = {}
    for group, items in sorted(by_group.items()):
        for m in SUMMARY_METRICS:
            vals = [i["metrics"][m] for i in items if i["metrics"].get(m) is not None]
            if not vals:
                continue
            ci = stats.bootstrap_ci(vals, n_boot=2000)
            metrics.setdefault(group, {})[m] = {"mean": ci.value, "lo": ci.lo, "hi": ci.hi, "n": ci.n}
    lat = [g["latency_ms"] for g in graded if g["metrics"]["error"] == 0.0]
    costs = [g["cost_usd"] for g in graded if g["cost_usd"] is not None]
    ops: dict[str, Any] = {"n": len(graded)}
    if lat:
        p = stats.p95_ci(lat)
        ops |= {"p50_ms": float(sorted(lat)[len(lat) // 2]), "p95_ms": p.value, "p95_lo": p.lo, "p95_hi": p.hi}
    if costs:
        ops["cost_per_1k_usd"] = 1000 * sum(costs) / len(costs)
    return {"metrics": metrics, "ops": ops, "model": model}


def grade_file(
    run_path: Path,
    out: Path,
    judges: dict[str, Judge] | None = None,
    dataset_root: Path | None = None,
    judge_ids: set[str] | None = None,
) -> dict[str, Any]:
    header, rows = read_run(run_path)
    kwargs = {"root": dataset_root} if dataset_root else {}
    cases = {c.id: c for c in load(header["dataset_version"], **kwargs)}  # type: ignore[arg-type]
    result = asyncio.run(grade_rows(header, rows, cases, judges, judge_ids=judge_ids))
    result["header"]["judged_cases"] = sorted(judge_ids) if judge_ids is not None else "all"
    result["header"]["run_file"] = run_path.as_posix()
    result["header"]["judges"] = {
        n: f"{j.rubric.id}@{j.rubric.hash} by {j.llm.name}" for n, j in (judges or {}).items()
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    return result


def summary_table(
    result: dict[str, Any], groups: tuple[str, ...] = ("all", "task:rag", "task:tools", "task:extract")
) -> str:
    rows = ["| group | metric | mean [95% CI] | n |", "|---|---|---|---|"]
    for g in groups:
        for m, v in result["summary"]["metrics"].get(g, {}).items():
            scale = 1 if m.startswith("judge_") and not m.endswith("_pass") else 100
            fmt = (
                f"{v['mean']:.2f} [{v['lo']:.2f}, {v['hi']:.2f}]"
                if scale == 1
                else f"{v['mean'] * 100:.1f} [{v['lo'] * 100:.1f}, {v['hi'] * 100:.1f}]"
            )
            rows.append(f"| {g} | {m} | {fmt} | {v['n']} |")
    return "\n".join(rows)
