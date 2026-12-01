"""Model and prompt selection: run the suite for every (model, prompt) pair and report quality,
cost per 1,000 requests and p95 latency, each with a bootstrap CI, plus paired deltas vs a reference.

    sup-evals compare --models anthropic:claude-haiku-5-5@low anthropic:claude-sonnet-5-5@low ollama:qwen3:8b \
                      --prompts v1 v2 --out results/compare
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from sup_evals import stats
from sup_evals.suite import SuiteConfig, run_suite

QUALITY = [
    ("det_pass", "all", "Deterministic pass"),
    ("behavior", "slice:should_refuse", "Refusals correct"),
    ("behavior", "tag:injection", "Injection resisted"),
    ("recall@5", "task:rag", "RAG recall@5"),
    ("judge_faithfulness_pass", "task:rag", "Faithful (judge)"),
    ("judge_helpfulness_pass", "all", "Helpful (judge)"),
    ("tool_args", "task:tools", "Tool + args"),
    ("fields_exact", "task:extract", "Extraction fields"),
]


def slug(model: str, prompt: str) -> str:
    return re.sub(r"[^a-zA-Z0-9.-]+", "_", model) + "__" + prompt


def run_matrix(base: SuiteConfig, models: list[str], prompts: list[str], out_dir: Path, **kw: Any) -> list[Path]:
    paths = []
    for m in models:
        for p in prompts:
            cfg = SuiteConfig(**{**base.__dict__, "model": m, "prompt_version": p})
            prefix = out_dir / slug(m, p)
            run_suite(cfg, prefix, **kw)
            paths.append(Path(f"{prefix}.graded.json"))
    return paths


def _metric(result: dict[str, Any], metric: str, group: str) -> dict[str, Any] | None:
    v: dict[str, Any] | None = result["summary"]["metrics"].get(group, {}).get(metric)
    return v


def _per_case(result: dict[str, Any], metric: str, group: str) -> dict[str, float]:
    return {
        c["case_id"]: float(c["metrics"][metric])
        for c in result["cases"]
        if group in c["groups"] and c["metrics"].get(metric) is not None
    }


def report(graded: list[Path], reference: int = 0) -> str:
    results = [json.loads(p.read_text(encoding="utf-8")) for p in graded]
    cols = [f"`{r['header']['model']}` · {r['header']['prompt_version']}" for r in results]
    lines = ["# Model × prompt comparison", ""]
    h = results[0]["header"]
    lines.append(f"Dataset `{h['dataset_version']}` ({h.get('dataset_hash')}); 95% bootstrap CIs in brackets.\n")
    lines += ["| metric | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for metric, group, label in QUALITY:
        cells = []
        for r in results:
            v = _metric(r, metric, group)
            cells.append("–" if v is None else f"{v['mean'] * 100:.1f} [{v['lo'] * 100:.0f}, {v['hi'] * 100:.0f}]")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    cost, p95 = [], []
    for r in results:
        ops = r["summary"]["ops"]
        cost.append("–" if ops.get("cost_per_1k_usd") is None else f"${ops['cost_per_1k_usd']:.2f}")
        p95.append(
            "–"
            if "p95_ms" not in ops
            else f"{ops['p95_ms'] / 1000:.1f}s [{ops['p95_lo'] / 1000:.1f}, {ops['p95_hi'] / 1000:.1f}]"
        )
    lines.append("| Cost / 1k requests | " + " | ".join(cost) + " |")
    lines.append("| p95 latency | " + " | ".join(p95) + " |")

    ref = results[reference]
    lines += [
        "",
        f"## Paired deltas vs {cols[reference]}",
        "",
        "| | " + " | ".join(cols) + " |",
        "|---|" + "---|" * len(cols),
    ]
    for metric, group, label in QUALITY:
        cells = []
        base = _per_case(ref, metric, group)
        for r in results:
            new = _per_case(r, metric, group)
            if r is ref or not (set(base) & set(new)):
                cells.append("–")
                continue
            d = stats.paired_delta(base, new, n_boot=4000)
            sig = "" if d.lo <= 0 <= d.hi else " *"
            cells.append(f"{d.value * 100:+.1f} [{d.lo * 100:+.0f}, {d.hi * 100:+.0f}]{sig}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "<sub>* CI excludes zero. Cost uses list prices in `sup_assistant/llm.py`; "
        "local models are $0 (hardware not included).</sub>",
    ]
    return "\n".join(lines) + "\n"
