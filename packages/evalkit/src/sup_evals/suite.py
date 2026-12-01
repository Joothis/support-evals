"""One command for CI and local use: run the assistant on the golden set, grade it (deterministic
checks on every case, judges on a stratified subset), and write the graded result.

    sup-evals suite --out results/pr            -> results/pr.run.jsonl + results/pr.graded.json
"""

from __future__ import annotations

import asyncio
import hashlib
from collections import defaultdict
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml

from sup_assistant import corpus
from sup_assistant.assistant import Assistant
from sup_assistant.llm import make_llm
from sup_assistant.retrieval import BM25Retriever
from sup_evals.dataset import AnyCase, load
from sup_evals.grade import grade_file
from sup_evals.judge import Judge, load_rubric
from sup_evals.run import run_cases, write_run

JUDGES = ("faithfulness", "helpfulness", "addresses_question")


@dataclass
class SuiteConfig:
    dataset_version: str = "v1"
    model: str = "anthropic:claude-haiku-5-5@low"
    prompt_version: str = "v2"
    judge_model: str = "anthropic:claude-opus-5-5@low"
    rubric_version: str = "v2"
    judge_samples: int = 1
    judge_subset: int = 80
    concurrency: int = 4

    @classmethod
    def load(cls, path: Path, **overrides: Any) -> SuiteConfig:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}
        known = {f.name for f in fields(cls)}
        cfg = {k: v for k, v in (raw or {}).items() if k in known}
        cfg |= {k: v for k, v in overrides.items() if v is not None}
        return cls(**cfg)


def stratified_subset(cases: list[AnyCase], n: int) -> set[str]:
    """Deterministic sample of ~n cases, proportional per task x slice (at least 1 per stratum).
    Selection is by a hash of the case id, so it is stable across runs and machines."""
    if n <= 0 or n >= len(cases):
        return {c.id for c in cases}
    strata: dict[tuple[str, str], list[AnyCase]] = defaultdict(list)
    for c in cases:
        strata[(c.task, c.slice)].append(c)
    out: set[str] = set()
    for items in strata.values():
        k = max(1, round(n * len(items) / len(cases)))
        items = sorted(items, key=lambda c: hashlib.sha256(c.id.encode()).hexdigest())
        out |= {c.id for c in items[:k]}
    return out


def build_judges(cfg: SuiteConfig) -> dict[str, Judge]:
    llm = make_llm(cfg.judge_model)
    return {name: Judge(llm, load_rubric(name, cfg.rubric_version), samples=cfg.judge_samples) for name in JUDGES}


def run_suite(
    cfg: SuiteConfig,
    out_prefix: Path,
    corpus_root: Path | None = None,
    judges: bool = True,
    limit: int | None = None,
    tasks: list[str] | None = None,
) -> dict[str, Any]:
    cases = load(cfg.dataset_version, tasks=tasks or ["rag", "tools", "extract"])
    cases = cases[:limit] if limit else cases
    retriever = None
    if any(c.task == "rag" for c in cases):
        root = corpus_root or corpus.corpus_dir()
        if not root.exists():
            raise SystemExit("rag cases need the corpus: run `sup-assistant fetch-corpus` first")
        retriever = BM25Retriever(corpus.load_chunks(root))
    bot = Assistant(make_llm(cfg.model), prompt_version=cfg.prompt_version, retriever=retriever)
    rows = asyncio.run(run_cases(bot, cases, concurrency=cfg.concurrency))
    run_path = Path(f"{out_prefix}.run.jsonl")
    write_run(run_path, cfg.dataset_version, bot, rows)
    judge_map = build_judges(cfg) if judges else None
    subset = stratified_subset(cases, cfg.judge_subset) if judges else None
    return grade_file(run_path, Path(f"{out_prefix}.graded.json"), judge_map, judge_ids=subset)
