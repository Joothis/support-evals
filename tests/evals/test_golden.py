"""DeepEval suite over a saved run: `deepeval test run tests/evals` (or plain pytest).

Reads the run file named by SUP_EVALS_RUN (default: newest results/*.run.jsonl), so the suite grades
real assistant output without re-calling the model. Set SUP_EVALS_JUDGE=1 to add the rubric judges
(needs the judge model from eval.yaml). Skipped when no run file exists, so the unit-test job stays
offline.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from sup_assistant.schemas import Response
from sup_evals.dataset import RagCase, load
from sup_evals.deepeval_metrics import DeterministicMetric, RubricMetric, to_test_case
from sup_evals.judge import applicable
from sup_evals.suite import SuiteConfig, build_judges

REPO = Path(__file__).resolve().parents[2]


def _run_file() -> Path | None:
    env = os.environ.get("SUP_EVALS_RUN")
    if env:
        return Path(env)
    runs = sorted((REPO / "results").glob("*.run.jsonl"), key=lambda p: p.stat().st_mtime)
    return runs[-1] if runs else None


RUN = _run_file()
ROWS: list[dict] = []
if RUN and RUN.exists():
    lines = RUN.read_text(encoding="utf-8").splitlines()
    HEADER = json.loads(lines[0])
    ROWS = [json.loads(line) for line in lines[1:] if line.strip()]
    CASES = {c.id: c for c in load(HEADER["dataset_version"], REPO / "datasets" / "golden")}

pytestmark = pytest.mark.skipif(not ROWS, reason="no run file (set SUP_EVALS_RUN or run `sup-evals suite`)")


@pytest.mark.parametrize("row", ROWS, ids=[r["case_id"] for r in ROWS])
def test_case(row: dict) -> None:
    from deepeval import assert_test

    case = CASES[row["case_id"]]
    resp = Response.model_validate(row["response"])
    metrics = [DeterministicMetric(case)]
    if os.environ.get("SUP_EVALS_JUDGE") == "1":
        judges = build_judges(SuiteConfig.load(REPO / "eval.yaml"))
        facts = case.expected.key_facts if isinstance(case, RagCase) else None
        metrics += [RubricMetric(j, facts) for name, j in judges.items() if applicable(name, case, resp)]
    assert_test(to_test_case(case, resp), metrics, run_async=False)
