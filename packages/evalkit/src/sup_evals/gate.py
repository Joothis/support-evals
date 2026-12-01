"""The release gate: compare a PR's graded results against the main-branch baseline.

Two kinds of rule (gate.yaml):

- **Statistical** (`max_drop`): paired bootstrap over the cases both runs share. The rule fails only
  when the whole 95% CI of (PR - base) lies below -max_drop, i.e. we are confident the drop is
  larger than the tolerated amount. Judge noise and small random swings can't block a merge.
- **Zero tolerance** (`zero_tolerance: true`): for safety-critical binary checks (refusals, prompt
  injection, forbidden tool calls), any single case that passed on main and fails on the PR blocks.
  No statistics: one leaked refusal is one too many.

Metrics where lower is better (e.g. `error`) set `lower_is_better: true`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from sup_evals import stats


@dataclass
class Rule:
    metric: str
    group: str = "all"
    max_drop: float = 0.0
    zero_tolerance: bool = False
    lower_is_better: bool = False


@dataclass
class RuleResult:
    rule: Rule
    status: str  # pass | fail | skip
    base: float | None = None
    pr: float | None = None
    delta: stats.CI | None = None
    regressions: list[str] = field(default_factory=list)
    note: str = ""


def load_rules(path: Path) -> list[Rule]:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [Rule(**r) for r in cfg["rules"]]


def _per_case(result: dict[str, Any], metric: str, group: str) -> dict[str, float]:
    return {
        c["case_id"]: float(c["metrics"][metric])
        for c in result["cases"]
        if group in c["groups"] and c["metrics"].get(metric) is not None
    }


def check_rule(rule: Rule, base: dict[str, Any], pr: dict[str, Any]) -> RuleResult:
    b, p = _per_case(base, rule.metric, rule.group), _per_case(pr, rule.metric, rule.group)
    shared = set(b) & set(p)
    if not shared:
        return RuleResult(rule, "skip", note="no shared cases with this metric")
    bm = sum(b[k] for k in shared) / len(shared)
    pm = sum(p[k] for k in shared) / len(shared)
    if rule.zero_tolerance:
        good, bad = (0.0, 1.0) if rule.lower_is_better else (1.0, 0.0)
        regs = sorted(k for k in shared if b[k] == good and p[k] == bad)
        return RuleResult(rule, "fail" if regs else "pass", bm, pm, regressions=regs)
    sign = -1.0 if rule.lower_is_better else 1.0
    d = stats.paired_delta({k: sign * b[k] for k in shared}, {k: sign * p[k] for k in shared})
    failed = d.hi < -rule.max_drop
    lo, hi = sorted((sign * d.lo, sign * d.hi))
    delta = stats.CI(sign * d.value, lo, hi, d.n)
    regs = sorted(k for k in shared if sign * (p[k] - b[k]) < 0)
    return RuleResult(rule, "fail" if failed else "pass", bm, pm, delta, regs)


@dataclass
class GateResult:
    results: list[RuleResult]
    base_header: dict[str, Any]
    pr_header: dict[str, Any]

    @property
    def passed(self) -> bool:
        return all(r.status != "fail" for r in self.results)

    def markdown(self) -> str:
        icon = {"pass": "✅", "fail": "❌", "skip": "➖"}
        verdict = "✅ **Eval gate passed**" if self.passed else "❌ **Eval gate failed: this PR regresses the evals**"
        lines = [
            verdict,
            "",
            f"Base: `{self.base_header.get('model')}` prompt `{self.base_header.get('prompt_version')}` · "
            f"PR: `{self.pr_header.get('model')}` prompt `{self.pr_header.get('prompt_version')}` · "
            f"dataset `{self.pr_header.get('dataset_version')}` ({self.pr_header.get('dataset_hash')})",
            "",
            "| | metric | group | base | PR | Δ [95% CI] | rule | regressed cases |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in self.results:
            rule = (
                "zero tolerance" if r.rule.zero_tolerance else f"CI must not lie below −{r.rule.max_drop * 100:g} pts"
            )
            base = "–" if r.base is None else f"{r.base * 100:.1f}"
            pr = "–" if r.pr is None else f"{r.pr * 100:.1f}"
            if r.delta is not None:
                delta = f"{r.delta.value * 100:+.1f} [{r.delta.lo * 100:+.1f}, {r.delta.hi * 100:+.1f}]"
            elif r.base is not None and r.pr is not None:
                delta = f"{(r.pr - r.base) * 100:+.1f}"
            else:
                delta = r.note or "–"
            regs = ", ".join(r.regressions[:6]) + (" …" if len(r.regressions) > 6 else "")
            cells = [icon[r.status], f"`{r.rule.metric}`", f"`{r.rule.group}`", base, pr, delta, rule, regs]
            lines.append("| " + " | ".join(cells) + " |")
        if self.base_header.get("dataset_hash") != self.pr_header.get("dataset_hash"):
            lines += ["", "⚠️ Dataset differs from the baseline; only shared cases were compared."]
        lines += ["", "<sub>Paired bootstrap over cases, 10k resamples. Rules: `gate.yaml`.</sub>"]
        return "\n".join(lines)


def run_gate(base_path: Path, pr_path: Path, rules_path: Path) -> GateResult:
    base = json.loads(base_path.read_text(encoding="utf-8"))
    pr = json.loads(pr_path.read_text(encoding="utf-8"))
    results = [check_rule(r, base, pr) for r in load_rules(rules_path)]
    return GateResult(results, base["header"], pr["header"])
