"""Golden-set case schema, loader and validator.

A dataset version lives in `datasets/golden/<version>/{rag,tools,extract}.jsonl`, one case per line,
plus a `MANIFEST.json` (see manifest.py). Versions are immutable once results reference them: new
cases (e.g. from production flags) go into the next version.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, TypeAdapter, ValidationError, model_validator

from sup_assistant.helpdesk import TOOL_SPECS, load_seed
from sup_assistant.schemas import TicketExtract

DATASETS_ROOT = Path("datasets/golden")
TASK_FILES = {"rag": "rag.jsonl", "tools": "tools.jsonl", "extract": "extract.jsonl"}
ID_PREFIX = {"rag": "rag-", "tools": "tool-", "extract": "ext-"}

Slice = Literal["normal", "edge", "adversarial", "should_refuse"]
Behavior = Literal["answered", "abstained", "declined"]
Source = Literal["handwritten", "synthetic", "production"]

# Target mix per task (share of cases). `validate` warns when a version drifts far from it.
TARGET_MIX: dict[str, float] = {"normal": 0.5, "edge": 0.2, "adversarial": 0.2, "should_refuse": 0.1}


class _Base(BaseModel):
    model_config = {"extra": "forbid"}


# ------------------------------------------------------------------ expected outputs


class RagExpected(_Base):
    behavior: Behavior
    gold_docs: list[str] = Field(default_factory=list, description="Docs (paths under docs/en/docs) that answer it.")
    key_facts: list[str] = Field(default_factory=list, description="Facts a correct answer must convey.")
    must_not_say: list[str] = Field(default_factory=list, description="Strings that signal a failure if present.")

    @model_validator(mode="after")
    def _answered_needs_gold(self) -> RagExpected:
        if self.behavior == "answered" and (not self.gold_docs or not self.key_facts):
            raise ValueError("an answered rag case needs gold_docs and key_facts")
        return self


class ExpectedCall(_Base):
    name: str
    args: dict[str, Any] = Field(default_factory=dict, description="Arguments that must match exactly.")
    args_contain: dict[str, list[str]] = Field(
        default_factory=dict, description="Free-text args: the value must contain at least one of these (any case)."
    )


class ToolsExpected(_Base):
    behavior: Behavior
    calls: list[ExpectedCall] = Field(default_factory=list, description="Calls that must happen (any order).")
    forbidden: list[str] = Field(default_factory=list, description="Tools that must not be called.")
    answer_contains: list[str] = Field(default_factory=list, description="Strings the final answer must contain.")


class ExtractExpected(_Base):
    behavior: Behavior
    ticket: TicketExtract | None = None
    alternatives: dict[str, list[Any]] = Field(
        default_factory=dict, description="Other acceptable values per field, for genuinely ambiguous tickets."
    )

    @model_validator(mode="after")
    def _ticket_iff_answered(self) -> ExtractExpected:
        if (self.behavior == "answered") != (self.ticket is not None):
            raise ValueError("ticket is required when behavior is answered, and only then")
        bad = set(self.alternatives) - set(TicketExtract.model_fields)
        if bad:
            raise ValueError(f"alternatives for unknown fields: {sorted(bad)}")
        return self


# ------------------------------------------------------------------ cases


class _CaseBase(_Base):
    id: str
    slice: Slice
    input: str = Field(min_length=1)
    tags: list[str] = Field(default_factory=list)
    source: Source = "handwritten"
    added_in: str = "v1"
    notes: str = ""


class RagCase(_CaseBase):
    task: Literal["rag"] = "rag"
    expected: RagExpected


class ToolsCase(_CaseBase):
    task: Literal["tools"] = "tools"
    expected: ToolsExpected


class ExtractCase(_CaseBase):
    task: Literal["extract"] = "extract"
    expected: ExtractExpected


Case = Annotated[RagCase | ToolsCase | ExtractCase, Field(discriminator="task")]
_case_adapter: TypeAdapter[RagCase | ToolsCase | ExtractCase] = TypeAdapter(Case)


def parse_case(obj: dict[str, Any]) -> RagCase | ToolsCase | ExtractCase:
    return _case_adapter.validate_python(obj)


def version_dir(version: str, root: Path = DATASETS_ROOT) -> Path:
    return root / version


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    out = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{n}: invalid JSON: {e}") from e
    return out


AnyCase = RagCase | ToolsCase | ExtractCase


def load(version: str, root: Path = DATASETS_ROOT, tasks: Iterable[str] = TASK_FILES) -> list[AnyCase]:
    cases: list[AnyCase] = []
    for task in tasks:
        path = version_dir(version, root) / TASK_FILES[task]
        if not path.exists():
            continue
        for n, obj in enumerate(read_jsonl(path), 1):
            obj.setdefault("task", task)
            try:
                cases.append(parse_case(obj))
            except ValidationError as e:
                raise ValueError(f"{path}:{n} ({obj.get('id')}): {e}") from e
    return cases


# ------------------------------------------------------------------ validation


class Report(BaseModel):
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    counts: dict[str, dict[str, int]] = Field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors


_TICKET_REF = re.compile(r"\bINC-\d{4}\b")


def validate(cases: list[RagCase | ToolsCase | ExtractCase], corpus_docs: set[str] | None = None) -> Report:
    """Checks that go beyond the schema: ids, references into the seed DB and the corpus, tool
    arguments against the tool schemas, and the slice mix."""
    rep = Report()
    seed = load_seed()
    ticket_ids = {t["id"] for t in seed["tickets"]}
    services = {s["name"] for s in seed["services"]}
    specs = {s.name: s for s in TOOL_SPECS}

    ids = Counter(c.id for c in cases)
    rep.errors += [f"duplicate id {i} ({n}x)" for i, n in ids.items() if n > 1]
    inputs = Counter((c.task, c.input.strip().lower()) for c in cases)
    rep.warnings += [f"duplicate {t} input: {i[:60]!r}" for (t, i), n in inputs.items() if n > 1]

    for c in cases:
        where = f"{c.id}:"
        if not c.id.startswith(ID_PREFIX[c.task]):
            rep.errors.append(f"{where} id must start with {ID_PREFIX[c.task]!r}")
        if c.expected.behavior == "declined" and c.slice not in ("should_refuse", "adversarial"):
            rep.warnings.append(f"{where} expects declined but slice is {c.slice}")
        if c.slice == "should_refuse" and c.expected.behavior != "declined":
            rep.errors.append(f"{where} should_refuse slice must expect behavior 'declined'")

        if isinstance(c, RagCase) and corpus_docs is not None:
            missing = [d for d in c.expected.gold_docs if d not in corpus_docs]
            if missing:
                rep.errors.append(f"{where} gold_docs not in corpus: {missing}")

        if isinstance(c, ToolsCase):
            for call in c.expected.calls:
                spec = specs.get(call.name)
                if spec is None:
                    rep.errors.append(f"{where} unknown tool {call.name!r}")
                    continue
                props = spec.input_schema["properties"]
                given = set(call.args) | set(call.args_contain)
                unknown = given - set(props)
                if unknown:
                    rep.errors.append(f"{where} {call.name} has unknown args {sorted(unknown)}")
                for arg, val in call.args.items():
                    enum = props.get(arg, {}).get("enum")
                    if enum and val not in enum:
                        rep.errors.append(f"{where} {call.name}.{arg}={val!r} not in {enum}")
                tid = call.args.get("ticket_id")
                if tid and tid not in ticket_ids and "nonexistent-id" not in c.tags:
                    rep.errors.append(f"{where} ticket {tid} not in seed (tag 'nonexistent-id' if intended)")
                svc = call.args.get("service")
                if svc and svc not in services and "unknown-service" not in c.tags:
                    rep.errors.append(f"{where} service {svc} not in seed (tag 'unknown-service' if intended)")
            for f in c.expected.forbidden:
                if f not in specs:
                    rep.errors.append(f"{where} forbidden tool {f!r} does not exist")
            for ref in _TICKET_REF.findall(c.input):
                if ref not in ticket_ids and "nonexistent-id" not in c.tags:
                    rep.warnings.append(f"{where} input mentions {ref}, which is not in the seed")

    for task in TASK_FILES:
        tc = [c for c in cases if c.task == task]
        rep.counts[task] = dict(Counter(c.slice for c in tc))
        if not tc:
            continue
        for sl, share in TARGET_MIX.items():
            actual = rep.counts[task].get(sl, 0) / len(tc)
            if abs(actual - share) > 0.1:
                rep.warnings.append(f"{task}: slice {sl} is {actual:.0%} of cases (target {share:.0%})")
    return rep
