"""Subcommands beyond `dataset` and `run`: suite, grade, gate, compare, errors, history, calib, feedback."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from sup_assistant.llm import make_llm
from sup_evals import calibration, compare, errors, feedback, gate, history
from sup_evals.dataset import load
from sup_evals.grade import grade_file, read_run, summary_table
from sup_evals.judge import Judge, PairwiseJudge, load_rubric
from sup_evals.suite import SuiteConfig, build_judges, run_suite, stratified_subset


def add_parsers(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    s = sub.add_parser("suite", help="run + grade the golden set with eval.yaml settings")
    s.add_argument("--config", default="eval.yaml")
    s.add_argument("--out", required=True, help="output prefix, e.g. results/pr")
    s.add_argument("--model")
    s.add_argument("--prompt", dest="prompt_version")
    s.add_argument("--judge-model")
    s.add_argument("--no-judges", action="store_true")
    s.add_argument("--limit", type=int)
    s.add_argument("--task", action="append", choices=["rag", "tools", "extract"])
    s.add_argument("--history", metavar="LABEL", help="also append a summary to results/history")

    g = sub.add_parser("grade", help="grade an existing run file")
    g.add_argument("run")
    g.add_argument("--out")
    g.add_argument("--config", default="eval.yaml")
    g.add_argument("--no-judges", action="store_true")
    g.add_argument("--judge-model")
    g.add_argument("--judge-subset", type=int)

    gt = sub.add_parser("gate", help="compare a PR graded result with the baseline")
    gt.add_argument("--base", default="baselines/main.graded.json")
    gt.add_argument("--pr", required=True)
    gt.add_argument("--rules", default="gate.yaml")
    gt.add_argument("--comment", help="write the PR comment markdown here")
    gt.add_argument("--history", metavar="LABEL")

    c = sub.add_parser("compare", help="model x prompt matrix")
    c.add_argument("--models", nargs="+", required=True)
    c.add_argument("--prompts", nargs="+", default=["v1", "v2"])
    c.add_argument("--out", default="results/compare")
    c.add_argument("--config", default="eval.yaml")
    c.add_argument("--report-only", action="store_true", help="only rebuild the report from existing files")
    c.add_argument("--no-judges", action="store_true")
    c.add_argument("--limit", type=int)

    e = sub.add_parser("errors", help="error analysis of a graded result")
    e.add_argument("graded")
    e.add_argument("-n", type=int, default=10)
    e.add_argument("--out")

    h = sub.add_parser("history", help="append a graded result's summary to results/history")
    h.add_argument("graded")
    h.add_argument("--label", default="")

    cal = sub.add_parser("calib", help="judge calibration")
    cal.add_argument("action", choices=["sample", "label", "judge", "bias", "report"])
    cal.add_argument("--graded", help="graded result to sample items from (sample)")
    cal.add_argument("--other-run", help="second run (e.g. prompt v1) for position-bias pairs (bias)")
    cal.add_argument("--n", type=int, default=100)
    cal.add_argument("--friend-n", type=int, default=50)
    cal.add_argument("--rater", default="me")
    cal.add_argument("--friend-subset", action="store_true")
    cal.add_argument("--rubric-version", default="v2")
    cal.add_argument("--judge-model")
    cal.add_argument("--bias-n", type=int, default=30)
    cal.add_argument("--dir", default="calibration")
    cal.add_argument("--config", default="eval.yaml")

    fb = sub.add_parser("feedback", help="production flags -> review -> new dataset version")
    fb.add_argument("action", choices=["pull", "review", "promote", "status"])
    fb.add_argument("--to", help="new version (promote)")
    fb.add_argument("--from", dest="base", help="base version (promote)")


def _cfg(args: argparse.Namespace, **over: object) -> SuiteConfig:
    return SuiteConfig.load(Path(args.config), **over)


def cmd_suite(args: argparse.Namespace) -> int:
    cfg = _cfg(args, model=args.model, prompt_version=args.prompt_version, judge_model=args.judge_model)
    result = run_suite(cfg, Path(args.out), judges=not args.no_judges, limit=args.limit, tasks=args.task)
    print(summary_table(result))
    ops = result["summary"]["ops"]
    print(f"\np95 latency {ops.get('p95_ms', 0) / 1000:.1f}s; cost/1k ${ops.get('cost_per_1k_usd', 0):.2f}")
    print(f"-> {args.out}.graded.json")
    if args.history:
        print(f"history -> {history.add(result, args.history)}")
    return 0


def cmd_grade(args: argparse.Namespace) -> int:
    run = Path(args.run)
    out = Path(args.out) if args.out else run.with_name(run.name.replace(".run.jsonl", "") + ".graded.json")
    judges, subset = None, None
    if not args.no_judges:
        cfg = _cfg(args, judge_model=args.judge_model, judge_subset=args.judge_subset)
        judges = build_judges(cfg)
        header, rows = read_run(run)
        cases = [c for c in load(header["dataset_version"]) if c.id in {r["case_id"] for r in rows}]
        subset = stratified_subset(cases, cfg.judge_subset)
    result = grade_file(run, out, judges, judge_ids=subset)
    print(summary_table(result))
    print(f"-> {out}")
    return 0


def cmd_gate(args: argparse.Namespace) -> int:
    res = gate.run_gate(Path(args.base), Path(args.pr), Path(args.rules))
    md = res.markdown()
    print(md)
    if args.comment:
        Path(args.comment).write_text(md, encoding="utf-8")
    if args.history:
        history.add(json.loads(Path(args.pr).read_text(encoding="utf-8")), args.history, gate_passed=res.passed)
    return 0 if res.passed else 1


def cmd_compare(args: argparse.Namespace) -> int:
    out = Path(args.out)
    if args.report_only:
        paths = sorted(out.glob("*.graded.json"))
    else:
        paths = compare.run_matrix(
            _cfg(args), args.models, args.prompts, out, judges=not args.no_judges, limit=args.limit
        )
    md = compare.report(paths)
    (out / "comparison.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


def cmd_errors(args: argparse.Namespace) -> int:
    result = json.loads(Path(args.graded).read_text(encoding="utf-8"))
    cases = {c.id: c for c in load(result["header"]["dataset_version"])}
    md = errors.report(result, cases, args.n)
    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")
    print(md)
    return 0


def _judges_for(args: argparse.Namespace) -> dict[str, Judge]:
    cfg = _cfg(args)
    llm = make_llm(args.judge_model or cfg.judge_model)
    return {r: Judge(llm, load_rubric(r, args.rubric_version)) for r in calibration.CALIB_RUBRICS}


def cmd_calib(args: argparse.Namespace) -> int:
    d = Path(args.dir)
    items_path = d / "items.jsonl"
    if args.action == "sample":
        if not args.graded:
            sys.exit("sample needs --graded")
        graded = json.loads(Path(args.graded).read_text(encoding="utf-8"))
        _, rows = read_run(Path(graded["header"]["run_file"]))
        cases = {c.id: c for c in load(graded["header"]["dataset_version"])}
        items = calibration.sample_items(graded, {r["case_id"]: r for r in rows}, cases, args.n, args.friend_n)
        calibration.write_items(items, items_path)
        print(f"{len(items)} items ({sum(i['friend'] for i in items)} in the friend subset) -> {items_path}")
        return 0
    items = calibration.read_items(items_path)
    if args.action == "label":
        todo = [i for i in items if i["friend"]] if args.friend_subset else items
        texts = {r: load_rubric(r, "v2").text for r in calibration.CALIB_RUBRICS}
        n = calibration.label_interactive(todo, d / "labels" / f"{args.rater}.csv", texts)
        print(f"{n} labels written")
        return 0
    judges = _judges_for(args)
    if args.action == "judge":
        scores = asyncio.run(calibration.judge_items(items, judges))
        out = d / f"judge-{args.rubric_version}.csv"
        calibration.write_judge_csv(scores, out)
        print(f"{len(scores)} judge scores -> {out}")
        return 0
    if args.action == "bias":
        other = None
        if args.other_run:
            _, rows = read_run(Path(args.other_run))
            other = {r["case_id"]: r["response"]["output"] for r in rows}
        llm = next(iter(judges.values())).llm
        pj = PairwiseJudge(llm, load_rubric("pairwise", args.rubric_version))
        res = calibration.run_bias(items, judges, pj, calibration.pairs_from_items(items, other), args.bias_n)
        out = d / f"bias-{args.rubric_version}.json"
        out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2))
        return 0
    md, data = calibration.report(d)
    Path("results").mkdir(exist_ok=True)
    Path("results/calibration.md").write_text(md, encoding="utf-8")
    Path("results/calibration.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(md)
    return 0


def cmd_feedback(args: argparse.Namespace) -> int:
    if args.action == "pull":
        n = feedback.pull(feedback.default_store())
        print(f"{n} new flags queued -> {feedback.REVIEW_DIR / feedback.QUEUE}")
    elif args.action == "status":
        print(f"{len(feedback.pending())} flags pending review")
    elif args.action == "review":
        print(f"{feedback.review_interactive()} flags reviewed")
    elif args.action == "promote":
        if not (args.to and args.base):
            sys.exit("promote needs --to and --from")
        m = feedback.promote(args.to, args.base)
        print(f"{args.to}: {m['n_cases']} cases, hash {m['dataset_hash']}")
    return 0


HANDLERS = {
    "suite": cmd_suite,
    "grade": cmd_grade,
    "gate": cmd_gate,
    "compare": cmd_compare,
    "errors": cmd_errors,
    "history": lambda a: cmd_history(a),
    "calib": cmd_calib,
    "feedback": cmd_feedback,
}


def cmd_history(args: argparse.Namespace) -> int:
    print(history.add(json.loads(Path(args.graded).read_text(encoding="utf-8")), args.label))
    return 0
