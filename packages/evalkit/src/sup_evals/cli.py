"""sup-evals CLI.

sup-evals dataset validate --version v1 [--corpus data/corpus/fastapi-0.115.0]
sup-evals dataset stats    --version v1
sup-evals dataset manifest --version v1 [--check] [--note "..."]
sup-evals dataset new-version v2 --from v1 --note "add 12 production cases"
sup-evals dataset draft    --version v1 --task rag --slice edge -n 10 [--model ...]
sup-evals dataset promote  --version v1 --task rag
sup-evals run --version v1 --model anthropic:claude-haiku-5-5@low --prompt v2 [--task rag] [--limit 20]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

from sup_assistant import corpus
from sup_assistant.assistant import Assistant
from sup_assistant.llm import make_llm
from sup_assistant.retrieval import BM25Retriever
from sup_evals import commands, dataset, draft, manifest
from sup_evals.run import run_cases, write_run

DRAFT_MODEL = "anthropic:claude-sonnet-5-5"


def _default_corpus() -> Path:
    return corpus.corpus_dir(corpus.DEFAULT_TAG, corpus.DEFAULT_ROOT)


def cmd_dataset(args: argparse.Namespace) -> int:
    if args.action == "validate":
        cases = dataset.load(args.version)
        croot = Path(args.corpus) if args.corpus else _default_corpus()
        docs = corpus.list_docs(croot) if croot.exists() else None
        rep = dataset.validate(cases, docs)
        for w in rep.warnings:
            print(f"warning: {w}")
        for e in rep.errors:
            print(f"ERROR: {e}")
        note = "" if docs is not None else " (corpus not fetched: gold_docs not checked)"
        print(f"{len(cases)} cases, {len(rep.errors)} errors, {len(rep.warnings)} warnings{note}")
        return 0 if rep.ok else 1
    if args.action == "stats":
        print(json.dumps(manifest.build(args.version), indent=2))
        return 0
    if args.action == "manifest":
        if args.check:
            diffs = manifest.check(args.version)
            for d in diffs:
                print(f"STALE: {d}")
            if diffs:
                print("Run `sup-evals dataset manifest --version <v> --note '...'` and commit the result.")
            return 1 if diffs else 0
        m = manifest.write(args.version, note=args.note)
        print(f"{args.version}: {m['n_cases']} cases, hash {m['dataset_hash']}")
        return 0
    if args.action == "new-version":
        m = manifest.new_version(args.version, args.base, args.note or "new version")
        print(f"{args.version}: {m['n_cases']} cases, hash {m['dataset_hash']}")
        return 0
    if args.action == "draft":
        chunks = None
        if args.task == "rag":
            croot = Path(args.corpus) if args.corpus else _default_corpus()
            if not croot.exists():
                sys.exit("rag drafts need the corpus: run `sup-assistant fetch-corpus` first")
            chunks = [c for c in corpus.load_chunks(croot) if len(c.text) > 400]
        good, bad = asyncio.run(
            draft.draft(make_llm(args.model), args.version, args.task, args.slice, args.n, chunks, args.seed)
        )
        for b in bad:
            print(f"rejected: {b}")
        path = draft.append_drafts(args.task, good)
        print(f'{len(good)} drafts appended to {path}. Review them, set "review": "approved", then promote.')
        return 0
    if args.action == "promote":
        n, left = draft.promote(args.version, args.task)
        print(f"promoted {n} cases into {args.version}/{dataset.TASK_FILES[args.task]}; {left} drafts left")
        if n:
            print("Now run: sup-evals dataset manifest --version", args.version, '--note "..."')
        return 0
    return 2


def cmd_run(args: argparse.Namespace) -> int:
    tasks = [args.task] if args.task else list(dataset.TASK_FILES)
    cases = dataset.load(args.version, tasks=tasks)
    if args.slice:
        cases = [c for c in cases if c.slice == args.slice]
    cases = cases[: args.limit] if args.limit else cases
    retriever = None
    if any(c.task == "rag" for c in cases):
        croot = Path(args.corpus) if args.corpus else _default_corpus()
        if not croot.exists():
            sys.exit("rag cases need the corpus: run `sup-assistant fetch-corpus` first")
        retriever = BM25Retriever(corpus.load_chunks(croot))
    bot = Assistant(make_llm(args.model), prompt_version=args.prompt, retriever=retriever)
    rows = asyncio.run(run_cases(bot, cases, concurrency=args.concurrency))
    out = Path(args.out) if args.out else Path(f"results/raw/{int(time.time())}-{args.prompt}.jsonl")
    write_run(out, args.version, bot, rows)
    errors = sum(1 for r in rows if r["response"]["error"])
    cached = sum(1 for r in rows if r["cached"])
    print(f"{len(rows)} cases ({cached} cached, {errors} errors) -> {out}")
    return 0


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="sup-evals")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("dataset")
    d.add_argument("action", choices=["validate", "stats", "manifest", "new-version", "draft", "promote"])
    d.add_argument("version", nargs="?")
    d.add_argument("--version", dest="version_opt")
    d.add_argument("--from", dest="base")
    d.add_argument("--note")
    d.add_argument("--check", action="store_true")
    d.add_argument("--corpus")
    d.add_argument("--task", choices=list(dataset.TASK_FILES))
    d.add_argument("--slice", choices=list(dataset.TARGET_MIX))
    d.add_argument("-n", type=int, default=10)
    d.add_argument("--model", default=DRAFT_MODEL)
    d.add_argument("--seed", type=int)

    r = sub.add_parser("run")
    r.add_argument("--version", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--prompt", default="v2")
    r.add_argument("--task", choices=list(dataset.TASK_FILES))
    r.add_argument("--slice", choices=list(dataset.TARGET_MIX))
    r.add_argument("--limit", type=int)
    r.add_argument("--concurrency", type=int, default=4)
    r.add_argument("--corpus")
    r.add_argument("--out")

    commands.add_parsers(sub)

    args = p.parse_args(argv)
    if args.cmd in commands.HANDLERS:
        sys.exit(commands.HANDLERS[args.cmd](args))
    if args.cmd == "dataset":
        args.version = args.version_opt or args.version
        if not args.version:
            p.error("dataset needs a version (positional or --version)")
        if args.action in ("draft", "promote") and not args.task:
            p.error(f"{args.action} needs --task")
        if args.action == "draft" and not args.slice:
            p.error("draft needs --slice")
        if args.action == "new-version" and not args.base:
            p.error("new-version needs --from")
        sys.exit(cmd_dataset(args))
    sys.exit(cmd_run(args))


if __name__ == "__main__":
    main()
