"""sup-assistant CLI.

sup-assistant fetch-corpus [--tag 0.115.0]
sup-assistant ask "How do I declare an optional query parameter?" [--task rag] [--model ...] [--prompt v2]
sup-assistant search "optional query parameter"     # retrieval only, no LLM
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from sup_assistant import corpus
from sup_assistant.assistant import Assistant
from sup_assistant.llm import make_llm
from sup_assistant.retrieval import BM25Retriever
from sup_assistant.router import route
from sup_assistant.tracing import setup_tracing

DEFAULT_MODEL = "anthropic:claude-haiku-5-5@low"


def _retriever(args: argparse.Namespace) -> BM25Retriever:
    root = corpus.corpus_dir(args.tag, Path(args.corpus_root))
    if not root.exists():
        sys.exit(f"corpus not found at {root}; run `sup-assistant fetch-corpus` first")
    return BM25Retriever(corpus.load_chunks(root))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="sup-assistant")
    p.add_argument("--tag", default=corpus.DEFAULT_TAG)
    p.add_argument("--corpus-root", default=str(corpus.DEFAULT_ROOT))
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("fetch-corpus", help="sparse-clone the FastAPI docs at --tag")

    s = sub.add_parser("search", help="retrieval only")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=5)

    a = sub.add_parser("ask")
    a.add_argument("text")
    a.add_argument("--task", choices=["rag", "tools", "extract"])
    a.add_argument("--model", default=DEFAULT_MODEL)
    a.add_argument("--prompt", default="v2")
    args = p.parse_args(argv)

    if args.cmd == "fetch-corpus":
        dest = corpus.fetch(args.tag, Path(args.corpus_root))
        print((dest / "corpus.json").read_text(encoding="utf-8"))
    elif args.cmd == "search":
        for h in _retriever(args).search(args.query, args.k):
            print(f"{h.score:8.3f}  {h.id}")
    elif args.cmd == "ask":
        setup_tracing()
        task = args.task or route(args.text)
        retriever = _retriever(args) if task == "rag" else None
        bot = Assistant(make_llm(args.model), prompt_version=args.prompt, retriever=retriever)
        resp = asyncio.run(bot.run(task, args.text))
        print(json.dumps(resp.model_dump(exclude={"retrieved_context"}), indent=2, default=str))


if __name__ == "__main__":
    main()
