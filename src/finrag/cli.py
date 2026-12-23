"""Command line entry point: ``finrag ingest | search | ask | serve | eval``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from finrag.config import Settings
from finrag.engine import ABSTAIN, Engine
from finrag.index import IndexNotReadyError, build_index
from finrag.llm import LLMError
from finrag.models import LocalEmbedder
from finrag.schema import Hit


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="finrag", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("ingest", help="build the search index from the PDFs")
    for name, text in (("search", "show matching passages, no LLM"), ("ask", "answer a question")):
        command = commands.add_parser(name, help=text)
        command.add_argument("question")
    serve = commands.add_parser("serve", help="start the web interface")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=7860)
    evaluate = commands.add_parser("eval", help="measure retrieval, and answers if asked")
    evaluate.add_argument("--answers", action="store_true", help="also score answers (needs LLM)")
    evaluate.add_argument("--split", choices=["dev", "test", "fresh"], default="test")
    evaluate.add_argument("--golden", type=Path, default=Path("eval/golden.jsonl"))
    evaluate.add_argument("--out", type=Path, default=Path("eval/results"))
    return parser


def _print_hits(hits: list[Hit]) -> None:
    for number, hit in enumerate(hits, start=1):
        print(f"[{number}] {hit.chunk.source}, page {hit.chunk.page}\n{hit.chunk.text}\n")


def run(args: argparse.Namespace, settings: Settings) -> None:
    if args.command == "ingest":
        index = build_index(settings, LocalEmbedder(settings.embedding_model))
        print(f"Indexed {len(index.chunks)} chunks from {len(index.titles)} reports.")
        return

    engine = Engine.from_settings(settings)
    if args.command == "search":
        _print_hits(engine.search(args.question))
    elif args.command == "ask":
        answer = engine.ask(args.question)
        text = "The reports do not contain this." if answer.text == ABSTAIN else answer.text
        print(text)
        for number in answer.cited:
            chunk = answer.hits[number - 1].chunk
            print(f"  [{number}] {chunk.source}, page {chunk.page}")
        for warning in answer.warnings:
            print(f"  Check: {warning}")
    elif args.command == "serve":
        from finrag.ui import launch

        launch(engine, args.host, args.port)
    elif args.command == "eval":
        from finrag.evaluation.run import run_evaluation

        run_evaluation(engine, args.golden, args.split, args.out, with_answers=args.answers)


def main() -> None:
    try:
        run(_parser().parse_args(), Settings())
    except (IndexNotReadyError, LLMError) as error:
        sys.exit(f"finrag: {error}")
