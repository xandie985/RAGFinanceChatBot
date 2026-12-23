"""Run the evaluation and write a Markdown report plus per-question JSON."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, median
from typing import Any

from finrag.engine import Engine
from finrag.evaluation.dataset import GoldenQuestion, load_golden
from finrag.evaluation.metrics import (
    answer_is_correct,
    bootstrap_difference,
    groups_covered,
    retrieval_scores,
    wilson_interval,
)
from finrag.index import Index
from finrag.retrieve import RetrievalConfig, Retriever
from finrag.schema import Hit

ANSWER_WORKERS = 4
METRICS = ("recall", "complete", "mrr", "ndcg")
BASELINE = "Dense only"
FULL = "Hybrid + routing + rerank"
FINAL = "Same, 5 passages per company"

# Name, whether chunks carry the company header, and which stages run.
ABLATION: list[tuple[str, bool, RetrievalConfig]] = [
    (BASELINE, False, RetrievalConfig("dense", route=False, rerank=False)),
    ("Dense + header", True, RetrievalConfig("dense", route=False, rerank=False)),
    ("BM25 + header", True, RetrievalConfig("bm25", route=False, rerank=False)),
    ("Hybrid", True, RetrievalConfig("hybrid", route=False, rerank=False)),
    ("Hybrid + rerank", True, RetrievalConfig("hybrid", route=False, rerank=True)),
    (
        "Hybrid + routing",
        True,
        RetrievalConfig("hybrid", route=True, rerank=False, k_per_company=False),
    ),
    (FULL, True, RetrievalConfig("hybrid", route=True, rerank=True, k_per_company=False)),
    (FINAL, True, RetrievalConfig()),
]

Scores = dict[str, dict[str, float]]  # question id -> metric -> value


def run_evaluation(
    engine: Engine, golden: Path, split: str, out: Path, *, with_answers: bool
) -> None:
    questions = [q for q in load_golden(golden) if q.split == split]
    out.mkdir(parents=True, exist_ok=True)

    plain = Index.build(engine.index.chunks, engine.embedder, with_context=False)
    retrievers = {
        True: engine.retriever,
        False: Retriever(plain, engine.embedder, engine.reranker, engine.settings.candidates),
    }

    def searcher(header: bool, config: RetrievalConfig) -> Callable[[str], list[Hit]]:
        return lambda question: retrievers[header].search(question, engine.settings.top_k, config)

    searchers = {name: searcher(header, config) for name, header, config in ABLATION}
    retrieval, latency = _evaluate_retrieval(questions, searchers)
    _write(out / f"retrieval-{split}", _retrieval_report(questions, retrieval, latency), retrieval)

    if with_answers:
        answers = {
            name: _evaluate_answers(engine, questions, searchers[name])
            for name in (BASELINE, FULL, FINAL)
        }
        _write(out / f"answers-{split}", _answer_report(engine, answers), answers)


def _evaluate_retrieval(
    questions: Sequence[GoldenQuestion], searchers: dict[str, Callable[[str], list[Hit]]]
) -> tuple[dict[str, Scores], dict[str, float]]:
    answerable = [q for q in questions if q.type != "unanswerable"]
    results: dict[str, Scores] = {}
    latency: dict[str, float] = {}
    for name, search in searchers.items():
        search("warm up")
        scores, times = {}, []
        for question in answerable:
            start = time.perf_counter()
            hits = search(question.question)
            times.append(time.perf_counter() - start)
            scores[question.id] = retrieval_scores(question, [hit.chunk for hit in hits])
        results[name] = scores
        latency[name] = median(times) * 1000
    return results, latency


def _evaluate_answers(
    engine: Engine, questions: Sequence[GoldenQuestion], search: Callable[[str], list[Hit]]
) -> list[dict[str, Any]]:
    # Search runs one at a time (one shared model); generation is only waiting on a server.
    found = [search(question.question) for question in questions]

    def evaluate(question: GoldenQuestion, hits: list[Hit]) -> dict[str, Any]:
        answer = engine.answer(question.question, hits)
        cited = [hits[n - 1].chunk for n in answer.cited]
        return {
            "id": question.id,
            "type": question.type,
            "question": question.question,
            "expected": question.answer,
            "answer": answer.text,
            "abstained": answer.abstained,
            "correct": answer_is_correct(question, answer.text, answer.abstained),
            "evidence_retrieved": bool(question.evidence)
            and retrieval_scores(question, [h.chunk for h in hits])["complete"] == 1.0,
            "cites_evidence": any(groups_covered(question, chunk) for chunk in cited),
            "warnings": answer.warnings,
        }

    with ThreadPoolExecutor(ANSWER_WORKERS) as pool:
        return list(pool.map(evaluate, questions, found))


def _retrieval_report(
    questions: Sequence[GoldenQuestion], results: dict[str, Scores], latency: dict[str, float]
) -> str:
    types = {q.id: q.type for q in questions if q.type != "unanswerable"}
    base = results[BASELINE]

    lines = [
        f"### Retrieval, {len(types)} answerable questions",
        "",
        "| Pipeline | Recall@5 | All evidence@5 | MRR | nDCG@5 "
        "| Recall change vs baseline (95% CI) | Median ms |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, scores in results.items():
        cells = [f"{mean(s[metric] for s in scores.values()):.2f}" for metric in METRICS]
        change = "baseline"
        if name != BASELINE:
            delta, low, high = bootstrap_difference(
                [base[i]["recall"] for i in types], [scores[i]["recall"] for i in types]
            )
            change = f"{delta:+.2f} ({low:+.2f} to {high:+.2f})"
        lines.append(f"| {name} | {' | '.join(cells)} | {change} | {latency[name]:.0f} |")

    kinds = sorted(set(types.values()))
    counts = [f"{kind} (n={sum(t == kind for t in types.values())})" for kind in kinds]
    lines += ["", "Recall@5 by question type:", "", f"| Pipeline | {' | '.join(counts)} |"]
    lines.append("|---" * (len(kinds) + 1) + "|")
    for name, scores in results.items():
        cells = [f"{mean(scores[i]['recall'] for i in types if types[i] == k):.2f}" for k in kinds]
        lines.append(f"| {name} | {' | '.join(cells)} |")
    return "\n".join(lines) + "\n"


def _answer_report(engine: Engine, results: dict[str, list[dict[str, Any]]]) -> str:
    lines = [
        f"### Answers, model `{engine.settings.llm_model}`, temperature 0",
        "",
        "| Pipeline | Correct when answerable (95% CI) | Abstained when unanswerable (95% CI) "
        "| Wrongly abstained | Correct answers citing the evidence | Answers flagged |",
        "|---|---|---|---|---|---|",
    ]
    for name, rows in results.items():
        answerable = [r for r in rows if r["type"] != "unanswerable"]
        unanswerable = [r for r in rows if r["type"] == "unanswerable"]
        correct = [r for r in answerable if r["correct"]]
        cells = [
            _rate(len(correct), len(answerable)),
            _rate(sum(r["correct"] for r in unanswerable), len(unanswerable)),
            f"{sum(r['abstained'] for r in answerable)}/{len(answerable)}",
            f"{sum(r['cites_evidence'] for r in correct)}/{len(correct)}",
            f"{sum(bool(r['warnings']) for r in rows)}/{len(rows)}",
        ]
        lines.append(f"| {name} | {' | '.join(cells)} |")
    return "\n".join(lines) + "\n"


def _rate(successes: int, total: int) -> str:
    if total == 0:
        return "none asked"
    low, high = wilson_interval(successes, total)
    share = successes / total
    return f"{successes}/{total} = {share:.0%} ({low:.0%} to {high:.0%})"


def _write(stem: Path, report: str, data: object) -> None:
    stem.with_suffix(".md").write_text(report, encoding="utf-8")
    stem.with_suffix(".json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(report)
