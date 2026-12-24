"""Measure the optional second reading of figures on recorded answers, with the app's own model.

    uv run python eval/recheck_eval.py dev|test

The answers are the ones RAGAS scored (eval/ragas/answers.jsonl). Real mistakes are rare, so each
right answer is also given a wrong twin where possible: one figure is swapped for its neighbour in
the same table row, which is usually the figure of another year. "test" covers the test and fresh
questions; the prompt was written on "dev" only.
"""

from __future__ import annotations

import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from typing import Any

from finrag.config import Settings
from finrag.engine import format_passages
from finrag.evaluation.dataset import load_golden
from finrag.evaluation.metrics import answer_is_correct, wilson_interval
from finrag.index import Index, manifest_for
from finrag.llm import OpenAICompatibleModel
from finrag.recheck import disputed_figures
from finrag.schema import Hit
from finrag.verify import unsupported_numbers

HERE = Path(__file__).parent
FIGURE = re.compile(r"(?<![\d.,])\d{1,3}(?:,\d{3})+(?![\d,]|\.\d)|(?<![\d.,])\d+\.\d+(?![\d,])")


def swap_figure(answer: str, passages: list[str]) -> tuple[str, str] | None:
    """Replace the first figure that has a neighbour of the same form in its table row."""
    for figure in FIGURE.findall(answer):
        for line in "\n".join(passages).splitlines():
            row = FIGURE.findall(line)
            if figure not in row:
                continue
            at = row.index(figure)
            for other in [*row[at + 1 :], *reversed(row[:at])]:
                if ("," in other) == ("," in figure) and other not in answer:
                    return answer.replace(figure, other), f"{figure} -> {other}"
    return None


def load_cases(split: str, index: Index) -> list[dict[str, Any]]:
    golden = {q.id: q for q in load_golden(HERE / "golden.jsonl")}
    chunks = {chunk.id: chunk for chunk in index.chunks}
    cases = []
    for line in (HERE / "ragas" / "answers.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        question = golden[row["id"]]
        if row["abstained"] or (question.split == "dev") != (split == "dev"):
            continue
        hits = [Hit(chunks[i], 0.0) for i in row["contexts"]]
        case = {"id": row["id"], "question": row["question"], "hits": hits}
        right = answer_is_correct(question, row["answer"], abstained=False)
        cases.append(case | {"kind": "right" if right else "wrong", "answer": row["answer"]})
        twin = swap_figure(row["answer"], [hit.chunk.text for hit in hits]) if right else None
        if twin and not answer_is_correct(question, twin[0], abstained=False):
            cases.append(case | {"kind": "swapped", "answer": twin[0], "swap": twin[1]})
    return cases


def main(split: str) -> None:
    settings = Settings()
    llm = OpenAICompatibleModel(settings)
    cases = load_cases(split, Index.load(settings.index_dir, manifest_for(settings)))

    def check(case: dict[str, Any]) -> list[tuple[str, str | None]] | None:
        passages = format_passages(case["hits"])
        try:
            return disputed_figures(llm, passages, case["question"], case["answer"])
        except ValueError:
            return None

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(check, cases))
    seconds = []  # timed one at a time, as a single user would see it
    for case in cases[:: max(1, len(cases) // 6)]:
        start = time.perf_counter()
        check(case)
        seconds.append(time.perf_counter() - start)

    report: dict[str, Any] = {
        "model": settings.llm_model,
        "split": split,
        "median_seconds": round(median(seconds), 1),
        "unreadable_replies": [c["id"] for c, r in zip(cases, results, strict=True) if r is None],
    }
    for kind in ("wrong", "swapped", "right"):
        rows = [(c, r) for c, r in zip(cases, results, strict=True) if c["kind"] == kind]
        flagged = sum(bool(r) for _, r in rows)
        texts = [[h.chunk.text for h in c["hits"]] for c, _ in rows]
        by_figure = sum(
            bool(unsupported_numbers(c["answer"], c["question"], t))
            for (c, _), t in zip(rows, texts, strict=True)
        )
        low, high = wilson_interval(flagged, len(rows))
        report[kind] = {
            "flagged": f"{flagged}/{len(rows)}",
            "interval_95": [round(low, 2), round(high, 2)],
            "flagged_by_figure_check": f"{by_figure}/{len(rows)}",
        }
    report["cases"] = [
        {k: c[k] for k in ("id", "kind", "answer", "swap") if k in c} | {"disputed": r}
        for c, r in zip(cases, results, strict=True)
    ]
    out = HERE / "results" / f"recheck-{split}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}, indent=2))
    for case in report["cases"]:
        if (case["kind"] == "right") == bool(case["disputed"]):
            print(case["kind"], case["id"], case.get("swap", ""), case["disputed"] or "")


if __name__ == "__main__":
    main(sys.argv[1])
