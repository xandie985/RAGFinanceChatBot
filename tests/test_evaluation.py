from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from conftest import make_chunk
from finrag.evaluation.dataset import GoldenQuestion, find_bad_quotes, load_golden, squash
from finrag.evaluation.metrics import (
    answer_is_correct,
    bootstrap_difference,
    groups_covered,
    retrieval_scores,
    wilson_interval,
)


def record(**changes: Any) -> dict[str, Any]:
    """A two-fact question: revenue (printed on two pages) and headcount."""
    base = {
        "id": "q1",
        "company": "alphabet",
        "type": "multi",
        "question": "Revenue and headcount?",
        "answer": "$307.4 billion and 182,502",
        "answer_values": [["307,394", "307.4"], ["182,502"]],
        "evidence": [
            [
                {"source": "a.pdf", "page": 1, "quote": "Revenues 307,394"},
                {"source": "a.pdf", "page": 5, "quote": "Total 307,394"},
            ],
            [{"source": "a.pdf", "page": 2, "quote": "182,502 employees"}],
        ],
    }
    return base | changes


QUESTION = GoldenQuestion.model_validate(record())
UNANSWERABLE = GoldenQuestion.model_validate(
    record(type="unanswerable", company="none", evidence=[], answer_values=[])
)
REVENUE = make_chunk("a.pdf", 1, "Revenues\n307, 394")
HEADCOUNT = make_chunk("a.pdf", 2, "had 182,502 employees")
NOISE = make_chunk("a.pdf", 3, "nothing useful")


@pytest.mark.parametrize(
    "changes",
    [
        {"evidence": []},
        {"answer_values": []},
        {"type": "unanswerable"},
        {"type": "unanswerable", "evidence": []},
        {"type": "trivia"},
        {"company": "tesla"},
        {"split": "train"},
        {"notes": "extra field"},
    ],
    ids=str,
)
def test_schema_rejects_inconsistent_questions(changes: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        GoldenQuestion.model_validate(record(**changes))


def test_golden_file_skips_blank_lines(tmp_path: Path) -> None:
    path = tmp_path / "g.jsonl"
    path.write_text(f"{json.dumps(record())}\n\n{json.dumps(record(id='q2'))}\n")
    assert [(q.id, q.split) for q in load_golden(path)] == [("q1", "test"), ("q2", "test")]


def test_golden_file_rejects_duplicate_ids(tmp_path: Path) -> None:
    path = tmp_path / "g.jsonl"
    path.write_text(f"{json.dumps(record())}\n{json.dumps(record())}\n")
    with pytest.raises(ValueError, match="Duplicate"):
        load_golden(path)


def test_quotes_match_despite_extraction_whitespace() -> None:
    pages = {
        ("a.pdf", 1): "Reve nues 30 7,394",
        ("a.pdf", 5): "Total\n307,394",
        ("a.pdf", 2): "182,502   employees",
    }
    assert find_bad_quotes([QUESTION], pages) == []


def test_wrong_quote_and_wrong_page_are_reported() -> None:
    pages = {("a.pdf", 1): "Revenues 307,394", ("a.pdf", 5): "Total 999"}
    assert find_bad_quotes([QUESTION], pages) == [
        "q1: quote not on a.pdf p.5",
        "q1: no such page a.pdf p.2",
    ]


def test_squash_removes_all_whitespace() -> None:
    assert squash(" 1 2\n3\t4\u00a0") == "1234"


@pytest.mark.parametrize(
    ("chunk", "covered"),
    [
        (REVENUE, {0}),
        (HEADCOUNT, {1}),
        (make_chunk("a.pdf", 5, "revenue was 307.4 billion"), {0}),
        (make_chunk("a.pdf", 1, "right page, wrong passage"), set()),
        (make_chunk("a.pdf", 3, "Revenues 307,394"), set()),
        (make_chunk("b.pdf", 1, "Revenues 307,394"), set()),
    ],
    ids=["quote", "other group", "value only", "page only", "wrong page", "wrong report"],
)
def test_evidence_needs_both_the_page_and_the_content(chunk: Any, covered: set[int]) -> None:
    assert groups_covered(QUESTION, chunk) == covered


def scores(recall: float, complete: float, mrr: float, ndcg: float) -> dict[str, Any]:
    values = {"recall": recall, "complete": complete, "mrr": mrr, "ndcg": ndcg}
    return {name: pytest.approx(value) for name, value in values.items()}


IDEAL = 1 + 1 / math.log2(3)


@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        ([REVENUE, HEADCOUNT], scores(1, 1, 1, 1)),
        ([NOISE, REVENUE], scores(0.5, 0, 0.5, (1 / math.log2(3)) / IDEAL)),
        ([NOISE, REVENUE, HEADCOUNT], scores(1, 1, 0.5, (1 / math.log2(3) + 0.5) / IDEAL)),
        ([REVENUE, REVENUE], scores(0.5, 0, 1, 1 / IDEAL)),
        ([NOISE, NOISE], scores(0, 0, 0, 0)),
        ([], scores(0, 0, 0, 0)),
    ],
    ids=["perfect", "one at rank 2", "both late", "repeat earns nothing", "miss", "empty"],
)
def test_retrieval_scores_match_hand_computed_values(
    chunks: list[Any], expected: dict[str, Any]
) -> None:
    assert retrieval_scores(QUESTION, chunks) == expected


def test_ndcg_stays_at_one_when_one_chunk_holds_both_facts() -> None:
    both = record()["evidence"]
    both[1][0]["page"] = 1
    question = GoldenQuestion.model_validate(record(evidence=both))
    chunk = make_chunk("a.pdf", 1, "Revenues 307,394 and 182,502 employees")
    assert retrieval_scores(question, [chunk, NOISE]) == scores(1, 1, 1, 1)


@pytest.mark.parametrize(
    ("answer", "abstained", "correct"),
    [
        ("$307.4 billion, 182,502 staff", False, True),
        ("307,394 million and 182,502", False, True),
        ("$307.394 billion and 182,502", False, True),
        ("$307.395 billion and 182,502", False, False),
        ("$307.4 billion", False, False),
        ("182,502", False, False),
        ("307.4 and 182,502", True, False),
    ],
)
def test_answer_needs_every_value_group(answer: str, abstained: bool, correct: bool) -> None:
    assert answer_is_correct(QUESTION, answer, abstained) is correct


@pytest.mark.parametrize("abstained", [True, False])
def test_unanswerable_is_correct_only_when_abstaining(abstained: bool) -> None:
    assert answer_is_correct(UNANSWERABLE, "text", abstained) is abstained


def test_bootstrap_of_a_constant_gain_is_exact() -> None:
    assert bootstrap_difference([0, 0.5, 0.25], [0.5, 1, 0.75]) == (0.5, 0.5, 0.5)


def test_bootstrap_interval_brackets_the_mean_and_is_reproducible() -> None:
    baseline, variant = [0.0] * 40, [1.0] * 10 + [0.0] * 30
    mean, low, high = bootstrap_difference(baseline, variant)
    assert mean == 0.25
    assert 0 < low < mean < high < 0.5
    assert bootstrap_difference(baseline, variant) == (mean, low, high)


def test_bootstrap_sign_is_variant_minus_baseline() -> None:
    assert bootstrap_difference([1, 1], [0, 0])[0] == -1


@pytest.mark.parametrize(
    ("successes", "total", "low", "high"),
    [(5, 10, 0.23659, 0.76341), (0, 10, 0.0, 0.27753), (10, 10, 0.72247, 1.0), (0, 0, 0.0, 1.0)],
)
def test_wilson_interval_matches_hand_computed_values(
    successes: int, total: int, low: float, high: float
) -> None:
    assert wilson_interval(successes, total) == (
        pytest.approx(low, abs=1e-4),
        pytest.approx(high, abs=1e-4),
    )


def test_wilson_interval_narrows_with_more_data() -> None:
    small, large = wilson_interval(8, 10), wilson_interval(800, 1000)
    assert large[1] - large[0] < small[1] - small[0]
