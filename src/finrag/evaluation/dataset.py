"""The golden question set: schema, loading, and a check that every quote is real."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

QuestionType = Literal["lookup", "table", "paraphrase", "multi", "unanswerable"]
Split = Literal["dev", "test", "fresh"]  # fresh: written after test results were seen


class Evidence(BaseModel):
    """A place in a report that supports the answer. Pages are 1-based PDF pages."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: str
    page: int = Field(ge=1)
    quote: str = Field(min_length=3)


class GoldenQuestion(BaseModel):
    """One evaluation question.

    ``evidence`` is a list of groups. Pages inside a group are alternatives (the same fact is
    often printed more than once); a complete retrieval covers every group. ``answer_values``
    are strings that a correct answer must contain, again with alternatives inside each group.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    split: Split = "test"
    company: Literal["alphabet", "microsoft", "nvidia", "multi", "none"]
    type: QuestionType
    question: str
    answer: str
    answer_values: list[list[str]] = []
    evidence: list[list[Evidence]] = []

    @model_validator(mode="after")
    def _evidence_matches_type(self) -> GoldenQuestion:
        if self.type == "unanswerable":
            if self.evidence or self.answer_values:
                raise ValueError(f"{self.id}: unanswerable questions cannot have evidence")
        elif not (self.evidence and all(self.evidence)) or not (
            self.answer_values and all(self.answer_values)
        ):
            raise ValueError(f"{self.id}: answerable questions need evidence and answer_values")
        return self


def load_golden(path: Path) -> list[GoldenQuestion]:
    lines = path.read_text(encoding="utf-8").splitlines()
    questions = [GoldenQuestion.model_validate_json(line) for line in lines if line.strip()]
    ids = [q.id for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate question ids in the golden set")
    return questions


def squash(text: str) -> str:
    """Drop all whitespace: PDF extraction inserts it unpredictably, even inside numbers."""
    return re.sub(r"\s+", "", text)


def contains_value(text: str, value: str) -> bool:
    """Whole-figure match that tolerates stray whitespace: ``9%`` is not in ``19%``."""
    pattern = r"\s*".join(re.escape(char) for char in squash(value))
    before = r"(?<![\d.,])" if value[0].isdigit() else ""
    after = r"(?!\d|[.,]\d)" if value[-1].isdigit() else ""
    return re.search(before + pattern + after, text, re.IGNORECASE) is not None


def find_bad_quotes(
    questions: Sequence[GoldenQuestion], pages: Mapping[tuple[str, int], str]
) -> list[str]:
    """Return a message for each evidence quote that is not on the page it cites."""
    problems = []
    for question in questions:
        for group in question.evidence:
            for item in group:
                text = pages.get((item.source, item.page))
                if text is None:
                    problems.append(f"{question.id}: no such page {item.source} p.{item.page}")
                elif squash(item.quote) not in squash(text):
                    problems.append(f"{question.id}: quote not on {item.source} p.{item.page}")
    return problems
