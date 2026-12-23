"""Defects found while reviewing this version, kept as regression tests."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from finrag.evaluation.dataset import GoldenQuestion, contains_value
from finrag.retrieve import companies_mentioned
from finrag.verify import check_citations, unsupported_numbers

TITLES = {
    "alphabet-2023.pdf": "Alphabet 2023 annual report",
    "the-home-depot.pdf": "The Home Depot annual report",
    "2023-tesla.pdf": "2023 Tesla annual report",
}


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("What was the revenue of Alphabet in 2023?", ["alphabet-2023.pdf"]),
        ("What is the total revenue?", []),
        ("How many people work at home?", []),
        ("Compare Home Depot with Tesla", ["the-home-depot.pdf", "2023-tesla.pdf"]),
    ],
)
def test_routing_needs_the_full_company_name(query: str, expected: list[str]) -> None:
    assert companies_mentioned(query, TITLES) == expected


@pytest.mark.parametrize(
    ("text", "value", "expected"),
    [
        ("grew 19%", "9%", False),
        ("grew 9%", "9%", True),
        ("was 11,716", "1,716", False),
        ("was 1,716.", "1,716", True),
        ("was $ 1,7 16 million", "1,716", True),
        ("was 5.35 billion", "5.3", False),
    ],
)
def test_values_match_whole_figures_only(text: str, value: str, expected: bool) -> None:
    assert contains_value(text, value) is expected


@pytest.mark.parametrize("shown", ["1.3", "1.2", "1.25"])
def test_either_rounding_of_a_half_is_supported(shown: str) -> None:
    assert unsupported_numbers(f"${shown} billion", "", ["1,250"]) == []


def test_punctuation_after_a_number_is_not_part_of_it() -> None:
    assert unsupported_numbers("It was 999, then fell", "", []) == ["999"]


def test_citation_ranges_are_expanded() -> None:
    assert check_citations("Revenue rose [1-3].", 2) == ("Revenue rose [1][2].", [1, 2])


def test_empty_evidence_groups_are_rejected() -> None:
    with pytest.raises(ValidationError):
        GoldenQuestion(
            id="x",
            company="nvidia",
            type="lookup",
            question="q",
            answer="a",
            answer_values=[[]],
            evidence=[[]],
        )
