from __future__ import annotations

import pytest

from finrag.verify import check_citations, unsupported_numbers


@pytest.mark.parametrize(
    ("text", "cleaned", "cited"),
    [
        ("Revenue rose [1].", "Revenue rose [1].", [1]),
        ("Both [3, 1].", "Both [3][1].", [1, 3]),
        ("Twice [2][2].", "Twice [2][2].", [2]),
        ("Made up [7].", "Made up .", []),
        ("Zeroth [0]", "Zeroth", []),
        ("Mixed [2,9].", "Mixed [2].", [2]),
        ("No citation at all.", "No citation at all.", []),
    ],
)
def test_citations_to_missing_passages_are_removed(
    text: str, cleaned: str, cited: list[int]
) -> None:
    assert check_citations(text, 3) == (cleaned, cited)


@pytest.mark.parametrize(
    ("answer", "passage"),
    [
        ("Revenue was $307.4 billion", "Revenues 307,394"),
        ("Revenue was $307 billion", "Revenues 307,394"),
        ("Revenue was 307,394 million", "Revenues $ 307,394"),
        ("That is 307,394,000,000 dollars", "307,394 (in millions)"),
        ("It was $1.5 million", "1,500,000 shares"),
        ("It was $2 billion", "1,987 (in millions)"),
        ("Margin was 27.4%", "operating margin 27.4 %"),
        ("In fiscal 2023, it rose.", "fiscal year 2023"),
    ],
)
def test_figures_match_across_units_and_rounding(answer: str, passage: str) -> None:
    assert unsupported_numbers(answer, "", [passage]) == []


@pytest.mark.parametrize(
    ("answer", "passage", "figure"),
    [
        ("Revenue was $412.8 billion", "Revenues 307,394", "412.8"),
        ("Revenue was $307.5 billion", "Revenues 307,394", "307.5"),
        ("Revenue was 307,395 million", "Revenues 307,394", "307,395"),
        ("Growth was 9%", "Revenues 307,394 and 282,836", "9"),
        ("It was 5", "", "5"),
    ],
)
def test_invented_figures_are_flagged(answer: str, passage: str, figure: str) -> None:
    assert unsupported_numbers(answer, "", [passage]) == [figure]


def test_figures_from_the_question_are_allowed() -> None:
    assert unsupported_numbers("In 2022 it fell", "What happened in 2022?", []) == []


def test_citation_markers_are_not_figures() -> None:
    assert unsupported_numbers("It grew [1][2, 3].", "", ["grew"]) == []


def test_digits_inside_names_are_not_figures() -> None:
    assert unsupported_numbers("The H100 shipped in Q4 of FY2023", "", [""]) == []


def test_each_unsupported_figure_is_listed_once_in_order() -> None:
    assert unsupported_numbers("8 then 6 then 8 again", "", []) == ["8", "6"]
