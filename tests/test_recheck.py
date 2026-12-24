from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import SecretStr

from conftest import FakeEmbedder, FakeLLM, make_hit
from finrag import ui
from finrag.config import Settings
from finrag.engine import Engine
from finrag.index import Index
from finrag.llm import LLMError
from finrag.recheck import blank_figures, disputed_figures

TABLE = "Total revenues 2022 282,836 2023 307,394"


@pytest.mark.parametrize(
    ("answer", "text", "figures"),
    [
        ("Revenue was $307,394 million [1].", "Revenue was $[A] million .", ["307,394"]),
        ("It rose 9% to $307.4 billion.", "It rose [A]% to $[B] billion.", ["9", "307.4"]),
        ("On December 31, 2023 it had 3 units.", "On December 31, 2023 it had [A] units.", ["3"]),
        ("At December 31, 2023, it was 5.", "At December 31, 2023, it was [A].", ["5"]),
        ("From 2,023 to 1999.5", "From [A] to [B]", ["2,023", "1999.5"]),
        ("The Form 10-K and the H100 of 2023", "The Form 10-K and the H100 of 2023", []),
    ],
)
def test_figures_are_blanked_but_dates_and_names_stay(
    answer: str, text: str, figures: list[str]
) -> None:
    assert blank_figures(answer) == (text, figures)


def test_figures_from_the_question_are_not_checked() -> None:
    text, figures = blank_figures("A 10% fall costs 8,122.", "What does a 10% fall cost?")
    assert (text, figures) == ("A 10% fall costs [A].", ["8,122"])


def test_more_figures_than_letters_are_left_alone() -> None:
    text, figures = blank_figures(" ".join(f"{n}.5" for n in range(30)))
    assert len(figures) == 26
    assert text.endswith("[Z] 26.5 27.5 28.5 29.5")


@pytest.mark.parametrize(
    ("reply", "disputed"),
    [
        ("A | Total revenues, 2023, millions | 307,394", []),
        ("A | Total revenues, 2023 | $307,394 million", []),
        ("[A] | 307,394 | million", []),  # the model put the unit last
        ("A | Total revenues, 2022, millions | 282,836", [("307.4", "282,836")]),
        ("A | not in the passages | NONE", [("307.4", None)]),
        ("B | something else | 5", [("307.4", None)]),
    ],
)
def test_readings_are_compared_after_rounding_and_unit_changes(
    reply: str, disputed: list[tuple[str, str | None]]
) -> None:
    llm = FakeLLM(reply)
    assert disputed_figures(llm, TABLE, "Revenue?", "It was $307.4 billion [1].") == disputed
    assert "307.4" not in llm.calls[0][1]  # the model must not see the first reading


def test_no_figures_means_no_model_call() -> None:
    assert disputed_figures(FakeLLM(), TABLE, "Who audits it?", "Ernst & Young [1].") == []


def test_an_unreadable_reply_is_an_error() -> None:
    with pytest.raises(ValueError, match="No readings"):
        disputed_figures(FakeLLM("Looks fine to me."), TABLE, "Revenue?", "It was 5.")


@pytest.fixture
def engine(settings: Settings, index: Index, embedder: FakeEmbedder, llm: FakeLLM) -> Engine:
    return Engine(settings, index, embedder, None, llm, checker=llm)


def test_the_user_sees_both_readings(engine: Engine, llm: FakeLLM) -> None:
    llm.replies = ["Revenue was 282,836 million [1].", "A | Total revenues, 2023 | 307,394"]
    answer = engine.answer("Revenue in 2023?", [make_hit(TABLE)])
    assert answer.warnings == ["A second reading gave 307,394 where the answer says 282,836."]
    assert "307,394" in ui._format_answer(answer)


def test_agreement_adds_no_warning(engine: Engine, llm: FakeLLM) -> None:
    llm.replies = ["Revenue was 307,394 million [1].", "A | Total revenues, 2023 | 307,394"]
    assert engine.answer("Revenue in 2023?", [make_hit(TABLE)]).warnings == []


def test_a_failed_check_keeps_the_answer_and_says_so(
    engine: Engine, llm: FakeLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    replies = iter(["Revenue was 307,394 million [1]."])

    def complete(system: str, user: str) -> str:
        try:
            return next(replies)
        except StopIteration:
            raise LLMError("timeout") from None

    monkeypatch.setattr(llm, "complete", complete)
    answer = engine.answer("Revenue in 2023?", [make_hit(TABLE)])
    assert answer.text.startswith("Revenue was 307,394")
    assert answer.warnings == ["The second reading of the figures did not finish."]


def test_the_checker_can_use_its_own_server_and_key() -> None:
    base = Settings(llm_model="small", llm_base_url="http://a/v1", recheck_model="large")
    assert base.for_recheck.llm_model == "large"
    assert base.for_recheck.llm_base_url == "http://a/v1"
    other = base.model_copy(
        update={"recheck_base_url": "http://b/v1", "recheck_api_key": SecretStr("key")}
    )
    assert other.for_recheck.llm_base_url == "http://b/v1"
    assert other.for_recheck.llm_api_key.get_secret_value() == "key"
    assert other.llm_model == "small"


def test_uploads_keep_the_checker(engine: Engine, report_pdf: Path) -> None:
    assert engine.with_reports([report_pdf]).checker is engine.checker


def test_abstentions_are_not_checked(engine: Engine, llm: FakeLLM) -> None:
    llm.replies = ["NOT_IN_REPORTS"]
    assert engine.answer("Revenue in 1990?", [make_hit(TABLE)]).abstained
    assert len(llm.calls) == 1
