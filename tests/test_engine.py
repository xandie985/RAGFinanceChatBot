from __future__ import annotations

from pathlib import Path

import pytest

from conftest import FakeEmbedder, FakeLLM, make_hit
from finrag.config import Settings
from finrag.engine import ABSTAIN, CONDENSE_PROMPT, SYSTEM_PROMPT, Engine, format_passages
from finrag.index import Index

HITS = [make_hit("Total revenues 307,394", page=4), make_hit("Headcount 182,502", page=9)]


def test_passages_are_numbered_with_title_and_page() -> None:
    assert format_passages(HITS) == (
        "[1] Alphabet 2023 annual report, page 4\nTotal revenues 307,394\n\n"
        "[2] Alphabet 2023 annual report, page 9\nHeadcount 182,502"
    )


def test_prompt_holds_the_rules_passages_and_question(engine: Engine, llm: FakeLLM) -> None:
    llm.replies = ["Revenue was $307.4 billion [1]."]
    answer = engine.answer("What was revenue?", HITS)
    ((system, user),) = llm.calls
    assert system == SYSTEM_PROMPT
    assert ABSTAIN in system
    assert format_passages(HITS) in user
    assert user.endswith("Question: What was revenue?")
    assert (answer.cited, answer.warnings, answer.abstained) == ([1], [], False)


@pytest.mark.parametrize("reply", [ABSTAIN, f"{ABSTAIN}.", f"Sorry: {ABSTAIN} [1]"])
def test_abstention_is_normalised(engine: Engine, llm: FakeLLM, reply: str) -> None:
    llm.replies = [reply]
    answer = engine.answer("Dividend?", HITS)
    assert (answer.text, answer.abstained, answer.cited) == (ABSTAIN, True, [])
    assert answer.hits == HITS


def test_no_hits_abstains_without_calling_the_model(engine: Engine, llm: FakeLLM) -> None:
    answer = engine.answer("Anything?", [])
    assert answer.abstained and answer.text == ABSTAIN and llm.calls == []


def test_uncited_answer_is_flagged(engine: Engine, llm: FakeLLM) -> None:
    llm.replies = ["Revenue rose."]
    assert engine.answer("Revenue?", HITS).warnings == ["The answer cites no passage."]


def test_invalid_citation_is_dropped_and_flagged(engine: Engine, llm: FakeLLM) -> None:
    llm.replies = ["Revenue rose [8]."]
    answer = engine.answer("Revenue?", HITS)
    assert "[8]" not in answer.text
    assert answer.warnings == ["The answer cites no passage."]


def test_figure_found_only_in_an_uncited_passage_is_flagged(engine: Engine, llm: FakeLLM) -> None:
    llm.replies = ["Headcount was 182,502 [1]."]
    assert engine.answer("Headcount?", HITS).warnings == [
        "Not found in the cited passages: 182,502."
    ]


@pytest.mark.parametrize("text", ["{revenue} {0} {}", "{question}", "100% {x!r} %s", "}{"])
def test_regression_braces_in_retrieved_text_do_not_break_the_prompt(
    engine: Engine, llm: FakeLLM, text: str
) -> None:
    llm.replies = ["Fine [1]."]
    engine.answer("What about {this}?", [make_hit(text)])
    assert text in llm.calls[0][1]
    assert "{this}" in llm.calls[0][1]


def test_search_returns_top_k(engine: Engine) -> None:
    assert len(engine.search("revenue")) == engine.settings.top_k


def test_first_question_is_not_rewritten(engine: Engine, llm: FakeLLM) -> None:
    assert engine.standalone_question("Revenue?", []) == "Revenue?"
    assert llm.calls == []


def test_follow_up_is_condensed_from_the_last_two_turns(engine: Engine, llm: FakeLLM) -> None:
    llm.replies = ["What was Microsoft revenue?"]
    history = [("oldest", "a0"), ("Alphabet revenue?", "307"), ("And headcount?", "182,502")]
    assert engine.standalone_question("and Microsoft?", history) == "What was Microsoft revenue?"
    ((system, user),) = llm.calls
    assert system == CONDENSE_PROMPT
    assert "oldest" not in user
    assert "User: Alphabet revenue?\nAssistant: 307" in user
    assert user.endswith("Last question: and Microsoft?")


def test_follow_up_searches_and_answers_the_standalone_question(
    engine: Engine, llm: FakeLLM
) -> None:
    llm.replies = ["What was Microsoft total revenue?", "211,915 million [1]."]
    answer = engine.ask("and them?", [("Alphabet revenue?", "307,394")])
    assert {hit.chunk.source for hit in answer.hits} == {"microsoft-2023.pdf"}
    assert llm.calls[1][1].endswith("Question: What was Microsoft total revenue?")


def test_first_ask_calls_the_model_once(engine: Engine, llm: FakeLLM) -> None:
    llm.replies = [ABSTAIN]
    engine.ask("revenue")
    assert len(llm.calls) == 1


def test_regression_uploaded_report_is_searchable_only_in_the_new_engine(
    engine: Engine, report_pdf: Path
) -> None:
    question = "Acme Zeppelin revenue"
    uploaded = engine.with_reports([report_pdf])
    top = uploaded.search(question)[0].chunk
    assert (top.source, top.page) == ("acme-2023.pdf", 2)
    assert "acme-2023.pdf" not in {hit.chunk.source for hit in engine.search(question)}
    assert "acme-2023.pdf" not in engine.index.titles


def test_uploaded_engine_shares_the_models(engine: Engine, report_pdf: Path) -> None:
    uploaded = engine.with_reports([report_pdf])
    assert (uploaded.llm, uploaded.embedder, uploaded.reranker) == (
        engine.llm,
        engine.embedder,
        engine.reranker,
    )


def test_engine_works_without_a_reranker(
    settings: Settings, index: Index, embedder: FakeEmbedder
) -> None:
    engine = Engine(settings, index, embedder, None, FakeLLM())
    assert engine.search("Azure cloud")[0].chunk.page == 2


def test_from_settings_refuses_a_missing_index(settings: Settings, report_pdf: Path) -> None:
    settings.reports_dir.mkdir()
    (settings.reports_dir / "a.pdf").write_bytes(report_pdf.read_bytes())
    with pytest.raises(RuntimeError, match="finrag ingest"):
        Engine.from_settings(settings)
