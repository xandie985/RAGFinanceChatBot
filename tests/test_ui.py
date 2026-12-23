from __future__ import annotations

from pathlib import Path

import pytest

from conftest import FakeLLM, make_hit
from finrag import ui
from finrag.engine import Engine
from finrag.llm import LLMError
from finrag.schema import Answer


def last(engine: Engine, question: str, mode: str = ui.ANSWER_MODE, history: list | None = None):
    return list(ui._respond(engine, question, mode, [], history or []))[-1]


def test_app_builds(engine: Engine) -> None:
    ui.build_app(engine)


def test_an_answer_shows_its_sources_and_joins_the_history(engine: Engine, llm: FakeLLM) -> None:
    llm.replies = ["Revenue was 307,394 million [1]."]
    chat, sources, history, box = last(engine, "What was Alphabet total revenues?")
    assert "307,394" in chat[-1]["content"]
    assert "class='passage cited'" in sources
    assert len(history) == 1
    assert box == ""


def test_an_abstention_is_explained_and_not_used_as_context(engine: Engine, llm: FakeLLM) -> None:
    llm.replies = ["NOT_IN_REPORTS"]
    chat, sources, history, _ = last(engine, "What was Apple's revenue?")
    assert chat[-1]["content"] == ui.ABSTAINED_TEXT
    assert "Not cited" in sources
    assert history == []


def test_search_mode_never_calls_the_model(engine: Engine, llm: FakeLLM) -> None:
    _, sources, _, _ = last(engine, "Azure cloud", ui.SEARCH_MODE)
    assert "Azure cloud services" in sources
    assert llm.calls == []


@pytest.mark.parametrize("history", [[], [("Earlier question", "Earlier answer")]])
def test_passages_survive_an_unreachable_model(
    engine: Engine, llm: FakeLLM, monkeypatch: pytest.MonkeyPatch, history: list
) -> None:
    def fail(system: str, user: str) -> str:
        raise LLMError("connection refused")

    monkeypatch.setattr(llm, "complete", fail)
    chat, sources, _, _ = last(engine, "Azure cloud", history=history)
    assert "language model is not available" in chat[-1]["content"]
    assert "Azure cloud services" in sources


def test_an_uploaded_report_stays_out_of_the_shared_engine(
    engine: Engine, report_pdf: Path
) -> None:
    before = len(engine.index.chunks)
    session, message = ui._add_report(engine, str(report_pdf))
    assert session is not None
    assert "Only this browser session" in message
    assert "acme-2023.pdf" in {hit.chunk.source for hit in session.search("Zeppelin revenue")}
    assert len(engine.index.chunks) == before
    assert "acme-2023.pdf" not in {hit.chunk.source for hit in engine.search("Zeppelin revenue")}


@pytest.mark.parametrize("name", ["notes.txt", "broken.pdf"])
def test_bad_uploads_are_rejected_with_a_message(engine: Engine, tmp_path: Path, name: str) -> None:
    path = tmp_path / name
    path.write_bytes(b"not a pdf")
    session, message = ui._add_report(engine, str(path))
    assert session is None
    assert message


def test_model_and_pdf_text_cannot_inject_markup() -> None:
    attack = "<img src=x> ![a](http://evil.example/x.png)"
    shown = ui._format_answer(Answer(text=attack, hits=[], cited=[], warnings=[], abstained=False))
    assert "<img" not in shown
    assert "](" not in shown
    assert "<script>" not in ui._sources_html([make_hit("<script>alert(1)</script>")])
