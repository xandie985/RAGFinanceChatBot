from __future__ import annotations

import pytest

from conftest import FakeLLM
from finrag import cli
from finrag.config import Settings
from finrag.engine import ABSTAIN, Engine


@pytest.fixture
def run(engine: Engine, monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    monkeypatch.setattr(cli.Engine, "from_settings", classmethod(lambda cls, _: engine))

    def invoke(*argv: str) -> None:
        cli.run(cli._parser().parse_args(argv), engine.settings)

    return invoke


def test_search_lists_passages_without_the_model(
    run, llm: FakeLLM, capsys: pytest.CaptureFixture[str]
) -> None:
    run("search", "Azure cloud")
    assert "[1] microsoft-2023.pdf, page 2" in capsys.readouterr().out
    assert llm.calls == []


def test_ask_prints_sources_of_cited_passages_and_warnings(
    run, llm: FakeLLM, capsys: pytest.CaptureFixture[str]
) -> None:
    llm.replies = ["It grew 99% [1]."]
    run("ask", "Azure cloud growth")
    out = capsys.readouterr().out
    assert "[1] microsoft-2023.pdf, page 2" in out
    assert "Check: Not found in the cited passages: 99." in out


def test_ask_words_an_abstention_for_people(
    run, llm: FakeLLM, capsys: pytest.CaptureFixture[str]
) -> None:
    llm.replies = [ABSTAIN]
    run("ask", "weather?")
    assert capsys.readouterr().out.strip() == "The reports do not contain this."


def test_missing_index_exits_with_a_message_not_a_traceback(
    monkeypatch: pytest.MonkeyPatch, settings: Settings
) -> None:
    settings.reports_dir.mkdir()
    monkeypatch.setattr(cli, "Settings", lambda: settings)
    monkeypatch.setattr("sys.argv", ["finrag", "search", "q"])
    with pytest.raises(SystemExit, match="finrag: No PDF files"):
        cli.main()
