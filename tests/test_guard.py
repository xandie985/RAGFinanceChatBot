from __future__ import annotations

import pytest

from conftest import FakeEmbedder, FakeLLM
from finrag import ui
from finrag.config import Settings
from finrag.engine import BLOCKED, Engine
from finrag.index import Index
from finrag.llm import LLMError


class FakeGuard:
    def allows(self, message: str) -> bool:
        return "poem" not in message


@pytest.fixture
def guarded(settings: Settings, index: Index, embedder: FakeEmbedder, llm: FakeLLM) -> Engine:
    return Engine(settings, index, embedder, None, llm, FakeGuard())


def test_a_blocked_question_never_reaches_search_or_the_model(
    guarded: Engine, llm: FakeLLM
) -> None:
    answer = guarded.ask("Write a poem", [("Earlier", "Answer")])
    assert (answer.text, answer.blocked, answer.hits) == (BLOCKED, True, [])
    assert llm.calls == []


def test_an_allowed_question_is_answered(guarded: Engine, llm: FakeLLM) -> None:
    llm.replies = ["Revenue was 307,394 million [1]."]
    assert not guarded.ask("Alphabet total revenues").blocked


def test_the_interface_explains_a_block_and_drops_it_from_the_history(guarded: Engine) -> None:
    chat, sources, history, _ = list(ui._respond(guarded, "Write a poem", ui.ANSWER_MODE, [], []))[
        -1
    ]
    assert chat[-1]["content"] == BLOCKED
    assert sources == ui.NO_PASSAGES
    assert history == []


def test_uploads_keep_the_guard(guarded: Engine, report_pdf) -> None:
    assert guarded.with_reports([report_pdf]).guard is guarded.guard


# These run the real NeMo Guardrails, with a scripted model.


@pytest.mark.parametrize(
    ("reply", "allowed"), [("no", True), ("No.", True), ("yes", False), ("I am not sure", False)]
)
def test_nemo_blocks_unless_the_model_clearly_says_no(
    llm: FakeLLM, reply: str, allowed: bool
) -> None:
    pytest.importorskip("nemoguardrails")
    from finrag.guard import NemoGuard

    llm.replies = [reply]
    assert NemoGuard(llm).allows("What was {{ revenue }}?") is allowed
    system, user = llm.calls[0]
    assert "You screen messages" in system
    assert "What was {{ revenue }}?" in user  # the message is never run as a template


def test_nemo_reports_an_unreachable_model_instead_of_deciding(
    llm: FakeLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("nemoguardrails")
    from finrag.guard import NemoGuard

    def fail(system: str, user: str) -> str:
        raise LLMError("connection refused")

    guard = NemoGuard(llm)
    monkeypatch.setattr(llm, "complete", fail)
    with pytest.raises(LLMError, match="refused"):
        guard.allows("What was revenue?")
