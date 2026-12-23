"""The thin edges: language model client, settings, local model wrappers."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from types import ModuleType, SimpleNamespace
from typing import Any

import httpx
import numpy as np
import openai
import pytest
from pydantic import ValidationError

from finrag.config import Settings
from finrag.llm import LLMError, OpenAICompatibleModel
from finrag.models import BGE_QUERY_PREFIX, LocalEmbedder, LocalReranker


def model_replying(outcome: object) -> tuple[OpenAICompatibleModel, list[dict[str, Any]]]:
    model = OpenAICompatibleModel(Settings(_env_file=None, llm_model="m", llm_max_tokens=42))
    requests: list[dict[str, Any]] = []

    def create(**kwargs: Any) -> object:
        requests.append(kwargs)
        if isinstance(outcome, Exception):
            raise outcome
        message = SimpleNamespace(content=outcome)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    model._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )  # type: ignore[assignment]
    return model, requests


def test_request_is_deterministic_and_reply_is_stripped() -> None:
    model, requests = model_replying("  answer \n")
    assert model.complete("rules", "question") == "answer"
    (request,) = requests
    assert (request["model"], request["temperature"], request["max_tokens"]) == ("m", 0, 42)
    assert [m["role"] for m in request["messages"]] == ["system", "user"]


REQUEST = httpx.Request("POST", "http://localhost:8080/v1/chat/completions")


@pytest.mark.parametrize(
    "error",
    [
        openai.APIConnectionError(request=REQUEST),
        openai.APITimeoutError(request=REQUEST),
        openai.AuthenticationError(
            "bad key", response=httpx.Response(401, request=REQUEST), body=None
        ),
    ],
    ids=["unreachable", "timeout", "rejected"],
)
def test_client_errors_become_llm_errors_naming_the_server(error: Exception) -> None:
    model, _ = model_replying(error)
    with pytest.raises(LLMError, match="localhost:8080") as caught:
        model.complete("s", "u")
    assert caught.value.__cause__ is error


@pytest.mark.parametrize("content", [None, "", "  \n "])
def test_empty_reply_is_an_error(content: str | None) -> None:
    model, _ = model_replying(content)
    with pytest.raises(LLMError, match="empty"):
        model.complete("s", "u")


@pytest.mark.parametrize(
    "values",
    [
        {"chunk_size": 100, "chunk_overlap": 100},
        {"chunk_size": 100, "chunk_overlap": 101},
        {"chunk_size": 0, "chunk_overlap": 0},
        {"chunk_overlap": -1},
        {"top_k": 0},
        {"candidates": 0},
    ],
    ids=str,
)
def test_invalid_settings_are_rejected(values: dict[str, int]) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **values)


def test_settings_are_read_from_prefixed_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FINRAG_TOP_K", "9")
    monkeypatch.setenv("FINRAG_LLM_API_KEY", "sk-test-value")
    settings = Settings(_env_file=None)
    assert settings.top_k == 9
    assert settings.llm_api_key.get_secret_value() == "sk-test-value"
    assert "sk-test-value" not in repr(settings)


class FakeSentenceModel:
    def __init__(self, name: str) -> None:
        self.seen: list[Any] = []

    def encode(self, texts: list[str], **kwargs: object) -> np.ndarray:
        assert kwargs["normalize_embeddings"] is True
        self.seen.extend(texts)
        return np.ones((len(texts), 3), dtype=np.float64)

    def predict(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray:
        self.seen.extend(pairs)
        return np.arange(len(pairs), dtype=np.float32)


@pytest.fixture
def fake_sentence_transformers(monkeypatch: pytest.MonkeyPatch) -> None:
    module = ModuleType("sentence_transformers")
    module.SentenceTransformer = module.CrossEncoder = FakeSentenceModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)


@pytest.mark.usefixtures("fake_sentence_transformers")
@pytest.mark.parametrize(
    ("name", "prefix"), [("BAAI/bge-small-en-v1.5", BGE_QUERY_PREFIX), ("other/minilm", "")]
)
def test_query_instruction_is_added_to_queries_only_for_bge(name: str, prefix: str) -> None:
    embedder = LocalEmbedder(name)
    passages = embedder.embed_passages(["passage"])
    query = embedder.embed_query("question")
    assert embedder._model.seen == ["passage", prefix + "question"]
    assert passages.dtype == np.float32 and query.shape == (3,)


@pytest.mark.usefixtures("fake_sentence_transformers")
def test_reranker_scores_query_passage_pairs() -> None:
    reranker = LocalReranker("cross-encoder/x")
    assert reranker.score("q", ["a", "b"]) == [0.0, 1.0]
    assert reranker._model.seen == [("q", "a"), ("q", "b")]
