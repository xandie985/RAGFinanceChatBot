"""Chat completion through any OpenAI-compatible server."""

from __future__ import annotations

from typing import Protocol

from openai import OpenAI, OpenAIError, omit
from openai.types.chat import ChatCompletionMessageParam

from finrag.config import Settings


class LLMError(RuntimeError):
    """The language model could not be reached or returned nothing usable."""


class ChatModel(Protocol):
    def complete(self, system: str, user: str) -> str: ...


class OpenAICompatibleModel:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client = OpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key.get_secret_value(),
            timeout=settings.llm_timeout,
            max_retries=2,
        )

    def complete(self, system: str, user: str) -> str:
        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        temperature = self._settings.llm_temperature
        max_tokens = self._settings.llm_max_tokens
        try:
            response = self._client.chat.completions.create(
                model=self._settings.llm_model,
                messages=messages,
                temperature=omit if temperature is None else temperature,
                max_tokens=omit if max_tokens is None else max_tokens,
            )
        except OpenAIError as error:
            raise LLMError(
                f"No answer from the language model at {self._settings.llm_base_url}: {error}"
            ) from error
        text = response.choices[0].message.content if response.choices else None
        if not text or not text.strip():
            raise LLMError("The language model returned an empty answer.")
        return text.strip()
