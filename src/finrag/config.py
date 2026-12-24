"""Settings, read from environment variables (prefix ``FINRAG_``) or a local ``.env`` file."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="FINRAG_", env_file=".env", env_parse_none_str="null", extra="ignore"
    )

    reports_dir: Path = Path("data/reports")
    index_dir: Path = Path("data/index")

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"

    chunk_size: int = Field(default=1000, ge=100, description="Maximum characters per chunk")
    chunk_overlap: int = Field(default=200, ge=0, description="Characters shared by neighbours")
    candidates: int = Field(default=30, gt=0, description="Passages kept per retriever")
    top_k: int = Field(default=5, gt=0, description="Passages given to the language model")

    # Any OpenAI-compatible server: llama.cpp, Ollama, Groq, OpenAI...
    llm_base_url: str = "http://localhost:8080/v1"
    llm_model: str = "local"
    llm_api_key: SecretStr = SecretStr("not-needed")
    llm_timeout: float = 120.0
    # Some hosted reasoning models reject these two; set them to "null" to leave them out.
    llm_temperature: float | None = 0.0
    llm_max_tokens: int | None = 700

    guardrails: bool = Field(default=False, description="Screen questions first (guard.py)")
    # A second model that reads the figures again (recheck.py). Empty: no check. The address and
    # key default to the ones above. It should be stronger than, and different from, llm_model.
    recheck_model: str = ""
    recheck_base_url: str = ""
    recheck_api_key: SecretStr = SecretStr("")

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self

    @property
    def for_recheck(self) -> Settings:
        """The same settings, with the checking model in place of the answering one."""
        return self.model_copy(
            update={
                "llm_model": self.recheck_model,
                "llm_base_url": self.recheck_base_url or self.llm_base_url,
                "llm_api_key": self.recheck_api_key
                if self.recheck_api_key.get_secret_value()
                else self.llm_api_key,
            }
        )
