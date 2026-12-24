"""The data types passed between pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Page:
    source: str
    number: int  # 1-based, as a PDF viewer shows it
    text: str


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    page: int
    title: str
    text: str

    @property
    def text_with_context(self) -> str:
        """What gets indexed: a bare table row never says whose revenue it is."""
        return f"{self.title}\n{self.text}"


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


@dataclass(frozen=True)
class Answer:
    text: str
    hits: list[Hit]
    cited: list[int] = field(default_factory=list)  # 1-based positions in ``hits``
    abstained: bool = False
    blocked: bool = False  # stopped by the input filter, before any search
    warnings: list[str] = field(default_factory=list)
