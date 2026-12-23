"""Deterministic stand-ins for the models, and tiny generated PDFs."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pytest

from finrag.config import Settings
from finrag.engine import Engine
from finrag.index import Index, tokenize
from finrag.models import Vectors
from finrag.schema import Chunk, Hit

DIMENSIONS = 256


class FakeEmbedder:
    """Normalised hashed bag of words: texts sharing words are close."""

    def embed_passages(self, texts: Sequence[str]) -> Vectors:
        vectors = np.zeros((len(texts), DIMENSIONS), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in tokenize(text):
                slot = int.from_bytes(hashlib.md5(token.encode()).digest()[:4], "big")
                vectors[row, slot % DIMENSIONS] += 1.0
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(norms == 0, 1.0, norms)

    def embed_query(self, text: str) -> Vectors:
        return self.embed_passages([text])[0]


def shared_words(query: str, passage: str) -> float:
    return float(len(set(tokenize(query)) & set(tokenize(passage))))


class FakeReranker:
    def __init__(self, scorer: Callable[[str, str], float] = shared_words) -> None:
        self.scorer = scorer
        self.calls: list[tuple[str, list[str]]] = []

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        self.calls.append((query, list(passages)))
        return [self.scorer(query, passage) for passage in passages]


class FakeLLM:
    """Records every prompt and returns the scripted replies in order."""

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        assert self.replies, f"unexpected LLM call: {user!r}"
        return self.replies.pop(0)


def make_chunk(source: str, page: int, text: str, position: int = 0) -> Chunk:
    title = f"{source.split('-')[0].capitalize()} 2023 annual report"
    return Chunk(f"{source}:{page}:{position}", source, page, title, text)


def make_hit(text: str, page: int = 1, source: str = "alphabet-2023.pdf") -> Hit:
    return Hit(make_chunk(source, page, text), 1.0)


def pdf_bytes(pages: Sequence[Sequence[str]]) -> bytes:
    """A minimal PDF with one text line per list item. An empty list is a blank page."""
    font = 3
    objects = {
        1: "<< /Type /Catalog /Pages 2 0 R >>",
        font: "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    }
    kids = []
    for lines in pages:
        page, content = len(objects) + 2, len(objects) + 3
        kids.append(f"{page} 0 R")
        text = " ".join(
            "({}) Tj 0 -16 Td".format(
                line.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")
            )
            for line in lines
        )
        stream = f"BT /F1 12 Tf 72 720 Td {text} ET"
        objects[page] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font} 0 R >> >> /Contents {content} 0 R >>"
        )
        objects[content] = f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream"
    objects[2] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number in sorted(objects):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{objects[number]}\nendobj\n".encode("latin-1")
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{offset:010d} 00000 n \n" for offset in offsets).encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n".encode()
    out += f"startxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


CORPUS = [
    make_chunk("alphabet-2023.pdf", 1, "Total revenues 307,394 million in 2023"),
    make_chunk("alphabet-2023.pdf", 2, "Research and development expenses rose"),
    make_chunk("microsoft-2023.pdf", 1, "Total revenue 211,915 million in fiscal 2023"),
    make_chunk("microsoft-2023.pdf", 2, "Azure cloud services grew strongly"),
    make_chunk("nvidia-2023.pdf", 1, "Data center revenue reached a record"),
    make_chunk("nvidia-2023.pdf", 2, "Gaming revenue declined during the year"),
]


@pytest.fixture(autouse=True)
def _isolated_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """A developer's FINRAG_ variables must not change the results."""
    for name in list(os.environ):
        if name.upper().startswith("FINRAG_"):
            monkeypatch.delenv(name)


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def index(embedder: FakeEmbedder) -> Index:
    return Index.build(CORPUS, embedder)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None, reports_dir=tmp_path / "reports", index_dir=tmp_path / "index", top_k=3
    )


@pytest.fixture
def llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def engine(settings: Settings, index: Index, embedder: FakeEmbedder, llm: FakeLLM) -> Engine:
    return Engine(settings, index, embedder, FakeReranker(), llm)


@pytest.fixture
def report_pdf(tmp_path: Path) -> Path:
    path = tmp_path / "acme-2023.pdf"
    path.write_bytes(
        pdf_bytes(
            [
                ["Acme letter to shareholders", "Zeppelin sales were strong"],
                ["Zeppelin revenue 4,200 million", "Operating margin 12 percent"],
            ]
        )
    )
    return path
