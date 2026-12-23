"""The searchable corpus: chunks, their embeddings, and a BM25 index.

Search over vectors is exact. With a few thousand chunks a matrix product takes well under a
millisecond, so an approximate index or a vector database would add risk and no speed.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from finrag.config import Settings
from finrag.ingest import load_chunks
from finrag.models import Embedder, Vectors
from finrag.schema import Chunk

_TOKEN = re.compile(r"\d[\d,.]*\d|\w+")


class IndexNotReadyError(RuntimeError):
    """The index is missing, or was built with different settings or reports."""


def tokenize(text: str) -> list[str]:
    """Lowercase words, keeping figures such as ``307,394`` whole."""
    return _TOKEN.findall(text.lower())


class Index:
    def __init__(
        self, chunks: Sequence[Chunk], vectors: Vectors, with_context: bool = True
    ) -> None:
        if not chunks or len(chunks) != len(vectors):
            raise ValueError("An index needs at least one chunk and one vector per chunk")
        self.chunks = list(chunks)
        self.vectors = vectors
        self.with_context = with_context
        self.titles = {chunk.source: chunk.title for chunk in self.chunks}
        self._bm25 = BM25Okapi([tokenize(self.indexed_text(chunk)) for chunk in self.chunks])

    def indexed_text(self, chunk: Chunk) -> str:
        return chunk.text_with_context if self.with_context else chunk.text

    @classmethod
    def build(cls, chunks: Sequence[Chunk], embedder: Embedder, with_context: bool = True) -> Index:
        texts = [chunk.text_with_context if with_context else chunk.text for chunk in chunks]
        return cls(chunks, embedder.embed_passages(texts), with_context)

    def extended(self, chunks: Sequence[Chunk], embedder: Embedder) -> Index:
        """Return a new index with extra chunks. The original is untouched, so one user's
        upload is never visible to another."""
        new_sources = {chunk.source for chunk in chunks}
        keep = [i for i, chunk in enumerate(self.chunks) if chunk.source not in new_sources]
        added = Index.build(chunks, embedder, self.with_context)
        return Index(
            [self.chunks[i] for i in keep] + added.chunks,
            np.vstack([self.vectors[keep], added.vectors]),
            self.with_context,
        )

    def dense_scores(self, query_vector: Vectors) -> Vectors:
        return np.asarray(self.vectors @ query_vector, dtype=np.float32)

    def bm25_scores(self, query: str) -> Vectors:
        return np.asarray(self._bm25.get_scores(tokenize(query)), dtype=np.float32)

    # Plain JSON and .npy rather than pickle: loading an index can never execute code.
    def save(self, directory: Path, manifest: dict[str, object]) -> None:
        if not self.with_context:
            raise ValueError("Only indexes with the company header are saved")
        directory.mkdir(parents=True, exist_ok=True)
        lines = (json.dumps(asdict(chunk), ensure_ascii=False) for chunk in self.chunks)
        (directory / "chunks.jsonl").write_text("\n".join(lines), encoding="utf-8")
        np.save(directory / "vectors.npy", self.vectors, allow_pickle=False)
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path, expected: dict[str, object]) -> Index:
        manifest_path = directory / "manifest.json"
        if not manifest_path.exists():
            raise IndexNotReadyError("No index found. Run `finrag ingest` first.")
        if json.loads(manifest_path.read_text(encoding="utf-8")) != expected:
            raise IndexNotReadyError(
                "The index does not match the current reports or settings. Run `finrag ingest`."
            )
        with (directory / "chunks.jsonl").open(encoding="utf-8") as lines:
            chunks = [Chunk(**json.loads(line)) for line in lines]
        return cls(chunks, np.load(directory / "vectors.npy", allow_pickle=False))


def report_paths(settings: Settings) -> list[Path]:
    paths = sorted(settings.reports_dir.glob("*.pdf"))
    if not paths:
        raise IndexNotReadyError(f"No PDF files in {settings.reports_dir}.")
    return paths


def manifest_for(settings: Settings) -> dict[str, object]:
    """Everything that determines the index content, so a stale index is detected."""
    return {
        "format": 1,
        "embedding_model": settings.embedding_model,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "reports": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in report_paths(settings)
        },
    }


def build_index(settings: Settings, embedder: Embedder) -> Index:
    chunks = load_chunks(report_paths(settings), settings.chunk_size, settings.chunk_overlap)
    index = Index.build(chunks, embedder)
    index.save(settings.index_dir, manifest_for(settings))
    return index
