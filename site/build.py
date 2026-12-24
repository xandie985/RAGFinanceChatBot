"""Build the project site: copy the page and export the index for in-browser search.

uv run finrag ingest && uv run python site/build.py
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from finrag.config import Settings
from finrag.evaluation.dataset import load_golden
from finrag.index import Index, manifest_for
from finrag.retrieve import RetrievalConfig, Retriever

HERE = Path(__file__).parent
OUTPUT = HERE.parent / "_site"
PAGES = ["index.html", "style.css", "app.js", "scene.js", "search.js", "answers.json"]


class NoEmbedder:
    """Keyword search needs no model."""

    def embed_passages(self, texts: object) -> np.ndarray:
        raise NotImplementedError

    def embed_query(self, text: object) -> np.ndarray:
        raise NotImplementedError


def main() -> None:
    settings = Settings()
    index = Index.load(settings.index_dir, manifest_for(settings))
    sources = list(index.titles)

    shutil.rmtree(OUTPUT, ignore_errors=True)
    (OUTPUT / "data").mkdir(parents=True)
    for name in PAGES:
        shutil.copy(HERE / name, OUTPUT / name)
    shutil.copy(HERE.parent / "docs" / "demo.jpg", OUTPUT / "demo.jpg")
    for name in ("headline.svg", "logo.svg"):
        shutil.copy(HERE.parent / "src" / "finrag" / "assets" / name, OUTPUT / name)

    chunks = [[sources.index(chunk.source), chunk.page, chunk.text] for chunk in index.chunks]
    corpus = {"titles": list(index.titles.values()), "chunks": chunks}
    text = json.dumps(corpus, ensure_ascii=False, separators=(",", ":"))
    (OUTPUT / "data" / "chunks.json").write_text(text, encoding="utf-8")
    # One byte per value: a quarter of the size, and the rankings barely change.
    scale = 127 / np.abs(index.vectors).max()
    np.round(index.vectors * scale).astype(np.int8).tofile(OUTPUT / "data" / "vectors.bin")

    # What Python's keyword search returns, for site/check.mjs. Not published.
    retriever = Retriever(index, NoEmbedder())
    config = RetrievalConfig("bm25", rerank=False)
    position = {chunk.id: i for i, chunk in enumerate(index.chunks)}
    expected = [
        [q.question, [position[hit.chunk.id] for hit in retriever.search(q.question, 5, config)]]
        for q in load_golden(HERE.parent / "eval" / "golden.jsonl")
    ]
    (HERE.parent / "data" / "site-check.json").write_text(json.dumps(expected), encoding="utf-8")


if __name__ == "__main__":
    main()
