from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from conftest import CORPUS, FakeEmbedder, make_chunk, pdf_bytes
from finrag.config import Settings
from finrag.index import (
    Index,
    IndexNotReadyError,
    build_index,
    manifest_for,
    tokenize,
)


@pytest.mark.parametrize(
    ("text", "tokens"),
    [
        ("Revenue was $307,394.", ["revenue", "was", "307,394"]),
        ("up 8.7% in FY2023", ["up", "8.7", "in", "fy2023"]),
        ("(1,234) and 5", ["1,234", "and", "5"]),
        ("Form 10-K, 2023, 2022", ["form", "10", "k", "2023", "2022"]),
    ],
)
def test_figures_stay_whole_tokens(text: str, tokens: list[str]) -> None:
    assert tokenize(text) == tokens


def test_keyword_search_finds_an_exact_figure(index: Index) -> None:
    assert index.chunks[int(np.argmax(index.bm25_scores("211,915")))].source == "microsoft-2023.pdf"


@pytest.mark.parametrize(("chunks", "rows"), [(0, 0), (2, 1)])
def test_index_requires_one_vector_per_chunk(chunks: int, rows: int) -> None:
    with pytest.raises(ValueError):
        Index(CORPUS[:chunks], np.zeros((rows, 4), dtype=np.float32))


@pytest.mark.parametrize("with_context", [True, False])
def test_company_name_is_searchable_only_with_context(
    embedder: FakeEmbedder, with_context: bool
) -> None:
    index = Index.build(CORPUS, embedder, with_context)
    assert bool(index.bm25_scores("nvidia").any()) is with_context


def test_save_then_load_gives_the_same_index(tmp_path: Path, index: Index) -> None:
    odd = replace(CORPUS[0], id="o", text='Umsatz “€” 5\n{braces} "quotes"\u2028next')
    original = Index([*index.chunks, odd], np.vstack([index.vectors, index.vectors[:1]]))
    original.save(tmp_path, {"format": 1})
    loaded = Index.load(tmp_path, {"format": 1})
    assert loaded.chunks == original.chunks
    assert loaded.titles == original.titles
    np.testing.assert_array_equal(loaded.vectors, original.vectors)
    np.testing.assert_array_equal(
        loaded.bm25_scores("total revenue"), original.bm25_scores("total revenue")
    )


def test_missing_index_says_how_to_build_it(tmp_path: Path) -> None:
    with pytest.raises(IndexNotReadyError, match="finrag ingest"):
        Index.load(tmp_path, {})


@pytest.fixture
def built(settings: Settings, embedder: FakeEmbedder) -> Settings:
    settings.reports_dir.mkdir()
    (settings.reports_dir / "acme-2023.pdf").write_bytes(pdf_bytes([["one"], ["two"]]))
    build_index(settings, embedder)
    return settings


def test_fresh_index_loads(built: Settings) -> None:
    assert [c.page for c in Index.load(built.index_dir, manifest_for(built)).chunks] == [1, 2]


@pytest.mark.parametrize(
    "change", ["edited report", "added report", "chunk_size", "chunk_overlap", "embedding_model"]
)
def test_stale_index_is_refused(built: Settings, change: str) -> None:
    if change == "edited report":
        (built.reports_dir / "acme-2023.pdf").write_bytes(pdf_bytes([["restated"]]))
    elif change == "added report":
        (built.reports_dir / "zeta-2023.pdf").write_bytes(pdf_bytes([["new"]]))
    else:
        value = "other-model" if change == "embedding_model" else 150
        built = built.model_copy(update={change: value})
    with pytest.raises(IndexNotReadyError, match="does not match"):
        Index.load(built.index_dir, manifest_for(built))


def test_empty_reports_folder_is_reported(settings: Settings) -> None:
    with pytest.raises(IndexNotReadyError, match="No PDF"):
        manifest_for(settings)


def test_extended_leaves_the_original_untouched(index: Index, embedder: FakeEmbedder) -> None:
    chunks, vectors = list(index.chunks), index.vectors.copy()
    bigger = index.extended([make_chunk("acme-2023.pdf", 1, "zeppelin")], embedder)
    assert index.chunks == chunks
    np.testing.assert_array_equal(index.vectors, vectors)
    assert "acme-2023.pdf" not in index.titles
    assert not index.bm25_scores("zeppelin").any()
    assert len(bigger.chunks) == len(chunks) + 1


def test_extended_replaces_a_same_name_report_and_keeps_vectors_aligned(
    index: Index, embedder: FakeEmbedder
) -> None:
    new = make_chunk("alphabet-2023.pdf", 9, "restated figures")
    updated = index.extended([new], embedder)
    assert [c for c in updated.chunks if c.source == new.source] == [new]
    np.testing.assert_allclose(
        updated.vectors,
        embedder.embed_passages([c.text_with_context for c in updated.chunks]),
    )


def test_extended_can_replace_every_report(embedder: FakeEmbedder) -> None:
    index = Index.build([make_chunk("a-1.pdf", 1, "old")], embedder)
    new = make_chunk("a-1.pdf", 1, "new")
    assert index.extended([new], embedder).chunks == [new]
