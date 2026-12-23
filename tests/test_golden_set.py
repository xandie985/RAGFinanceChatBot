"""Checks against the real reports, index and models. Each skips if its data is absent."""

from __future__ import annotations

from pathlib import Path

import pytest

from conftest import FakeLLM
from finrag.config import Settings
from finrag.engine import Engine
from finrag.evaluation.dataset import find_bad_quotes, load_golden
from finrag.evaluation.metrics import retrieval_scores
from finrag.index import Index, manifest_for
from finrag.ingest import read_pages
from finrag.models import LocalEmbedder, LocalReranker

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "eval" / "golden.jsonl"
REPORTS = ROOT / "data" / "reports"
INDEX = ROOT / "data" / "index"


@pytest.mark.slow
def test_every_golden_quote_is_on_the_page_it_cites() -> None:
    if not GOLDEN.exists():
        pytest.skip("eval/golden.jsonl is missing")
    if not any(REPORTS.glob("*.pdf")):
        pytest.skip("data/reports has no PDFs")
    questions = load_golden(GOLDEN)
    assert questions
    sources = {item.source for q in questions for group in q.evidence for item in group}
    pages = {
        (page.source, page.number): page.text
        for source in sources
        for page in read_pages(REPORTS / source)
    }
    assert find_bad_quotes(questions, pages) == []


@pytest.fixture(scope="module")
def engine() -> Engine:
    if not (INDEX / "manifest.json").exists():
        pytest.skip("data/index is missing: run `finrag ingest`")
    settings = Settings(_env_file=None, reports_dir=REPORTS, index_dir=INDEX)
    return Engine(
        settings,
        Index.load(INDEX, manifest_for(settings)),
        LocalEmbedder(settings.embedding_model),
        LocalReranker(settings.reranker_model),
        FakeLLM(),
    )


@pytest.mark.slow
def test_real_index_and_models_find_alphabet_revenue(engine: Engine) -> None:
    hits = engine.search("What were Alphabet's total revenues in 2023?")
    assert {hit.chunk.source for hit in hits} == {"alphabet-2023.pdf"}
    assert any("307,394" in hit.chunk.text for hit in hits)


@pytest.mark.slow
def test_recall_does_not_regress(engine: Engine) -> None:
    """Measured at 0.93 on both splits; the floor leaves room for a few questions to flip."""
    questions = [q for q in load_golden(GOLDEN) if q.type != "unanswerable"]
    recalls = [
        retrieval_scores(q, [hit.chunk for hit in engine.search(q.question)])["recall"]
        for q in questions
    ]
    assert sum(recalls) / len(recalls) >= 0.85
