"""Checks against the real reports, index and models. Each skips if its data is absent."""

from __future__ import annotations

from pathlib import Path

import pytest

from conftest import FakeLLM
from finrag.config import Settings
from finrag.engine import Engine
from finrag.evaluation.dataset import find_bad_quotes, load_golden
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


@pytest.mark.slow
def test_real_index_and_models_find_alphabet_revenue(monkeypatch: pytest.MonkeyPatch) -> None:
    if not (INDEX / "manifest.json").exists():
        pytest.skip("data/index is missing: run `finrag ingest`")
    hub = pytest.importorskip("huggingface_hub")
    settings = Settings(_env_file=None, reports_dir=REPORTS, index_dir=INDEX)
    for model in (settings.embedding_model, settings.reranker_model):
        if not isinstance(hub.try_to_load_from_cache(model, "config.json"), str):
            pytest.skip(f"{model} is not downloaded")
    monkeypatch.setattr(hub.constants, "HF_HUB_OFFLINE", True)
    engine = Engine(
        settings,
        Index.load(INDEX, manifest_for(settings)),
        LocalEmbedder(settings.embedding_model),
        LocalReranker(settings.reranker_model),
        FakeLLM(),
    )
    hits = engine.search("What were Alphabet's total revenues in 2023?")
    assert {hit.chunk.source for hit in hits} == {"alphabet-2023.pdf"}
    assert any("307,394" in hit.chunk.text for hit in hits)
