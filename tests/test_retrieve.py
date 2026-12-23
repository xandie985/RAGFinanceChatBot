from __future__ import annotations

import pytest

from conftest import CORPUS, FakeEmbedder, FakeReranker, make_chunk
from finrag.index import Index
from finrag.retrieve import (
    RetrievalConfig,
    Retriever,
    companies_mentioned,
    reciprocal_rank_fusion,
)

TITLES = {chunk.source: chunk.title for chunk in CORPUS}


def test_rank_fusion_matches_a_hand_computed_example() -> None:
    # 0: 1/61 + 1/62   2: 1/63 + 1/61   1: 1/62   3: 1/63
    assert reciprocal_rank_fusion([[0, 1, 2], [2, 0, 3]]) == [0, 2, 1, 3]


def test_rank_fusion_prefers_agreement_over_one_first_place() -> None:
    assert reciprocal_rank_fusion([[1, 2], [3, 2]])[0] == 2


def test_rank_fusion_breaks_ties_by_position_in_the_corpus() -> None:
    assert reciprocal_rank_fusion([[7], [3]]) == [3, 7]


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Google revenue", ["alphabet"]),
        ("How did YouTube ads do?", ["alphabet"]),
        ("Azure growth", ["microsoft"]),
        ("What is NVIDIA's margin?", ["nvidia"]),
        ("Compare Microsoft and Alphabet", ["alphabet", "microsoft"]),
        ("What was total revenue?", []),
        ("metamicrosoftware pineapple", []),
    ],
)
def test_routing_by_company_name(query: str, expected: list[str]) -> None:
    assert companies_mentioned(query, TITLES) == [f"{name}-2023.pdf" for name in expected]


def test_every_report_of_a_named_company_is_searched() -> None:
    titles = {"a": "Alphabet 2022 annual report", "b": "Alphabet 2023 annual report"}
    assert companies_mentioned("google", titles) == ["a", "b"]


@pytest.fixture
def retriever(index: Index, embedder: FakeEmbedder) -> Retriever:
    return Retriever(index, embedder, FakeReranker())


def test_named_company_restricts_the_results(retriever: Retriever) -> None:
    hits = retriever.search("Nvidia total revenue million 2023", k=5)
    assert {hit.chunk.source for hit in hits} == {"nvidia-2023.pdf"}


def test_comparison_interleaves_both_companies(retriever: Retriever) -> None:
    hits = retriever.search("Alphabet versus Microsoft total revenue", k=4)
    assert [hit.chunk.source.split("-")[0] for hit in hits] == [
        "alphabet",
        "microsoft",
        "alphabet",
        "microsoft",
    ]


@pytest.mark.parametrize(("per_company", "expected"), [(True, (3, 1)), (False, (2, 1))])
def test_each_company_gets_its_own_passages(
    embedder: FakeEmbedder, per_company: bool, expected: tuple[int, int]
) -> None:
    chunks = [make_chunk("alphabet-2023.pdf", p, "cloud revenue growth") for p in range(1, 9)]
    chunks.append(make_chunk("microsoft-2023.pdf", 1, "unrelated text"))
    hits = Retriever(Index.build(chunks, embedder), embedder).search(
        "Alphabet and Microsoft cloud revenue growth", 3, RetrievalConfig(k_per_company=per_company)
    )
    sources = [hit.chunk.source for hit in hits]
    counts = sources.count("alphabet-2023.pdf"), sources.count("microsoft-2023.pdf")
    assert counts == expected


def test_reranker_reorders_and_sets_the_scores(index: Index, embedder: FakeEmbedder) -> None:
    reranker = FakeReranker(lambda _, passage: 9.0 if "Gaming" in passage else 0.1)
    hits = Retriever(index, embedder, reranker).search("data center record", k=2)
    assert (hits[0].chunk.text.split()[0], hits[0].score) == ("Gaming", 9.0)


def test_reranker_sees_only_the_candidates_with_their_titles(
    index: Index, embedder: FakeEmbedder
) -> None:
    reranker = FakeReranker()
    Retriever(index, embedder, reranker, candidates=2).search("total revenue", k=5)
    (_, passages), *_ = reranker.calls
    assert len(passages) == 2
    assert all("annual report\n" in passage for passage in passages)


@pytest.mark.parametrize("rerank", [True, False])
def test_rerank_switch(index: Index, embedder: FakeEmbedder, rerank: bool) -> None:
    reranker = FakeReranker()
    hits = Retriever(index, embedder, reranker).search("revenue", 3, RetrievalConfig(rerank=rerank))
    assert bool(reranker.calls) is rerank
    if not rerank:
        assert [hit.score for hit in hits] == [1.0, 0.5, pytest.approx(1 / 3)]


def test_routing_can_be_switched_off(retriever: Retriever) -> None:
    hits = retriever.search("Nvidia total revenue", 6, RetrievalConfig(route=False))
    assert len({hit.chunk.source for hit in hits}) > 1


class CountingEmbedder(FakeEmbedder):
    queries = 0

    def embed_query(self, text: str):  # type: ignore[no-untyped-def]
        self.queries += 1
        return super().embed_query(text)


@pytest.mark.parametrize(
    ("ranking", "embeds", "keywords"),
    [("dense", 1, False), ("bm25", 0, True), ("hybrid", 1, True)],
)
def test_ranking_switch_runs_only_the_chosen_retrievers(
    index: Index,
    monkeypatch: pytest.MonkeyPatch,
    ranking: str,
    embeds: int,
    keywords: bool,
) -> None:
    searched: list[str] = []
    original = index.bm25_scores
    monkeypatch.setattr(index, "bm25_scores", lambda q: searched.append(q) or original(q))
    embedder = CountingEmbedder()
    config = RetrievalConfig(ranking=ranking, rerank=False)  # type: ignore[arg-type]
    Retriever(index, embedder).search("revenue", 3, config)
    assert (embedder.queries, bool(searched)) == (embeds, keywords)


def test_no_duplicate_hits_after_fusion(retriever: Retriever) -> None:
    ids = [hit.chunk.id for hit in retriever.search("revenue", k=20)]
    assert len(ids) == len(set(ids)) == len(CORPUS)
