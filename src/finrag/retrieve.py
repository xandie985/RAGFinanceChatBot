"""Hybrid retrieval: route by company, fuse dense and keyword rankings, then rerank."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from itertools import zip_longest
from typing import Literal

import numpy as np

from finrag.index import Index
from finrag.models import Embedder, Reranker, Vectors
from finrag.schema import Hit

RRF_K = 60  # the constant from Cormack et al. (2009); not tuned here
ALIASES = {"google": "alphabet", "youtube": "alphabet", "azure": "microsoft"}


@dataclass(frozen=True)
class RetrievalConfig:
    """Which stages run. The evaluation switches them on one at a time."""

    ranking: Literal["dense", "bm25", "hybrid"] = "hybrid"
    route: bool = True
    rerank: bool = True
    k_per_company: bool = True  # give each company its own k passages, not a share of k


def companies_mentioned(query: str, titles: dict[str, str]) -> list[str]:
    """Return the sources whose company is named in the query.

    If several reports cover the same company they are all returned.
    """
    words = re.findall(r"\w+", query.lower())
    text = " ".join([*words, *(ALIASES[word] for word in words if word in ALIASES)])
    names = {source: company_name(title) for source, title in titles.items()}
    return [source for source, name in names.items() if name and f" {name} " in f" {text} "]


def company_name(title: str) -> str:
    """``The Home Depot 2023 annual report`` becomes ``home depot``."""
    words = re.findall(r"\w+", title.lower().removesuffix("annual report"))
    words = [word for word in words if not word.isdigit()]
    return " ".join(words[1:] if words[:1] == ["the"] else words)


def reciprocal_rank_fusion(rankings: Iterable[Sequence[int]]) -> list[int]:
    """Merge rankings by position only: cosine and BM25 scores are not comparable."""
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] += 1.0 / (RRF_K + rank)
    return sorted(scores, key=lambda item: (-scores[item], item))


class Retriever:
    def __init__(
        self,
        index: Index,
        embedder: Embedder,
        reranker: Reranker | None = None,
        candidates: int = 30,
    ) -> None:
        self.index = index
        self.embedder = embedder
        self.reranker = reranker
        self.candidates = candidates

    def search(self, query: str, k: int, config: RetrievalConfig | None = None) -> list[Hit]:
        config = config or RetrievalConfig()
        sources = companies_mentioned(query, self.index.titles) if config.route else []
        if not sources:
            return self._search_within(query, k, config, None)
        # One ranked list per company, interleaved, so each side of a comparison is ranked early.
        lists = [self._search_within(query, k, config, {source}) for source in sources]
        merged = [hit for tier in zip_longest(*lists) for hit in tier if hit is not None]
        return merged if config.k_per_company else merged[:k]

    def _search_within(
        self, query: str, k: int, config: RetrievalConfig, sources: Collection[str] | None
    ) -> list[Hit]:
        rankings = []
        if config.ranking in ("dense", "hybrid"):
            scores = self.index.dense_scores(self.embedder.embed_query(query))
            rankings.append(self._top(scores, sources))
        if config.ranking in ("bm25", "hybrid"):
            rankings.append(self._top(self.index.bm25_scores(query), sources))
        order = reciprocal_rank_fusion(rankings)[: self.candidates]
        chunks = [self.index.chunks[i] for i in order]

        if config.rerank and self.reranker is not None and chunks:
            relevance = self.reranker.score(query, [self.index.indexed_text(c) for c in chunks])
            ranked = sorted(zip(chunks, relevance, strict=True), key=lambda pair: -pair[1])
            return [Hit(chunk, score) for chunk, score in ranked[:k]]
        return [Hit(chunk, 1.0 / rank) for rank, chunk in enumerate(chunks[:k], start=1)]

    def _top(self, scores: Vectors, sources: Collection[str] | None) -> list[int]:
        order = np.argsort(-scores, kind="stable")
        chunks = self.index.chunks
        allowed = (int(i) for i in order if sources is None or chunks[i].source in sources)
        return [i for i, _ in zip(allowed, range(self.candidates), strict=False)]
