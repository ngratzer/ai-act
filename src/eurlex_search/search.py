"""Hybrid retrieval: BM25 keyword search fused with kNN vector search (RRF)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Hit:
    passage_id: str
    score: float
    source_url: str
    heading: str
    text: str


def bm25_query(query: str, k: int) -> dict:
    return {
        "size": k,
        "query": {
            "multi_match": {
                "query": query,
                "fields": ["text", "heading^2", "title"],
            }
        },
        "_source": ["passage_id", "source_url", "heading", "text"],
    }


def knn_query(vector: list[float], k: int) -> dict:
    return {
        "knn": {
            "field": "embedding",
            "query_vector": vector,
            "k": k,
            "num_candidates": max(100, 10 * k),
        },
        "size": k,
        "_source": ["passage_id", "source_url", "heading", "text"],
    }


def rrf_combine(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion over several ranked id lists."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


def _to_hits(response: dict) -> list[Hit]:
    hits = []
    for rank, hit in enumerate(response.get("hits", {}).get("hits", [])):
        source = hit.get("_source", {})
        hits.append(
            Hit(
                passage_id=source.get("passage_id", hit.get("_id", "")),
                score=1.0 / (rank + 1),
                source_url=source.get("source_url", ""),
                heading=source.get("heading", ""),
                text=source.get("text", ""),
            )
        )
    return hits


def keyword_search(es, index: str, query: str, k: int = 10) -> list[Hit]:
    response = es.search(index=index, body=bm25_query(query, k))
    return _to_hits(response)


def semantic_search(es, index: str, vector: list[float], k: int = 10) -> list[Hit]:
    response = es.search(index=index, body=knn_query(vector, k))
    return _to_hits(response)


def hybrid_search(
    es,
    index: str,
    query: str,
    vector: list[float],
    k: int = 10,
    rrf_k: int = 60,
) -> list[Hit]:
    keyword = keyword_search(es, index, query, k)
    semantic = semantic_search(es, index, vector, k)
    fused = rrf_combine(
        [[hit.passage_id for hit in keyword], [hit.passage_id for hit in semantic]],
        k=rrf_k,
    )
    by_id = {hit.passage_id: hit for hit in keyword + semantic}
    return [
        Hit(
            passage_id=pid,
            score=score,
            source_url=by_id[pid].source_url,
            heading=by_id[pid].heading,
            text=by_id[pid].text,
        )
        for pid, score in fused[:k]
        if pid in by_id
    ]
