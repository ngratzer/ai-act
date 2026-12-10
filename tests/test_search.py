from eurlex_search.search import Hit, hybrid_search, rrf_combine


def test_rrf_fuses_rankings_preferring_consensus():
    fused = rrf_combine([["a", "b", "c"], ["a", "d"], ["b"]], k=60)
    scores = dict(fused)
    assert scores["a"] > scores["b"] > scores["c"]
    assert scores["b"] > scores["d"]


def test_rrf_single_ranking_preserves_order():
    fused = rrf_combine([["x", "y", "z"]], k=60)
    assert [pid for pid, _ in fused] == ["x", "y", "z"]


def test_rrf_empty_rankings():
    assert rrf_combine([], k=60) == []


class FakeES:
    def __init__(self, keyword_hits, semantic_hits):
        self.keyword_hits = keyword_hits
        self.semantic_hits = semantic_hits
        self.calls = []

    def search(self, index, body):
        self.calls.append(body)
        if "knn" in body:
            hits = self.semantic_hits
        else:
            hits = self.keyword_hits
        return {
            "hits": {
                "hits": [
                    {"_id": pid, "_score": 1.0, "_source": {"passage_id": pid, "source_url": "u", "heading": "h", "text": "t"}}
                    for pid in hits
                ]
            }
        }


def test_hybrid_search_merges_and_truncates():
    es = FakeES(["a", "b", "c"], ["b", "d"])
    hits = hybrid_search(es, "idx", "query", [0.1, 0.2], k=3)
    assert [h.passage_id for h in hits] == ["b", "a", "d"]
    assert all(h.text == "t" for h in hits)
    assert len(es.calls) == 2


def test_hybrid_search_handles_empty_sides():
    es = FakeES([], ["b"])
    hits = hybrid_search(es, "idx", "query", [0.1], k=5)
    assert [h.passage_id for h in hits] == ["b"]
    es = FakeES(["a"], [])
    assert [h.passage_id for h in hybrid_search(es, "idx", "q", [0.1], k=5)] == ["a"]


def test_hit_fields():
    hit = Hit("p1", 0.5, "url", "heading", "text")
    assert hit.passage_id == "p1"
