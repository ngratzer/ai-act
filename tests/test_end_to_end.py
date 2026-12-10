"""End-to-end pipeline test with in-memory fakes: no network, no server."""

import json
import math
from pathlib import Path

import httpx

from eurlex_search import index as ix
from eurlex_search import search
from eurlex_search.chunker import chunk_document
from eurlex_search.eurlex import fetch_document
from eurlex_search.embed import MistralEmbedder
from eurlex_search.parser import parse_document

FIXTURE = (Path(__file__).parent / "fixtures" / "sample_eurlex.html").read_text()


def eurlex_fake_client():
    def handler(request):
        assert "eur-lex.europa.eu" in str(request.url)
        return httpx.Response(200, text=FIXTURE)

    return httpx.Client(transport=httpx.MockTransport(handler))


def mistral_fake_client():
    def handler(request):
        texts = json.loads(request.content)["input"]
        data = []
        for i, text in enumerate(texts):
            vec = letter_histogram_vector(text)
            data.append({"embedding": vec, "index": i})
        return httpx.Response(200, json={"data": data})

    return httpx.Client(transport=httpx.MockTransport(handler))


def letter_histogram_vector(text: str, dims: int = 26) -> list[float]:
    vec = [0.0] * dims
    for char in text.lower():
        if "a" <= char <= "z":
            vec[ord(char) - ord("a")] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class FakeES:
    def __init__(self):
        self.docs: dict = {}
        self.mapping = None

    class _Indices:
        def __init__(self, outer):
            self._outer = outer

        def exists(self, index):
            return bool(self._outer.docs) or index in self._outer.created

        def create(self, index, body):
            self._outer.created.add(index)
            self._outer.mapping = body

    def __post_init__(self):
        self.created = set()
        self.indices = FakeES._Indices(self)

    def __init__(self):
        self.docs = {}
        self.created = set()
        self.mapping = None
        self.indices = FakeES._Indices(self)

    def bulk(self, operations=None, body=None, **kwargs):
        ops = operations if operations is not None else body
        for op in ops:
            self.docs[op["_id"]] = op["_source"]
        return {"errors": False, "items": [{"index": {"status": 201}} for _ in ops]}

    def search(self, index, body):
        if "knn" in body:
            query_vector = body["knn"]["query_vector"]
            ranked = sorted(
                self.docs.items(),
                key=lambda item: -sum(a * b for a, b in zip(item[1]["embedding"], query_vector)),
            )
        else:
            terms = [t for t in body["query"]["multi_match"]["query"].lower().split() if t]

            def score(doc):
                hay = " ".join(str(doc[1].get(f, "")) for f in ("text", "heading", "title")).lower()
                return sum(term in hay for term in terms)

            ranked = sorted(self.docs.items(), key=lambda item: -score(item))
        return {
            "hits": {
                "hits": [
                    {
                        "_id": pid,
                        "_score": 1.0,
                        "_source": {k: v for k, v in doc.items() if k != "embedding"},
                    }
                    for pid, doc in ranked[: body.get("size", 10)]
                ]
            }
        }


def test_full_pipeline_fetch_to_hybrid_search():
    document = fetch_document("OJ:L_202401689", client=eurlex_fake_client())
    parsed = parse_document(document)
    assert parsed.identifier == "OJ:L_202401689"
    passages = chunk_document(parsed, max_chars=1200, overlap=150)
    assert len(passages) == 3

    embedder = MistralEmbedder("test-key", client=mistral_fake_client())
    vectors = embedder.embed([p.text for p in passages])

    es = FakeES()
    ix.ensure_index(es, "eurlex", dims=26, analyzer="standard")
    assert es.mapping["mappings"]["properties"]["embedding"]["dims"] == 26
    indexed = ix.index_passages(es, "eurlex", passages, vectors)
    assert indexed == 3
    assert len(es.docs) == 3

    query_text = "Testanforderungen des Anhangs III"
    query_vector = embedder.embed([query_text])[0]

    keyword_hits = search.keyword_search(es, "eurlex", query_text, k=3)
    assert keyword_hits, "keyword side returned nothing"
    semantic_hits = search.semantic_search(es, "eurlex", query_vector, k=3)
    assert semantic_hits, "semantic side returned nothing"

    hybrid = search.hybrid_search(es, "eurlex", query_text, query_vector, k=4)
    assert len(hybrid) == 3
    top = es.docs[hybrid[0].passage_id]
    assert "Anhangs III" in top["text"]
    assert all(hit.source_url == document.source_url for hit in hybrid)
