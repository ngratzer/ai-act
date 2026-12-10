import json
import httpx
import pytest

from eurlex_search.embed import EmbeddingError, MistralEmbedder


def make_client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_embed_batches_and_orders_by_index():
    seen_payloads = []

    def handler(request):
        payload = json.loads(request.content)
        seen_payloads.append(payload)
        texts = payload["input"]
        return httpx.Response(
            200,
            json={
                "data": [
                    {"embedding": [len(t)], "index": texts.index(t)}
                    for t in reversed(texts)
                ]
            },
        )

    embedder = MistralEmbedder("key", batch_size=2, client=make_client(handler))
    vectors = embedder.embed(["a", "bb", "ccc", "dddd", "eeeee"])

    assert len(seen_payloads) == 3
    assert seen_payloads[0]["input"] == ["a", "bb"]
    assert [v[0] for v in vectors] == [1, 2, 3, 4, 5]


def test_embed_sends_auth_and_model():
    captured = {}

    def handler(request):
        captured["auth"] = request.headers.get("Authorization")
        captured["url"] = str(request.url)
        captured["model"] = json.loads(request.content)["model"]
        return httpx.Response(200, json={"data": [{"embedding": [0.0], "index": 0}]})

    embedder = MistralEmbedder("secret", model="mistral-embed", client=make_client(handler))
    embedder.embed(["x"])
    assert captured["auth"] == "Bearer secret"
    assert captured["url"] == "https://api.mistral.ai/v1/embeddings"
    assert captured["model"] == "mistral-embed"


def test_embed_missing_key_raises():
    with pytest.raises(EmbeddingError):
        MistralEmbedder("")


def test_embed_retries_on_429_then_succeeds():
    attempts = {"n": 0}

    def handler(request):
        attempts["n"] += 1
        if attempts["n"] < 3:
            return httpx.Response(429, json={"message": "rate limited"})
        return httpx.Response(200, json={"data": [{"embedding": [1.0], "index": 0}]})

    embedder = MistralEmbedder("key", client=make_client(handler), sleep=lambda s: None)
    assert embedder.embed(["x"]) == [[1.0]]
    assert attempts["n"] == 3


def test_embed_gives_up_after_retries():
    def handler(request):
        return httpx.Response(500, json={"message": "boom"})

    embedder = MistralEmbedder("key", client=make_client(handler), sleep=lambda s: None)
    with pytest.raises(EmbeddingError):
        embedder.embed(["x"])


def test_embed_client_error_not_retried():
    attempts = {"n": 0}

    def handler(request):
        attempts["n"] += 1
        return httpx.Response(401, json={"message": "bad key"})

    embedder = MistralEmbedder("key", client=make_client(handler), sleep=lambda s: None)
    with pytest.raises(EmbeddingError):
        embedder.embed(["x"])
    assert attempts["n"] == 1
