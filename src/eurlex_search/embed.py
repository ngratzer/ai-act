"""Embeddings via the Mistral API (``mistral-embed`` model)."""

from __future__ import annotations

import time

import httpx

MISTRAL_EMBEDDINGS_URL = "https://api.mistral.ai/v1/embeddings"
BATCH_SIZE = 32
MAX_RETRIES = 3


class EmbeddingError(RuntimeError):
    pass


class MistralEmbedder:
    def __init__(
        self,
        api_key: str,
        *,
        model: str = "mistral-embed",
        batch_size: int = BATCH_SIZE,
        timeout: float = 60.0,
        client: httpx.Client | None = None,
        sleep=time.sleep,
    ) -> None:
        if not api_key:
            raise EmbeddingError(
                "MISTRAL_API_KEY is not set; embeddings require the Mistral API"
            )
        self.api_key = api_key
        self.model = model
        self.batch_size = batch_size
        self.timeout = timeout
        self._client = client
        self._sleep = sleep

    def _request(self, texts: list[str]) -> list[list[float]]:
        headers = {"Authorization": f"Bearer {self.api_key}"}
        payload = {"model": self.model, "input": texts}

        def call(client: httpx.Client) -> httpx.Response:
            return client.post(
                MISTRAL_EMBEDDINGS_URL,
                json=payload,
                headers=headers,
                timeout=self.timeout,
            )

        last_error: Exception | None = None
        for attempt in range(MAX_RETRIES):
            try:
                response = call(self._client) if self._client else call(httpx.Client())
                if response.status_code == 429 or response.status_code >= 500:
                    last_error = EmbeddingError(
                        f"Mistral API returned {response.status_code}: {response.text[:200]}"
                    )
                elif response.status_code >= 400:
                    raise EmbeddingError(
                        f"Mistral API returned {response.status_code}: {response.text[:200]}"
                    )
                else:
                    data = response.json().get("data", [])
                    ordered = sorted(data, key=lambda item: item.get("index", 0))
                    return [item["embedding"] for item in ordered]
            except httpx.HTTPError as exc:
                last_error = exc
            self._sleep(2**attempt)
        raise EmbeddingError(f"embedding request failed after retries: {last_error}")

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            vectors.extend(self._request(texts[start : start + self.batch_size]))
        return vectors
