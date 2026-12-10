"""Index passages into Elasticsearch (BM25 text + dense vectors)."""

from __future__ import annotations

from elasticsearch import Elasticsearch


def connect(cfg) -> Elasticsearch:
    kwargs: dict = {"hosts": [cfg.es_url], "request_timeout": 120}
    if cfg.es_api_key:
        kwargs["api_key"] = cfg.es_api_key
    return Elasticsearch(**kwargs)


def index_mapping(dims: int, analyzer: str) -> dict:
    return {
        "settings": {"number_of_shards": 1, "number_of_replicas": 0},
        "mappings": {
            "properties": {
                "doc_id": {"type": "keyword"},
                "passage_id": {"type": "keyword"},
                "source_url": {"type": "keyword"},
                "title": {"type": "text"},
                "heading": {"type": "text"},
                "text": {"type": "text", "analyzer": analyzer},
                "position": {"type": "integer"},
                "embedding": {
                    "type": "dense_vector",
                    "dims": dims,
                    "index": True,
                    "similarity": "cosine",
                },
            }
        },
    }


def ensure_index(es: Elasticsearch, index: str, dims: int, analyzer: str) -> None:
    if not es.indices.exists(index=index):
        es.indices.create(index=index, body=index_mapping(dims, analyzer))


def index_passages(es: Elasticsearch, index: str, passages, embeddings) -> int:
    actions = []
    for passage, vector in zip(passages, embeddings):
        actions.append(
            {
                "_op_type": "index",
                "_index": index,
                "_id": passage.passage_id,
                "_source": {
                    "doc_id": passage.doc_id,
                    "passage_id": passage.passage_id,
                    "source_url": passage.source_url,
                    "title": passage.title,
                    "heading": passage.heading,
                    "text": passage.text,
                    "position": passage.position,
                    "embedding": vector,
                },
            }
        )
    response = es.bulk(operations=actions, refresh="wait_for")
    errors = [
        item
        for item in response.get("items", [])
        if (item.get("index") or item.get("create") or {}).get("error")
    ]
    if errors:
        raise RuntimeError(f"{len(errors)} indexing operations failed: {errors[0]}")
    return len(actions)


def delete_document(es: Elasticsearch, index: str, doc_id: str) -> None:
    es.delete_by_query(
        index=index,
        body={"query": {"term": {"doc_id": doc_id}}},
        refresh=True,
    )
