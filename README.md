# eurlex-search

Index EU legal documents from [EUR-Lex](https://eur-lex.europa.eu) into Elasticsearch and search
them with hybrid retrieval: BM25 keyword search fused with semantic kNN search over Mistral
embeddings (Reciprocal Rank Fusion).

## How it works

```
EUR-Lex URL / OJ id / CELEX number
        │  fetch_document()     eurlex.py     — resolve ids, download the HTML rendering
        │  parse_document()     parser.py     — headings + paragraphs from EUR-Lex markup
        │  chunk_document()     chunker.py    — heading-scoped passages (~1200 chars, overlap)
        │  MistralEmbedder      embed.py      — mistral-embed, batched, retried
        ▼
Elasticsearch  (BM25 text field + dense_vector 1024-dim, cosine)
        │  hybrid_search()      search.py     — multi_match + kNN fused with RRF (k=60)
        ▼
ranked passages with source URL and heading path
```

## Setup

```bash
pip install .            # or: pip install -e ".[dev]" for tests
cp .env.example .env     # then set MISTRAL_API_KEY
docker compose up -d     # starts Elasticsearch 8 on localhost:9200 (no auth, local only)
```

Required configuration:

| Variable | Purpose |
| --- | --- |
| `MISTRAL_API_KEY` | Mistral embeddings; required for `semantic`/`hybrid` modes |
| `ES_URL` | Elasticsearch endpoint (default `http://localhost:9200`) |
| `ES_INDEX` | Target index (default `eurlex`) |
| `EURLEX_LANG` | Language of the EUR-Lex rendering (default `DE`) |
| `ES_ANALYZER` | BM25 analyzer; use `german` for German legal text |

See `.env.example` for all options.

## Usage

Index documents — any mix of full EUR-Lex URLs, `OJ:` identifiers and CELEX numbers:

```bash
eurlex-search index "https://eur-lex.europa.eu/legal-content/DE/TXT/HTML/?uri=OJ:L_202401689"
eurlex-search index OJ:L_202401689 32024R1689
```

Search:

```bash
eurlex-search search "Anforderungen an Hochrisiko-KI-Systeme" --mode hybrid -k 10
eurlex-search search "risk management system" --mode keyword   # no API key needed
eurlex-search search "_transparente KI-Modelle_" --mode semantic
```

Example output:

```
1. [0.0331] KAPITEL III > Artikel 9 Risikomanagement
   https://eur-lex.europa.eu/legal-content/DE/TXT/HTML/?uri=OJ:L_202401689
   KAPITEL III > Artikel 9 Risikomanagement: Systeme mit Hochrisiko ...
```

## Notes

- **Chunking**: passages carry their heading path (e.g. `KAPITEL III > Artikel 9`), which is
  indexed separately and boosted in the BM25 query, so queries naming an article rank its text.
- **Fusion**: hybrid mode runs a `multi_match` query and a kNN search, then combines both result
  lists with Reciprocal Rank Fusion (`score = Σ 1/(60 + rank)`), which is robust to the very
  different score scales of BM25 and cosine similarity.
- **EUR-Lex politeness**: the fetcher sends a descriptive `User-Agent` (`EURLEX_USER_AGENT`) and
  one request per document. Respect the [EUR-Lex reuse policy](https://eur-lex.europa.eu/legal-notice).
- **Embedding dimensions**: `mistral-embed` produces 1024-dim vectors (`EMBEDDING_DIMS`). If you
  switch models, delete the index before re-indexing because the mapping stores `dims`.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The suite (28 tests) runs fully offline: EUR-Lex HTTP, Mistral API and Elasticsearch are all
faked in-memory, including an end-to-end pipeline test from fetch to hybrid search.

## Limitations

- The HTML parser targets EUR-Lex's standard `TXT/HTML` renderings; exotic formats (PDF-only
  documents, scanned OJs) are not supported.
- Re-indexing the same document upserts passages by id (`<uri>-<position>`); content changes that
  shift paragraph boundaries leave stale passages behind. Delete first if unsure:
  the `doc_id` equals the canonical URI (e.g. `OJ:L_202401689`).
- No auth is configured on the bundled docker-compose Elasticsearch; do not expose it.
