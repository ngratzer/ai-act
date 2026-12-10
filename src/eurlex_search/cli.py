"""Command-line interface: ``eurlex-search index`` and ``eurlex-search search``."""

from __future__ import annotations

import argparse
import sys

from .chunker import chunk_document
from .config import Config
from .embed import EmbeddingError, MistralEmbedder
from .eurlex import fetch_document
from .index import connect, ensure_index, index_passages
from .parser import parse_document
from .search import hybrid_search, keyword_search, semantic_search


def _collect_passages(identifiers: list[str], cfg: Config):
    for identifier in identifiers:
        document = fetch_document(
            identifier,
            lang=cfg.fetch_lang,
            user_agent=cfg.user_agent,
            timeout=cfg.request_timeout,
        )
        parsed = parse_document(document)
        passages = chunk_document(
            parsed, max_chars=cfg.chunk_chars, overlap=cfg.chunk_overlap
        )
        print(
            f"fetched {parsed.identifier}: {len(parsed.sections)} sections, "
            f"{parsed.paragraph_count} paragraphs, {len(passages)} passages",
            file=sys.stderr,
        )
        yield parsed, passages


def _embedder(cfg: Config) -> MistralEmbedder:
    return MistralEmbedder(
        cfg.mistral_api_key or "",
        model=cfg.mistral_embed_model,
        timeout=cfg.request_timeout,
    )


def cmd_index(args: argparse.Namespace, cfg: Config) -> int:
    if not args.urls:
        print("error: provide at least one URL, OJ id or CELEX number", file=sys.stderr)
        return 2

    all_passages: list = []
    seen_docs: dict = {}
    for parsed, passages in _collect_passages(args.urls, cfg):
        seen_docs[parsed.identifier] = parsed
        all_passages.extend(passages)

    if not all_passages:
        print("error: no content extracted from the given documents", file=sys.stderr)
        return 1

    embedder = _embedder(cfg)
    print(f"embedding {len(all_passages)} passages with {embedder.model}...", file=sys.stderr)
    vectors = embedder.embed([p.text for p in all_passages])

    es = connect(cfg)
    ensure_index(es, cfg.es_index, cfg.embedding_dims, cfg.analyzer)
    indexed = index_passages(es, cfg.es_index, all_passages, vectors)
    print(f"indexed {indexed} passages into '{cfg.es_index}'", file=sys.stderr)
    return 0


def cmd_search(args: argparse.Namespace, cfg: Config) -> int:
    es = connect(cfg)
    if args.mode in {"semantic", "hybrid"}:
        embedder = _embedder(cfg)
        vector = embedder.embed([args.query])[0]
    else:
        vector = None

    if args.mode == "keyword":
        hits = keyword_search(es, cfg.es_index, args.query, k=args.k)
    elif args.mode == "semantic":
        hits = semantic_search(es, cfg.es_index, vector, k=args.k)
    else:
        hits = hybrid_search(
            es, cfg.es_index, args.query, vector, k=args.k, rrf_k=cfg.rrf_k
        )

    if not hits:
        print("no results")
        return 0
    for rank, hit in enumerate(hits, start=1):
        snippet = hit.text[: args.snippet_chars] + ("..." if len(hit.text) > args.snippet_chars else "")
        print(f"{rank}. [{hit.score:.4f}] {hit.heading}")
        print(f"   {hit.source_url}")
        print(f"   {snippet}")
        print()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eurlex-search",
        description="Index EUR-Lex documents into Elasticsearch and search them",
    )
    parser.add_argument(
        "--index", default=None, help="target Elasticsearch index (default: $ES_INDEX or eurlex)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    index_cmd = sub.add_parser("index", help="fetch, parse, embed and index documents")
    index_cmd.add_argument(
        "urls",
        nargs="*",
        help="EUR-Lex URLs, OJ ids (OJ:L_202401689) or CELEX numbers (32024R1689)",
    )
    index_cmd.set_defaults(func=cmd_index)

    search_cmd = sub.add_parser("search", help="search the index")
    search_cmd.add_argument("query", help="query text")
    search_cmd.add_argument(
        "--mode",
        choices=["hybrid", "keyword", "semantic"],
        default="hybrid",
        help="retrieval mode (default: hybrid)",
    )
    search_cmd.add_argument("-k", type=int, default=10, help="number of results")
    search_cmd.add_argument("--snippet-chars", type=int, default=240)
    search_cmd.set_defaults(func=cmd_search)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = Config()
    if args.index:
        cfg = Config(**{**cfg.__dict__, "es_index": args.index})
    try:
        return args.func(args, cfg)
    except EmbeddingError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
