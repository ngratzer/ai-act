from pathlib import Path

from eurlex_search.chunker import chunk_document
from eurlex_search.eurlex import Document
from eurlex_search.parser import parse_document

FIXTURE = (Path(__file__).parent / "fixtures" / "sample_eurlex.html").read_text()


def make_passages():
    document = Document(identifier="CELEX:32024R1689", source_url="https://x", html=FIXTURE)
    parsed = parse_document(document)
    return chunk_document(parsed, max_chars=1200, overlap=150)


def test_passages_have_stable_ids():
    passages = make_passages()
    ids = [p.passage_id for p in passages]
    assert len(ids) == len(set(ids))
    assert ids[0].startswith("CELEX:32024R1689-")


def test_passages_carry_source_metadata():
    passages = make_passages()
    for passage in passages:
        assert passage.source_url == "https://x"
        assert passage.title
        assert passage.position >= 0


def test_passage_text_starts_with_heading_prefix():
    passages = make_passages()
    with_prefix = [p for p in passages if p.heading]
    assert with_prefix, "expected at least one passage with a heading path"
    for passage in with_prefix:
        assert passage.text.startswith(passage.heading + ": ")


def test_long_paragraph_is_split():
    from eurlex_search.chunker import _split_long

    text = ". ".join(f"Satz Nummer {i} hat etwas Inhalt" for i in range(200)) + "."
    chunks = _split_long(text, max_chars=500, overlap=80)
    assert len(chunks) > 1
    assert all(len(c) <= 500 for c in chunks)


def test_no_passage_exceeds_budget_by_default():
    passages = make_passages()
    assert all(len(p.text) <= 1200 for p in passages)
