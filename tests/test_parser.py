from pathlib import Path

from eurlex_search.eurlex import Document
from eurlex_search.parser import parse_document

FIXTURE = (Path(__file__).parent / "fixtures" / "sample_eurlex.html").read_text()


def make_document():
    return Document(
        identifier="OJ:L_999999999",
        source_url="https://eur-lex.europa.eu/legal-content/DE/TXT/HTML/?uri=OJ:L_999999999",
        html=FIXTURE,
    )


def test_parses_title():
    parsed = parse_document(make_document())
    assert "SYNTHETISCHE TESTVERORDNUNG" in parsed.title


def test_parses_paragraphs_under_headings():
    parsed = parse_document(make_document())
    assert parsed.paragraph_count == 4
    texts = [p for s in parsed.sections for p in s.paragraphs]
    assert any("ersten Absatz des ersten Artikels" in t for t in texts)


def test_headings_attached_to_sections():
    parsed = parse_document(make_document())
    article_sections = [s for s in parsed.sections if s.heading_path]
    assert any("Artikel 1 Gegenstand" in " > ".join(s.heading_path) for s in article_sections)
    assert any("Artikel 3" in " > ".join(s.heading_path) for s in article_sections)


def test_section_text_is_joined_paragraphs():
    parsed = parse_document(make_document())
    joined = " ".join(s.text for s in parsed.sections)
    assert "Anhangs III" in joined
