"""Parse EUR-Lex HTML into structured sections.

EUR-Lex HTML renderings mark up headings with classes such as ``ti-art``,
``ti-section`` and ``oj-ti-*`` and numbered paragraphs with ``norm``. The
parser walks the main content area in document order and attaches every
paragraph to the nearest preceding headings, so each section carries the
hierarchy it sits under (e.g. section title > article title).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from bs4 import BeautifulSoup, NavigableString, Tag

_HEADING_CLASS_RE = re.compile(r"(^|\s)((oj-)?ti-(art|section|div|grseq)|oj-ti)")
_NORM_CLASS_RE = re.compile(r"(^|\s)(oj-)?norm(\s|$)")
_SKIP_TAGS = {"script", "style", "nav", "header", "footer", "form"}
_CONTENT_SELECTORS = ("#text0001", "div.document", "div.eli-container", "#pub_1", "body")


@dataclass
class Section:
    heading_path: tuple[str, ...]
    text: str
    paragraphs: list[str] = field(default_factory=list)


@dataclass
class ParsedDocument:
    identifier: str
    source_url: str
    title: str
    sections: list[Section]

    @property
    def paragraph_count(self) -> int:
        return sum(len(s.paragraphs) for s in self.sections)


def _classify(tag: Tag) -> str | None:
    classes = " ".join(tag.get("class", []))
    if tag.name in {"h1", "h2", "h3", "h4", "h5", "h6"}:
        return "heading"
    if _HEADING_CLASS_RE.search(classes):
        return "heading"
    if tag.name == "p" or _NORM_CLASS_RE.search(classes):
        return "paragraph"
    return None


def _clean_text(tag: Tag) -> str:
    return re.sub(r"\s+", " ", tag.get_text(" ", strip=True)).strip()


def _content_root(soup: BeautifulSoup) -> Tag:
    for selector in _CONTENT_SELECTORS:
        found = soup.select_one(selector)
        if found is not None:
            return found
    return soup


def parse_title(soup: BeautifulSoup) -> str:
    main = _content_root(soup)
    for candidate in main.find_all(["h1", "h2"]):
        text = _clean_text(candidate)
        if text:
            return text
    if soup.title is not None and soup.title.string:
        return re.sub(r"\s+", " ", soup.title.string).strip()
    return ""


def parse_document(document) -> ParsedDocument:
    """Parse a :class:`eurlex_search.eurlex.Document` into sections."""
    soup = BeautifulSoup(document.html, "html.parser")
    root = _content_root(soup)
    title = parse_title(soup)

    headings: list[str] = []
    sections: list[Section] = []
    current_paragraphs: list[str] = []

    def flush() -> None:
        if current_paragraphs:
            path = tuple(headings[-2:]) if headings else (title,) if title else ()
            sections.append(
                Section(
                    heading_path=path,
                    text=" ".join(current_paragraphs),
                    paragraphs=list(current_paragraphs),
                )
            )
            current_paragraphs.clear()

    def visit(tag: Tag) -> None:
        for element in tag.children:
            if isinstance(element, NavigableString):
                continue
            if not isinstance(element, Tag) or element.name in _SKIP_TAGS:
                continue
            kind = _classify(element)
            if kind == "heading":
                flush()
                headings.append(_clean_text(element))
            elif kind == "paragraph":
                text = _clean_text(element)
                if text:
                    current_paragraphs.append(text)
            else:
                visit(element)

    visit(root)
    flush()

    return ParsedDocument(
        identifier=document.identifier,
        source_url=document.source_url,
        title=title,
        sections=sections,
    )
