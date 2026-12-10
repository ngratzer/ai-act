"""Fetch documents from EUR-Lex.

Accepts full ``legal-content/.../TXT/HTML`` URLs, ``OJ:`` identifiers such as
``OJ:L_202401689`` and CELEX numbers such as ``32024R1689``, and resolves all
of them to the HTML rendering of the document.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import httpx

EURLEX_BASE = "https://eur-lex.europa.eu"
LEGAL_CONTENT_PATH = "/legal-content/{lang}/TXT/HTML/?uri={uri}"

_OJ_URI_RE = re.compile(r"^[Oo][Jj]:[\w.]+$")
_CELEX_RE = re.compile(r"^\d{1,5}[A-Za-z]\d{3,}[A-Za-z0-9().+-]*$")
_URI_PARAM_RE = re.compile(r"[?&]uri=([^&#]+)")


@dataclass(frozen=True)
class Document:
    identifier: str
    source_url: str
    html: str


def normalize_identifier(raw: str) -> str:
    """Turn a URL, OJ id or CELEX number into a canonical ``uri`` value."""
    value = raw.strip()
    if value.lower().startswith("http://") or value.lower().startswith("https://"):
        match = _URI_PARAM_RE.search(value)
        if match:
            return match.group(1)
        raise ValueError(f"URL is not a EUR-Lex document URL: {raw}")
    if _OJ_URI_RE.match(value):
        return f"OJ:{value.split(':', 1)[1]}"
    if _CELEX_RE.match(value):
        return f"CELEX:{value}"
    raise ValueError(f"Unrecognised EUR-Lex identifier: {raw}")


def html_url(identifier: str, lang: str = "DE") -> str:
    uri = normalize_identifier(identifier)
    return EURLEX_BASE + LEGAL_CONTENT_PATH.format(lang=lang.upper(), uri=uri)


def fetch_document(
    identifier: str,
    *,
    lang: str = "DE",
    user_agent: str = "eurlex-search/0.1",
    timeout: float = 60.0,
    client: httpx.Client | None = None,
) -> Document:
    """Download the HTML rendering of a EUR-Lex document."""
    url = html_url(identifier, lang=lang)
    headers = {
        "User-Agent": user_agent,
        "Accept": "text/html,application/xhtml+xml",
        "Accept-Language": lang,
    }
    if client is not None:
        response = client.get(url, headers=headers)
    else:
        with httpx.Client(timeout=timeout, follow_redirects=True) as own:
            response = own.get(url, headers=headers)
    response.raise_for_status()
    uri = normalize_identifier(identifier)
    return Document(identifier=uri, source_url=url, html=response.text)
