import pytest

from eurlex_search.eurlex import Document, fetch_document, html_url, normalize_identifier


def test_oj_identifier_normalized():
    assert normalize_identifier("OJ:L_202401689") == "OJ:L_202401689"
    assert normalize_identifier("oj:l_202401689") == "OJ:l_202401689"


def test_celex_number_normalized():
    assert normalize_identifier("32024R1689") == "CELEX:32024R1689"


def test_url_uri_param_extracted():
    url = "https://eur-lex.europa.eu/legal-content/DE/TXT/HTML/?uri=OJ:L_202401689#tit_1"
    assert normalize_identifier(url) == "OJ:L_202401689"


def test_url_without_uri_param_rejected():
    with pytest.raises(ValueError):
        normalize_identifier("https://example.com/page")


def test_html_url_built_from_celex():
    assert (
        html_url("32024R1689", lang="de")
        == "https://eur-lex.europa.eu/legal-content/DE/TXT/HTML/?uri=CELEX:32024R1689"
    )


def test_fetch_document_uses_injected_client():
    class FakeResponse:
        status_code = 200
        text = "<html><body>ok</body></html>"

        def raise_for_status(self):
            pass

    class FakeClient:
        def __init__(self):
            self.captured = None

        def get(self, url, headers=None):
            self.captured = (url, headers)
            return FakeResponse()

    client = FakeClient()
    document = fetch_document("32024R1689", lang="DE", client=client)
    assert document.identifier == "CELEX:32024R1689"
    assert "eur-lex.europa.eu/legal-content/DE/TXT/HTML" in document.source_url
    assert "uri=CELEX%3A32024R1689" in document.source_url or "CELEX:32024R1689" in document.source_url
    assert isinstance(document, Document)
