"""Property-based (Hypothesis) and edge-case tests for website_rag_query.

These tests cover core safety, termination, bounds, and RAG assembly properties.
"""
from __future__ import annotations

import ipaddress
import re
import sys
from pathlib import Path
from urllib.parse import urlparse

import pytest
from hypothesis import given, settings, strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from website_rag_query import (
    assemble_context,
    chunk_text,
    clamp_top_k,
    extract_text_from_html,
    get_public,
    validate_url,
)

_DISALLOWED_SCHEMES = st.sampled_from(["ftp", "file", "javascript", "data", "gopher", "ssh", "ws", "wss", "mailto"])
_SAFE_LABEL = st.from_regex(r"[a-z][a-z0-9-]{0,12}[a-z0-9]", fullmatch=True)
_SAFE_PATH = st.from_regex(r"(/[a-zA-Z0-9._~-]{1,12}){0,3}", fullmatch=True)
_SAFE_FRAG = st.from_regex(r"[a-zA-Z0-9_-]{0,12}", fullmatch=True)


@given(scheme=_DISALLOWED_SCHEMES, host=_SAFE_LABEL, path=_SAFE_PATH)
def test_url_rejects_disallowed_schemes(scheme: str, host: str, path: str) -> None:
    with pytest.raises(ValueError):
        validate_url(f"{scheme}://{host}.example.com{path}")


@given(
    ip=st.one_of(
        st.ip_addresses(v=4).filter(lambda a: not a.is_global),
        st.ip_addresses(v=6).filter(lambda a: not a.is_global),
    ),
    scheme=st.sampled_from(["http", "https"]),
)
def test_url_rejects_non_public_ips(ip: ipaddress.IPv4Address | ipaddress.IPv6Address, scheme: str) -> None:
    host = f"[{ip}]" if ip.version == 6 else str(ip)
    with pytest.raises(ValueError):
        validate_url(f"{scheme}://{host}/admin")


@given(sub=_SAFE_LABEL, tld=st.sampled_from(["localhost", "local"]))
def test_url_rejects_localhost_and_local_domains(sub: str, tld: str) -> None:
    with pytest.raises(ValueError):
        validate_url(f"http://{sub}.{tld}/")
    with pytest.raises(ValueError):
        validate_url(f"https://localhost/secret")


@given(
    scheme=st.sampled_from(["http", "https", "HTTP", "HTTPS", "HtTpS"]),
    sub=_SAFE_LABEL,
    tld=st.sampled_from(["com", "org", "io", "dev"]),
    path=_SAFE_PATH,
    frag=_SAFE_FRAG,
)
def test_url_accepts_public_http_urls_and_is_idempotent(
    scheme: str, sub: str, tld: str, path: str, frag: str
) -> None:
    raw = f"  {scheme}://{sub.upper()}.{tld.upper()}{path}#{frag}  "
    normalized = validate_url(raw)
    parsed = urlparse(normalized)
    assert parsed.scheme in {"http", "https"}
    assert parsed.fragment == ""
    assert parsed.hostname == f"{sub}.{tld}"
    assert validate_url(normalized) == normalized


@given(bad=st.sampled_from(["", "   ", "https://", "https://example.com/a b", "https://example.com/\x00", "example.com"]))
def test_url_rejects_malformed_or_whitespace_urls(bad: str) -> None:
    with pytest.raises(ValueError):
        validate_url(bad)


@given(
    visible=st.from_regex(r"[A-Za-z0-9]{3,20}", fullmatch=True),
    secret=st.from_regex(r"SECRET_[A-Z0-9]{6,14}", fullmatch=True),
    tag=st.sampled_from(["script", "style", "noscript", "template", "SCRIPT", "Style"]),
)
def test_html_extraction_strips_dangerous_and_noncontent_blocks(visible: str, secret: str, tag: str) -> None:
    html = f"<html><head><{tag} type='text/x'>{secret}</{tag}></head><body><p>{visible}</p></body></html>"
    out = extract_text_from_html(html)
    assert secret not in out
    assert visible in out


@given(raw=st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=400))
def test_html_extraction_normalizes_whitespace(raw: str) -> None:
    out = extract_text_from_html(raw)
    assert out == out.strip()
    assert not re.search(r"\s{2,}", out)
    assert "\n" not in out and "\t" not in out


@settings(max_examples=150)
@given(
    text=st.text(min_size=0, max_size=1200),
    chunk_size=st.integers(min_value=1, max_value=250),
    data=st.data(),
)
def test_chunk_text_bounds_termination_and_coverage(text: str, chunk_size: int, data: st.DataObject) -> None:
    chunk_overlap = data.draw(st.integers(min_value=0, max_value=chunk_size - 1))
    chunks = chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    stripped = text.strip()
    if not stripped:
        assert chunks == []
        return

    assert len(chunks) >= 1
    for c in chunks:
        assert 1 <= len(c) <= chunk_size
        assert c == c.strip()

    # Every non-whitespace token (up to chunk_size) or boundary char is preserved
    assert chunks[0][0] == stripped[0]
    assert chunks[-1][-1] == stripped[-1]
    # Total non-whitespace characters across chunks >= total non-whitespace chars in input (full coverage)
    input_non_ws = sum(1 for ch in stripped if not ch.isspace())
    chunks_non_ws = sum(1 for c in chunks for ch in c if not ch.isspace())
    assert chunks_non_ws >= input_non_ws


@given(
    chunk_size=st.integers(min_value=-20, max_value=50),
    chunk_overlap=st.integers(min_value=-20, max_value=80),
)
def test_chunk_text_rejects_invalid_parameters(chunk_size: int, chunk_overlap: int) -> None:
    if chunk_size > 0 and 0 <= chunk_overlap < chunk_size:
        assert chunk_text("hello world", chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    else:
        with pytest.raises(ValueError):
            chunk_text("hello world", chunk_size=chunk_size, chunk_overlap=chunk_overlap)


@given(k=st.integers(min_value=-1000, max_value=1000), n=st.integers(min_value=0, max_value=1000))
def test_clamp_top_k_bounds(k: int, n: int) -> None:
    res = clamp_top_k(k, n)
    assert 0 <= res <= n
    if 0 <= k <= n:
        assert res == k


@given(n=st.integers(min_value=-100, max_value=-1))
def test_clamp_top_k_rejects_negative_total_docs(n: int) -> None:
    with pytest.raises(ValueError):
        clamp_top_k(3, n)


@given(
    chunks=st.lists(st.text(max_size=80), max_size=25),
    max_chars=st.one_of(st.none(), st.integers(min_value=0, max_value=500)),
)
def test_assemble_context_deduplication_and_budget(chunks: list[str], max_chars: int | None) -> None:
    ctx = assemble_context(chunks, max_chars=max_chars)
    if max_chars is not None:
        assert len(ctx) <= max_chars
    if all(not c.strip() for c in chunks):
        assert ctx == ""

    # Without truncation, exact duplicates are removed and first-seen order is preserved
    if max_chars is None:
        expected_unique: list[str] = []
        for raw in chunks:
            s = raw.strip()
            if s and s not in expected_unique:
                expected_unique.append(s)
        assert ctx == "\n\n".join(expected_unique)


def test_assemble_context_rejects_negative_budget() -> None:
    with pytest.raises(ValueError):
        assemble_context(["a"], max_chars=-1)


class _Resp:
    def __init__(self, status: int, location: str | None = None) -> None:
        self.is_redirect = location is not None
        self.headers = {"Location": location} if location else {}


def _fake_dns(monkeypatch, table: dict[str, str]) -> None:
    import website_rag_query as mod

    def getaddrinfo(host, port):
        return [(2, 1, 6, "", (table[host], 0))]

    monkeypatch.setattr(mod.socket, "getaddrinfo", getaddrinfo)


def test_get_public_rejects_redirect_to_private_ip(monkeypatch) -> None:
    _fake_dns(monkeypatch, {"example.com": "93.184.216.34"})
    calls = []

    def get(url, **kw):
        calls.append(url)
        return _Resp(302, "http://169.254.169.254/latest")

    with pytest.raises(ValueError):
        get_public("https://example.com/", get)
    assert calls == ["https://example.com/"]


def test_get_public_rejects_host_resolving_to_private(monkeypatch) -> None:
    _fake_dns(monkeypatch, {"evil.example.com": "10.0.0.5", "2130706433": "127.0.0.1"})
    for url in ("https://evil.example.com/", "http://2130706433/"):
        with pytest.raises(ValueError):
            get_public(url, lambda u, **kw: pytest.fail("fetched"))


def test_get_public_follows_public_redirect(monkeypatch) -> None:
    _fake_dns(monkeypatch, {"a.example.com": "93.184.216.34", "b.example.com": "93.184.216.35"})
    responses = iter([_Resp(301, "https://b.example.com/x"), _Resp(200)])
    resp = get_public("https://a.example.com/", lambda u, **kw: next(responses))
    assert not resp.is_redirect
