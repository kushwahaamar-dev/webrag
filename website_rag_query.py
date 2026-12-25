"""Website RAG Query System — fetch, clean, chunk, and query web pages."""
from __future__ import annotations

import html as html_lib
import ipaddress
import math
import os
import re
import socket
import time
from typing import Callable, Iterable
from urllib.parse import urljoin, urlparse, urlunparse

CONFIG = {
    "CHUNK_SIZE": 300, "CHUNK_OVERLAP": 50, "MODEL_NAME": "deepseek-r1:latest",
    "TEMPERATURE": 0.4, "REQUEST_TIMEOUT": 15, "TOP_K": 3,
    "USER_AGENT": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/91.0.4472.124 Safari/537.36",
}
_ALLOWED_SCHEMES = frozenset({"http", "https"})
_HTML_STRIP_RE = re.compile(
    r"<(script|style|noscript|template)\b[^>]*>.*?(?:</\1\s*>|$)|<!--.*?-->|<[^>]+>", re.I | re.S
)
_MAX_REDIRECTS = 5
_CTRL_OR_WS_RE = re.compile(r"[\s\x00-\x1f\x7f]")
PROMPT_TEMPLATE = (
    "Context: {context}\n\nQuestion: {question}\n\n"
    "Answer concisely using only the provided context. If the context lacks relevant "
    'information, respond with: "I don\'t have enough information to answer that question."\n\n'
    'For general knowledge questions (e.g., "What is an electric vehicle?"), provide a direct answer.'
)


def validate_url(url: str) -> str:
    """Validate and normalize an HTTP(S) URL, rejecting non-public/SSRF targets."""
    if not isinstance(url, str):
        raise ValueError("URL must be a string")
    cleaned = url.strip()
    if not cleaned or _CTRL_OR_WS_RE.search(cleaned):
        raise ValueError("URL must be non-empty and contain no whitespace or control characters")
    parsed = urlparse(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in _ALLOWED_SCHEMES:
        raise ValueError(f"Unsupported URL scheme: {scheme!r}")
    host = (parsed.hostname or "").rstrip(".").lower()
    if not host or host == "localhost" or host.endswith((".localhost", ".local")):
        raise ValueError(f"Disallowed or missing host: {host!r}")
    try:
        if not ipaddress.ip_address(host).is_global:
            raise ValueError(f"Non-public IP address is not allowed: {host!r}")
    except ValueError as exc:
        if "Non-public" in str(exc):
            raise
    netloc = f"[{host}]" if ":" in host else host
    if parsed.port is not None:
        netloc = f"{netloc}:{parsed.port}"
    if parsed.username is not None:
        auth = parsed.username if parsed.password is None else f"{parsed.username}:{parsed.password}"
        netloc = f"{auth}@{netloc}"
    return urlunparse((scheme, netloc, parsed.path, parsed.params, parsed.query, ""))


def ensure_public_host(url: str) -> None:
    """Resolve the URL's host and reject it if any address is not public."""
    host = urlparse(url).hostname or ""
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        raise ValueError(f"Cannot resolve host: {host!r}") from exc
    for info in infos:
        if not ipaddress.ip_address(info[4][0].split("%")[0]).is_global:
            raise ValueError(f"Host resolves to a non-public address: {host!r}")


def get_public(url: str, get, **kwargs):
    """GET a URL, re-validating every redirect hop and the addresses it resolves to."""
    current = validate_url(url)
    for _ in range(_MAX_REDIRECTS + 1):
        ensure_public_host(current)
        resp = get(current, allow_redirects=False, **kwargs)
        location = resp.headers.get("Location")
        if not resp.is_redirect or not location:
            return resp
        current = validate_url(urljoin(current, location))
    raise ValueError("Too many redirects")


def extract_text_from_html(html: str) -> str:
    """Extract normalized plain text from raw HTML in memory (no temp files)."""
    if not html:
        return ""
    stripped = _HTML_STRIP_RE.sub(" ", html)
    if "&" in stripped:
        stripped = html_lib.unescape(stripped)
    return " ".join(stripped.split())


def chunk_text(text: str, chunk_size: int = 300, chunk_overlap: int = 50) -> list[str]:
    """Split text into bounded overlapping chunks with guaranteed termination."""
    if chunk_size <= 0 or not (0 <= chunk_overlap < chunk_size):
        raise ValueError("Require chunk_size > 0 and 0 <= chunk_overlap < chunk_size")
    s = text.strip()
    n = len(s)
    if n <= chunk_size:
        return [s] if n else []
    chunks: list[str] = []
    start = 0
    while start < n:
        end = min(n, start + chunk_size)
        if end < n:
            snap = s.rfind(" ", start + chunk_overlap + 1, end + 1)
            if snap > start + chunk_overlap:
                end = snap
        if chunk := s[start:end].strip():
            chunks.append(chunk)
        if end >= n:
            break
        start = end - chunk_overlap
    return chunks


def clamp_top_k(k: int, total_docs: int) -> int:
    """Clamp retrieval count k to [0, total_docs]."""
    if total_docs < 0:
        raise ValueError("total_docs must be non-negative")
    return max(0, min(k, total_docs))


def assemble_context(chunks: Iterable[str], max_chars: int | None = None, separator: str = "\n\n") -> str:
    """Deduplicate non-empty chunks in order and join within an optional char budget."""
    if max_chars is not None and max_chars < 0:
        raise ValueError("max_chars must be non-negative")
    seen: set[str] = set()
    unique = [c for raw in chunks if (c := raw.strip()) and not (c in seen or seen.add(c))]
    joined = separator.join(unique)
    return joined[:max_chars] if max_chars is not None else joined


def embed_in_batches(
    embed_batch: Callable[[list[str]], list[list[float]]],
    texts: list[str],
    batch_size: int = 32,
    retries: int = 3,
    retry_on: tuple[type[BaseException], ...] = (ConnectionError, TimeoutError),
    backoff: float = 0.5,
) -> list[list[float]]:
    """Embed texts in order, batch_size per request; a failed batch is retried on its own."""
    if batch_size <= 0 or retries < 1:
        raise ValueError("Require batch_size > 0 and retries >= 1")
    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        for attempt in range(retries):
            try:
                out = embed_batch(batch)
                break
            except retry_on:
                if attempt == retries - 1:
                    raise
                time.sleep(backoff * 2 ** attempt)
        if len(out) != len(batch):
            raise ValueError(f"Embedding server returned {len(out)} vectors for {len(batch)} texts")
        vectors.extend(out)
    return vectors


class TransientEmbeddingError(Exception):
    """Connection drop, timeout, or a retryable HTTP status from the embedding server."""


RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})


def read_timeout_from_env(name: str = "EMBED_READ_TIMEOUT_S", default: float = 300.0) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        value = float("nan")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite number of seconds above 0, got {raw!r}")
    return value


# (connect, read) seconds; a read timeout is not retried. Raise the read side with
# EMBED_READ_TIMEOUT_S if a healthy batch takes longer than 300 s.
EMBED_TIMEOUT = (10, read_timeout_from_env())


def make_batched_embeddings(model: str, **kwargs):
    """Same as langchain_community's OllamaEmbeddings (same "passage: "/"query: " prefixes),
    but texts go to /api/embed in batches instead of one /api/embeddings call each."""
    import requests
    from langchain_community.embeddings import OllamaEmbeddings

    class BatchedOllamaEmbeddings(OllamaEmbeddings):
        def _post_batch(self, batch: list[str]) -> list[list[float]]:
            try:
                res = requests.post(
                    f"{self.base_url}/api/embed",
                    headers={"Content-Type": "application/json", **(self.headers or {})},
                    json={"model": self.model, "input": batch, **self._default_params},
                    timeout=EMBED_TIMEOUT,
                )
            except requests.ReadTimeout as e:
                raise ValueError(f"Embedding server did not answer within {EMBED_TIMEOUT[1]}s: {e}")
            except (requests.ConnectionError, requests.Timeout) as e:
                raise TransientEmbeddingError(str(e)) from e
            except requests.RequestException as e:
                raise ValueError(f"Error raised by inference endpoint: {e}")
            if res.status_code in RETRYABLE_STATUS:
                raise TransientEmbeddingError(f"HTTP {res.status_code}: {res.text}")
            if res.status_code != 200:
                raise ValueError(f"Error raised by inference API HTTP code: {res.status_code}, {res.text}")
            try:
                return res.json()["embeddings"]
            except (ValueError, KeyError) as e:
                raise ValueError(f"Error raised by inference API: {e}.\nResponse: {res.text}")

        def _embed(self, input: list[str]) -> list[list[float]]:
            return embed_in_batches(self._post_batch, list(input), retry_on=(TransientEmbeddingError,))

    return BatchedOllamaEmbeddings(model=model, **kwargs)


def initialize_session_state() -> None:
    import streamlit as st
    for key, val in (("qa", None), ("vectorstore", None), ("chat_history", [])):
        st.session_state.setdefault(key, val)


def fetch_website_content(url: str):
    import requests, streamlit as st
    from langchain_core.documents import Document
    try:
        safe_url = validate_url(url)
        with st.spinner("Fetching website content..."):
            resp = get_public(safe_url, requests.get, headers={"User-Agent": CONFIG["USER_AGENT"]}, timeout=CONFIG["REQUEST_TIMEOUT"])
            resp.raise_for_status()
            chunks = chunk_text(extract_text_from_html(resp.text), CONFIG["CHUNK_SIZE"], CONFIG["CHUNK_OVERLAP"])
            return [Document(page_content=c, metadata={"source": safe_url}) for c in chunks]
    except (ValueError, requests.RequestException) as e:
        st.error(f"Failed to fetch website: {e}")
        return None


def setup_rag_pipeline(texts):
    import streamlit as st
    from langchain_core.prompts import PromptTemplate
    from langchain_ollama import ChatOllama
    from langchain_community.vectorstores import FAISS
    with st.spinner("Setting up RAG pipeline..."):
        llm = ChatOllama(model=CONFIG["MODEL_NAME"], temperature=CONFIG["TEMPERATURE"])
        vectorstore = FAISS.from_documents(texts, make_batched_embeddings(CONFIG["MODEL_NAME"]))
        prompt = PromptTemplate(template=PROMPT_TEMPLATE, input_variables=["context", "question"])
        return (prompt | llm), vectorstore


def main() -> None:
    import streamlit as st
    initialize_session_state()
    st.title("🤖 Website RAG Query System")
    url = st.text_input("Enter website URL:", placeholder="https://example.com")
    if st.button("Process Website", disabled=not url) and (texts := fetch_website_content(url)):
        st.success(f"Processed {len(texts)} text chunks from the website.")
        st.session_state.qa, st.session_state.vectorstore = setup_rag_pipeline(texts)
        st.session_state.chat_history = []
    if st.session_state.qa and st.session_state.vectorstore:
        query = st.text_input("Enter your question:", placeholder="What's on this website?")
        if st.button("Ask", disabled=not query):
            with st.spinner("Generating answer..."):
                n_docs = len(getattr(st.session_state.vectorstore, "index_to_docstore_id", {}))
                k = clamp_top_k(CONFIG["TOP_K"], n_docs or CONFIG["TOP_K"])
                relevant = st.session_state.vectorstore.similarity_search_with_score(query, k=k)
                with st.expander("Relevant Content Chunks"):
                    for i, (doc, score) in enumerate(relevant, 1):
                        st.markdown(f"**Chunk {i} (Score: {score:.4f})**")
                        st.write(doc.page_content)
                context = assemble_context(doc.page_content for doc, _ in relevant)
                resp = st.session_state.qa.invoke({"context": context, "question": query})
                st.session_state.chat_history.append({"question": query, "answer": getattr(resp, "content", str(resp))})
        for chat in st.session_state.chat_history:
            st.markdown(f"**Q:** {chat['question']}\n\n**A:** {chat['answer']}\n\n---")
    with st.sidebar:
        st.subheader("Configuration")
        st.markdown(f"- **Model**: {CONFIG['MODEL_NAME']}\n- **Temperature**: {CONFIG['TEMPERATURE']}\n- **Chunk Size**: {CONFIG['CHUNK_SIZE']}\n- **Chunk Overlap**: {CONFIG['CHUNK_OVERLAP']}")


if __name__ == "__main__":
    main()
