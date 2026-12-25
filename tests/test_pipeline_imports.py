"""setup_rag_pipeline must import against current langchain; only Ollama itself is faked."""
from __future__ import annotations

import contextlib
import re
import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("langchain_core")
pytest.importorskip("langchain_community")
pytest.importorskip("langchain_ollama")
pytest.importorskip("faiss")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import website_rag_query as w
from langchain_core.embeddings import Embeddings


class FakeEmbeddings(Embeddings):
    def _vec(self, text):
        return [float(len(text)), float(sum(map(ord, text)) % 17), 1.0]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


def test_setup_rag_pipeline_builds_chain_and_index(monkeypatch):
    from langchain_core.documents import Document

    fake_st = types.ModuleType("streamlit")
    fake_st.spinner = lambda *_a, **_k: contextlib.nullcontext()
    monkeypatch.setitem(sys.modules, "streamlit", fake_st)
    monkeypatch.setattr(w, "make_batched_embeddings", lambda *_a, **_k: FakeEmbeddings())

    chain, store = w.setup_rag_pipeline([Document(page_content=t) for t in ("alpha", "beta beta", "gamma")])

    assert chain is not None
    assert len(store.index_to_docstore_id) == 3
    assert store.similarity_search("alpha", k=1)[0].page_content == "alpha"


def test_embed_read_timeout_is_configurable(monkeypatch):
    import importlib

    assert w.EMBED_TIMEOUT == (10, 300)
    monkeypatch.setenv("EMBED_READ_TIMEOUT_S", "900")
    try:
        assert importlib.reload(w).EMBED_TIMEOUT == (10, 900.0)
    finally:
        monkeypatch.delenv("EMBED_READ_TIMEOUT_S")
        importlib.reload(w)


@pytest.mark.parametrize("raw", ["abc", "0", "-5", "nan", "inf", "-inf", "1e999"])
def test_embed_read_timeout_rejects_bad_values(monkeypatch, raw):
    monkeypatch.setenv("EMBED_READ_TIMEOUT_S", raw)
    with pytest.raises(ValueError, match=r"EMBED_READ_TIMEOUT_S.*" + re.escape(repr(raw))):
        w.read_timeout_from_env()


@pytest.mark.parametrize("raw, expected", [("", 300.0), ("  ", 300.0), ("900", 900.0), ("0.5", 0.5)])
def test_embed_read_timeout_accepts_good_values(monkeypatch, raw, expected):
    monkeypatch.setenv("EMBED_READ_TIMEOUT_S", raw)
    assert w.read_timeout_from_env() == expected
