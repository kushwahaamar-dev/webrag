"""setup_rag_pipeline must import against current langchain; only Ollama itself is faked."""
from __future__ import annotations

import contextlib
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
    monkeypatch.setattr("langchain_community.embeddings.OllamaEmbeddings", lambda **_k: FakeEmbeddings())

    chain, store = w.setup_rag_pipeline([Document(page_content=t) for t in ("alpha", "beta beta", "gamma")])

    assert chain is not None
    assert len(store.index_to_docstore_id) == 3
    assert store.similarity_search("alpha", k=1)[0].page_content == "alpha"
