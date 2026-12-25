"""embed_in_batches keeps order, batches requests, and retries only the failed batch."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from hypothesis import given, strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from website_rag_query import embed_in_batches


def fake_embed(texts):
    return [[float(len(t)), float(sum(map(ord, t)) % 101)] for t in texts]


@given(st.lists(st.text(max_size=20), max_size=120), st.integers(min_value=1, max_value=40))
def test_same_vectors_same_order_as_one_by_one(texts, batch_size):
    expected = [fake_embed([t])[0] for t in texts]
    assert embed_in_batches(fake_embed, texts, batch_size=batch_size) == expected


def test_one_request_per_batch():
    calls = []
    embed_in_batches(lambda b: calls.append(len(b)) or fake_embed(b), [str(i) for i in range(70)], batch_size=32)
    assert calls == [32, 32, 6]


def test_dropped_batch_is_retried_without_losing_or_reordering():
    texts = [f"chunk {i}" for i in range(100)]
    seen = {"n": 0}

    def flaky(batch):
        seen["n"] += 1
        if seen["n"] == 2:
            raise ConnectionError("dropped")
        return fake_embed(batch)

    out = embed_in_batches(flaky, texts, batch_size=32, backoff=0)
    assert out == fake_embed(texts)
    assert seen["n"] == 5  # 4 batches + 1 retry


def test_gives_up_after_retries():
    def dead(batch):
        raise TimeoutError

    with pytest.raises(TimeoutError):
        embed_in_batches(dead, ["a"], retries=3, backoff=0)


def test_unlisted_errors_are_not_retried():
    calls = []

    def bad(batch):
        calls.append(1)
        raise KeyError("x")

    with pytest.raises(KeyError):
        embed_in_batches(bad, ["a"], backoff=0)
    assert len(calls) == 1


def test_short_server_reply_is_an_error():
    with pytest.raises(ValueError):
        embed_in_batches(lambda b: fake_embed(b)[:-1], ["a", "b"])


def test_rejects_bad_params():
    with pytest.raises(ValueError):
        embed_in_batches(fake_embed, ["a"], batch_size=0)


# Wire-level checks against the mock server (need langchain_community, requests)
pytest.importorskip("langchain_community")
pytest.importorskip("requests")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from mock_ollama import make_server  # noqa: E402
from website_rag_query import make_batched_embeddings  # noqa: E402


@pytest.fixture
def server():
    srv, state = make_server()
    state.base = state.per_item = state.rtt = 0.0
    state.calls, state.items, state.log, state.status_on_call = 0, 0, [], {}
    state.drop_on_call, state.dropped = None, False
    state.hang_on_call = None
    yield state, f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def posted_texts(state, path):
    return [t for p, texts in state.log if p == path for t in texts]


def test_documents_and_queries_send_the_same_text_as_the_old_class(server):
    from langchain_community.embeddings import OllamaEmbeddings

    state, url = server
    chunks = [f"chunk {i}" for i in range(70)]
    old, new = OllamaEmbeddings(base_url=url, model="m"), make_batched_embeddings("m", base_url=url)

    old.embed_documents(chunks)
    old.embed_query("what?")
    old_texts = posted_texts(state, "/api/embeddings")
    assert len(state.log) == 71  # old path: one call per text

    state.log.clear()
    new_vecs = new.embed_documents(chunks)
    new.embed_query("what?")
    assert posted_texts(state, "/api/embed") == old_texts
    assert old_texts[0] == "passage: chunk 0" and old_texts[-1] == "query: what?"
    assert len(state.log) == 4  # 32 + 32 + 6 + 1 query
    assert new_vecs == old.embed_documents(chunks)  # the mock returns the same vectors from both endpoints


def test_retries_503_then_succeeds(server, monkeypatch):
    import website_rag_query as w

    state, url = server
    monkeypatch.setattr(w.time, "sleep", lambda s: None)
    state.status_on_call = {1: 503, 2: 429}
    out = make_batched_embeddings("m", base_url=url).embed_documents(["a", "b"])
    assert len(out) == 2 and state.calls == 3


def test_persistent_500_gives_up_after_three_tries(server, monkeypatch):
    import website_rag_query as w

    state, url = server
    monkeypatch.setattr(w.time, "sleep", lambda s: None)
    state.status_on_call = {1: 500, 2: 500, 3: 500}
    with pytest.raises(w.TransientEmbeddingError):
        make_batched_embeddings("m", base_url=url).embed_documents(["a"])
    assert state.calls == 3


def test_400_is_not_retried(server):
    state, url = server
    state.status_on_call = {1: 400}
    with pytest.raises(ValueError):
        make_batched_embeddings("m", base_url=url).embed_documents(["a"])
    assert state.calls == 1


def test_hung_server_fails_after_one_read_timeout_not_three(server, monkeypatch):
    import time as _t

    import website_rag_query as w

    state, url = server
    monkeypatch.setattr(w, "EMBED_TIMEOUT", (1, 0.5))
    state.hang_on_call, state.hang_s = 1, 3
    start = _t.perf_counter()
    with pytest.raises(ValueError, match="did not answer"):
        make_batched_embeddings("m", base_url=url).embed_documents(["a"])
    assert _t.perf_counter() - start < 2.5
    assert state.calls == 1


def test_slow_but_healthy_batch_still_succeeds(server):
    state, url = server
    state.base = 5.0
    out = make_batched_embeddings("m", base_url=url).embed_documents(["a", "b"])
    assert len(out) == 2 and state.calls == 1
