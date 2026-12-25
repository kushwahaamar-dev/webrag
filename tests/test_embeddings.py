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
