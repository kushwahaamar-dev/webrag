"""Indexing time against a mock Ollama (no real Ollama needed).

Compares the old path (langchain_community OllamaEmbeddings: one POST /api/embeddings per chunk)
with the batched path (BatchedOllamaEmbeddings: /api/embed, 32 chunks per POST, retry per batch).

    python bench/embed_bench.py --chunks 100 1000 --rtt-ms 0 200 --runs 3
    python bench/embed_bench.py --chunks 500 --drop-on-call 7      # dropped connection mid-index
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import httpx
from langchain_community.embeddings import OllamaEmbeddings as OldEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from mock_ollama import make_server

from website_rag_query import embed_in_batches


class BatchedOllamaEmbeddings(OllamaEmbeddings):
    def embed_documents(self, texts):
        return embed_in_batches(
            super().embed_documents, texts, backoff=0.05,
            retry_on=(httpx.TransportError, ConnectionError, TimeoutError),
        )


def docs(n: int) -> list[Document]:
    return [Document(page_content=f"chunk number {i} " + "lorem ipsum " * (i % 7)) for i in range(n)]


def index(emb, n: int, state) -> tuple[float, int, object]:
    state.calls = 0
    state.dropped = False
    start = time.perf_counter()
    try:
        store = FAISS.from_documents(docs(n), emb)
        result = [store.docstore.search(i).page_content for i in store.index_to_docstore_id.values()]
    except Exception as exc:  # noqa: BLE001
        result = f"FAILED: {type(exc).__name__}"
    return time.perf_counter() - start, state.calls, result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=int, nargs="+", default=[100, 1000])
    ap.add_argument("--rtt-ms", type=float, nargs="+", default=[0])
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--base-ms", type=float, default=40)
    ap.add_argument("--item-ms", type=float, default=2)
    ap.add_argument("--drop-on-call", type=int, default=None)
    ap.add_argument("--skip-old-above", type=int, default=2000, help="run old path once above this size")
    args = ap.parse_args()

    srv, state = make_server()
    state.base, state.per_item = args.base_ms / 1000, args.item_ms / 1000
    state.drop_on_call = args.drop_on_call
    url = f"http://127.0.0.1:{srv.server_port}"
    expected = None
    for rtt in args.rtt_ms:
        state.rtt = rtt / 1000
        for n in args.chunks:
            row = {}
            for name, make in (("old", lambda: OldEmbeddings(base_url=url, model="m")),
                               ("new", lambda: BatchedOllamaEmbeddings(base_url=url, model="m"))):
                runs = 1 if name == "old" and n > args.skip_old_above else args.runs
                results = [index(make(), n, state) for _ in range(runs)]
                row[name] = results
            order_same = row["old"][0][2] == row["new"][0][2]
            t_old = statistics.median(r[0] for r in row["old"])
            t_new = statistics.median(r[0] for r in row["new"])
            spread = lambda rs: f"{min(r[0] for r in rs):.2f}-{max(r[0] for r in rs):.2f}"
            print(f"rtt={rtt:.0f}ms n={n}: old {t_old:.2f}s ({spread(row['old'])}, {row['old'][0][1]} calls) "
                  f"new {t_new:.2f}s ({spread(row['new'])}, {row['new'][0][1]} calls) "
                  f"x{t_old / t_new:.1f} same_order={order_same} "
                  f"old_ok={not isinstance(row['old'][0][2], str)} new_ok={not isinstance(row['new'][0][2], str)}",
                  flush=True)


if __name__ == "__main__":
    main()
