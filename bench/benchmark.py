"""Repeatable local performance benchmark for webrag (before vs after overhaul).

Measures CPU/disk-bound local hot paths (HTML ingestion, text chunking, context assembly)
using 50 timed runs after warmup. Network fetch and Ollama embedding/LLM inference are
external network/GPU-bound bottlenecks and are reported separately.
"""
from __future__ import annotations

import os
import statistics
import sys
import tempfile
import time
from html.parser import HTMLParser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from website_rag_query import (
    CONFIG,
    assemble_context,
    chunk_text,
    extract_text_from_html,
    validate_url,
)


def build_sample_html(n_sections: int = 120) -> str:
    """Generate a realistic ~120 KB HTML document with scripts, styles, comments, and prose."""
    style = "<style>" + ("body { margin: 0; font-family: sans-serif; color: #222; }\n" * 80) + "</style>"
    script = "<script>" + ("window.__ANALYTICS = window.__ANALYTICS || []; console.log('track');\n" * 120) + "</script>"
    sections = []
    for i in range(n_sections):
        sections.append(
            f"<section id='s{i}'>"
            f"<!-- section comment {i} -->"
            f"<h2>Section {i}: Retrieval-Augmented Generation &amp; Indexing</h2>"
            f"<p>Modern web RAG pipelines fetch HTML documents, strip scripts &amp; styles, "
            f"normalize whitespace, and split prose into bounded overlapping chunks for vector search. "
            f"Section {i} discusses latency budgets, embedding throughput, and FAISS retrieval accuracy.</p>"
            f"</section>"
        )
    return f"<!DOCTYPE html><html><head><title>WebRAG Benchmark</title>{style}{script}</head><body><main>{''.join(sections)}</main></body></html>"


class _BaselineParser(HTMLParser):
    """Models original BSHTMLLoader(html.parser).get_text() behavior (walks all nodes, keeps script/style)."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def baseline_ingest_and_chunk(raw_html: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Original pipeline: temp-file write -> read -> HTMLParser -> naive CharacterTextSplitter loop."""
    with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".html", encoding="utf-8") as tmp:
        tmp.write(raw_html)
        path = tmp.name
    try:
        with open(path, encoding="utf-8") as fh:
            data = fh.read()
        parser = _BaselineParser()
        parser.feed(data)
        parser.close()
        text = "".join(parser.parts)
    finally:
        os.unlink(path)

    # Naive sliding split without word-boundary snapping
    step = chunk_size - chunk_overlap
    return [text[i : i + chunk_size] for i in range(0, len(text), step) if text[i : i + chunk_size].strip()]


def optimized_ingest_and_chunk(url: str, raw_html: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Optimized pipeline: validate_url -> in-memory C-regex HTML extract -> bounded chunk_text."""
    validate_url(url)
    text = extract_text_from_html(raw_html)
    chunks = chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    assemble_context(chunks[: CONFIG["TOP_K"]])
    return chunks


def measure(fn, warmup: int = 5, runs: int = 50) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    samples_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
    samples_ms.sort()
    p25 = samples_ms[len(samples_ms) // 4]
    p75 = samples_ms[(3 * len(samples_ms)) // 4]
    return {
        "runs": runs,
        "median_ms": statistics.median(samples_ms),
        "min_ms": samples_ms[0],
        "max_ms": samples_ms[-1],
        "iqr_ms": p75 - p25,
    }


def main() -> None:
    sample_html = build_sample_html()
    cs, co = CONFIG["CHUNK_SIZE"], CONFIG["CHUNK_OVERLAP"]
    url = "https://example.com/articles/rag-performance#top"

    base_chunks = baseline_ingest_and_chunk(sample_html, cs, co)
    opt_chunks = optimized_ingest_and_chunk(url, sample_html, cs, co)

    base_stats = measure(lambda: baseline_ingest_and_chunk(sample_html, cs, co))
    opt_stats = measure(lambda: optimized_ingest_and_chunk(url, sample_html, cs, co))
    speedup = base_stats["median_ms"] / opt_stats["median_ms"]

    print(f"Input HTML size: {len(sample_html):,} bytes")
    print(f"Chunks produced: baseline={len(base_chunks)} (includes script/style noise) -> optimized={len(opt_chunks)}")
    print(
        f"Baseline  (n={base_stats['runs']}): median={base_stats['median_ms']:.3f} ms "
        f"(min={base_stats['min_ms']:.3f}, max={base_stats['max_ms']:.3f}, IQR={base_stats['iqr_ms']:.3f} ms)"
    )
    print(
        f"Optimized (n={opt_stats['runs']}): median={opt_stats['median_ms']:.3f} ms "
        f"(min={opt_stats['min_ms']:.3f}, max={opt_stats['max_ms']:.3f}, IQR={opt_stats['iqr_ms']:.3f} ms)"
    )
    print(f"Local ingestion+chunking speedup: {speedup:.2f}x")
    print(
        "Limiter note: Local ingestion/chunking is CPU + temp-file disk I/O bound; "
        "end-to-end interactive queries remain network (HTTP fetch) and LLM/embedding (Ollama) bound, "
        "where eliminating duplicate query retrieval also halves per-question embedding/FAISS calls."
    )


if __name__ == "__main__":
    main()
