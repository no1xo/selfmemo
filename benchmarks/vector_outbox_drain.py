"""Synthetic vector-outbox drain benchmark.

Uses the real SQLite outbox and RAGEngine reconciliation path with deterministic
embedding/vector adapters. It does not contact external services or mutate
production data. Peak memory is Python-traced allocation, not process RSS.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
import tracemalloc
from argparse import Namespace
from uuid import uuid4


def _non_negative_seconds(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return float(value)


def _positive_int(value: int, name: str, maximum: int = 1_000_000) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0 or value > maximum:
        raise ValueError(f"{name} must be an integer between 1 and {maximum}")
    return value


class SyntheticEmbedding:
    def __init__(self, space, delay_seconds: float) -> None:
        self.space = space
        self.delay_seconds = delay_seconds
        self.calls = 0
        self.vectors_embedded = 0

    def embed(self, texts):
        self.calls += 1
        self.vectors_embedded += len(texts)
        if self.delay_seconds:
            time.sleep(self.delay_seconds)
        return [(1.0, 0.0) for _ in texts]


class SyntheticVectorStore:
    def __init__(self, delay_seconds: float) -> None:
        self.delay_seconds = delay_seconds
        self.calls = 0
        self.vectors_upserted = 0

    def upsert_vectors(self, records) -> None:
        self.calls += 1
        self.vectors_upserted += len(records)
        if self.delay_seconds:
            time.sleep(self.delay_seconds)

    def delete_document(self, document_id: str, *, space=None) -> None:
        raise AssertionError("benchmark fixture contains upserts only")


def run_benchmark(args: Namespace) -> dict[str, object]:
    from selfmemo import Chunk, Document, EmbeddingSpace, RAGEngine, SQLiteStore

    documents = _positive_int(args.documents, "documents")
    chunks_per_document = _positive_int(args.chunks_per_document, "chunks_per_document", 100_000)
    batch_size = _positive_int(args.batch_size, "batch_size", 10_000)
    claim_page_size = _positive_int(args.claim_page_size, "claim_page_size", 100_000)
    chunk_bytes = _positive_int(args.chunk_bytes, "chunk_bytes", 10_000_000)
    embedding_delay = _non_negative_seconds(args.embedding_delay_ms, "embedding_delay_ms") / 1000.0
    vector_delay = _non_negative_seconds(args.vector_delay_ms, "vector_delay_ms") / 1000.0
    if args.embedding_delay_ms > 60_000 or args.vector_delay_ms > 60_000:
        raise ValueError("synthetic adapter delays cannot exceed 60000 milliseconds")

    space = EmbeddingSpace("synthetic", "outbox-benchmark", "1", 2)
    store = SQLiteStore()
    embedding = SyntheticEmbedding(space, embedding_delay)
    vectors = SyntheticVectorStore(vector_delay)
    rag = RAGEngine(store, embedding_provider=embedding, vector_store=vectors)
    run_id = uuid4().hex
    text = "x" * chunk_bytes

    try:
        for document_index in range(documents):
            document_id = f"outbox-bench-{run_id}-{document_index}"
            document = Document(document_id, text)
            chunks = [
                Chunk(
                    id=f"{document_id}-chunk-{chunk_index}",
                    document_id=document_id,
                    text=text,
                    ordinal=chunk_index,
                    metadata={},
                )
                for chunk_index in range(chunks_per_document)
            ]
            store.upsert_document_with_outbox(document, chunks, space)

        tracemalloc.start()
        started = time.perf_counter()
        report = rag.reconcile_pending(
            limit=documents, batch_size=batch_size, claim_page_size=claim_page_size,
            lease_seconds=600.0, space=space
        )
        elapsed = time.perf_counter() - started
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        expected_vectors = documents * chunks_per_document
        if report["attempted"] != documents or report["succeeded"] != documents:
            raise RuntimeError(f"outbox reconciliation incomplete: {report}")
        if vectors.vectors_upserted != expected_vectors:
            raise RuntimeError(
                f"expected {expected_vectors} vectors, observed {vectors.vectors_upserted}"
            )
        return {
            "benchmark": "vector-outbox-drain",
            "run_id": run_id,
            "configuration": {
                "documents": documents,
                "chunks_per_document": chunks_per_document,
                "batch_size_documents": batch_size,
                "claim_page_size_documents": claim_page_size,
                "chunk_bytes": chunk_bytes,
                "embedding_delay_ms": args.embedding_delay_ms,
                "vector_upsert_delay_ms": args.vector_delay_ms,
            },
            "result": {
                **report,
                "elapsed_seconds": round(elapsed, 6),
                "documents_per_second": round(documents / elapsed, 3) if elapsed else None,
                "vectors_per_second": round(expected_vectors / elapsed, 3) if elapsed else None,
                "embedding_calls": embedding.calls,
                "vector_upsert_calls": vectors.calls,
                "vectors_embedded": embedding.vectors_embedded,
                "vectors_upserted": vectors.vectors_upserted,
                "python_peak_allocated_bytes": peak_bytes,
                "mean_vectors_per_embedding_call": round(
                    statistics.fmean([expected_vectors / embedding.calls]), 3
                ) if embedding.calls else 0,
            },
            "measurement_notes": [
                "Synthetic adapters isolate orchestration and batching overhead; they do not predict a specific provider or vector database.",
                "Peak memory is tracemalloc Python allocation and excludes native allocations and total process RSS.",
                "Outbox population is excluded from the measured reconciliation interval.",
                "Each document remains an atomic vector-store upsert to preserve replacement semantics.",
            ],
        }
    finally:
        if tracemalloc.is_tracing():
            tracemalloc.stop()
        store.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", type=int, default=1000)
    parser.add_argument("--chunks-per-document", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--claim-page-size", type=int, default=32)
    parser.add_argument("--chunk-bytes", type=int, default=256)
    parser.add_argument("--embedding-delay-ms", type=float, default=0.0)
    parser.add_argument("--vector-delay-ms", type=float, default=0.0)
    args = parser.parse_args()
    try:
        report = run_benchmark(args)
    except (ValueError, ImportError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
