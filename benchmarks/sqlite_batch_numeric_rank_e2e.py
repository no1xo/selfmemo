#!/usr/bin/env python3
"""End-to-end SQLite batch retrieval benchmark for cached numeric tie ranks.

The candidate replaces per-query Unicode chunk-ID lexicographic ordering with
an int64 rank array built once per immutable vector-cache snapshot. The
benchmark monkeypatch is single-threaded and never changes production code.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from selfmemo import EmbeddingSpace, SQLiteVectorStore, VectorRecord


def summarize(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)
    return {
        "p50_ms": round(statistics.median(samples) * 1000, 4),
        "p95_ms": round(ordered[min(len(ordered) - 1, math.ceil(len(ordered) * .95) - 1)] * 1000, 4),
        "mean_ms": round(statistics.mean(samples) * 1000, 4),
    }


def records(matrix: np.ndarray, space: EmbeddingSpace):
    for start in range(0, len(matrix), 500):
        yield [
            VectorRecord(
                document_id=f"doc-{index:08d}",
                chunk_id=f"chunk-{index:08d}",
                space=space,
                values=tuple(float(value) for value in matrix[index]),
                metadata={"ordinal": index},
                text=f"synthetic text {index}",
            )
            for index in range(start, min(start + 500, len(matrix)))
        ]


def exact_equal(expected, actual, label: str) -> None:
    assert len(expected) == len(actual), f"{label}: query count differs"
    for query_index, (left, right) in enumerate(zip(expected, actual)):
        assert [item.chunk_id for item in left] == [item.chunk_id for item in right], (
            f"{label}: IDs differ at query {query_index}"
        )
        for a, b in zip(left, right):
            assert a.score == b.score, f"{label}: score differs for {a.chunk_id}"


@contextmanager
def numeric_rank_ordering(ranks: np.ndarray):
    """Substitute rank[candidate_indices] for string keys in np.lexsort."""
    original_argpartition = np.argpartition
    original_flatnonzero = np.flatnonzero
    original_lexsort = np.lexsort
    state: dict[str, np.ndarray | None] = {"candidate_indices": None}

    def tracked_argpartition(values, kth, *args, **kwargs):
        partial = original_argpartition(values, kth, *args, **kwargs)
        take = len(values) - int(kth)
        state["candidate_indices"] = np.asarray(partial[-take:]).copy()
        return partial

    def tracked_flatnonzero(mask):
        selected = original_flatnonzero(mask)
        state["candidate_indices"] = selected
        return selected

    def ranked_lexsort(keys, *args, **kwargs):
        indices = state["candidate_indices"]
        state["candidate_indices"] = None
        if indices is None or len(indices) != len(keys[0]):
            raise AssertionError("numeric-rank benchmark lost candidate index alignment")
        return original_lexsort((ranks[indices], keys[1]), *args, **kwargs)

    np.argpartition = tracked_argpartition
    np.flatnonzero = tracked_flatnonzero
    np.lexsort = ranked_lexsort
    try:
        yield
    finally:
        np.argpartition = original_argpartition
        np.flatnonzero = original_flatnonzero
        np.lexsort = original_lexsort


def build_ranks(chunk_ids: np.ndarray) -> np.ndarray:
    order = np.argsort(chunk_ids, kind="stable")
    ranks = np.empty(len(chunk_ids), dtype=np.int64)
    ranks[order] = np.arange(len(chunk_ids), dtype=np.int64)
    return ranks


def run_case(count: int, dimensions: int, query_count: int, repeats: int, seed: int, k: int):
    rng = np.random.default_rng(seed + count + k)
    vectors = rng.standard_normal((count, dimensions), dtype=np.float64)
    query_matrix = rng.standard_normal((query_count, dimensions), dtype=np.float64)
    queries = [tuple(float(value) for value in query) for query in query_matrix]
    space = EmbeddingSpace("benchmark", f"numeric-rank-e2e-{count}-{k}", "1", dimensions)

    with tempfile.TemporaryDirectory() as directory:
        database = Path(directory) / "vectors.sqlite"
        with SQLiteVectorStore(database) as writer:
            for batch in records(vectors, space):
                writer.upsert_vectors(batch)

        store = SQLiteVectorStore(database, numpy_cache_max_bytes=512 * 1024 * 1024)
        try:
            expected = store.search_vectors_batch(queries, space=space, limit=k)
            key = (space.provider, space.model, space.version, space.dimensions)
            chunk_ids = store._numpy_cache[key][3]
            started = time.perf_counter()
            ranks = build_ranks(chunk_ids)
            rank_build_ms = (time.perf_counter() - started) * 1000
            rank_bytes = int(ranks.nbytes)

            with numeric_rank_ordering(ranks):
                candidate_check = store.search_vectors_batch(queries, space=space, limit=k)
            exact_equal(expected, candidate_check, "numeric-rank candidate")

            baseline_samples: list[float] = []
            candidate_samples: list[float] = []
            for repeat in range(repeats):
                if repeat % 2 == 0:
                    started = time.perf_counter()
                    baseline_result = store.search_vectors_batch(queries, space=space, limit=k)
                    baseline_samples.append(time.perf_counter() - started)
                    started = time.perf_counter()
                    with numeric_rank_ordering(ranks):
                        candidate_result = store.search_vectors_batch(queries, space=space, limit=k)
                    candidate_samples.append(time.perf_counter() - started)
                else:
                    started = time.perf_counter()
                    with numeric_rank_ordering(ranks):
                        candidate_result = store.search_vectors_batch(queries, space=space, limit=k)
                    candidate_samples.append(time.perf_counter() - started)
                    started = time.perf_counter()
                    baseline_result = store.search_vectors_batch(queries, space=space, limit=k)
                    baseline_samples.append(time.perf_counter() - started)
                exact_equal(baseline_result, candidate_result, f"repeat {repeat}")

            baseline = summarize(baseline_samples)
            candidate = summarize(candidate_samples)
            saving_ms = baseline["p50_ms"] - candidate["p50_ms"]
            return {
                "vectors": count,
                "dimensions": dimensions,
                "queries": query_count,
                "k": k,
                "baseline_string_rank": baseline,
                "candidate_numeric_rank": candidate,
                "rank_build_ms": round(rank_build_ms, 4),
                "rank_array_bytes": rank_bytes,
                "warm_end_to_end_speedup_p50": round(
                    baseline["p50_ms"] / max(candidate["p50_ms"], 1e-9), 4
                ),
                "rank_build_break_even_batches": (
                    round(rank_build_ms / saving_ms, 2) if saving_ms > 0 else None
                ),
                "first_batch_with_rank_build_ms": round(candidate["p50_ms"] + rank_build_ms, 4),
                "first_batch_speedup_including_rank_build": round(
                    baseline["p50_ms"] / max(candidate["p50_ms"] + rank_build_ms, 1e-9), 4
                ),
                "exact_ids_and_scores_match": True,
            }
        finally:
            store.close()


def validate_duplicate_ties(dimensions: int, k: int) -> dict[str, bool]:
    vectors = np.zeros((257, dimensions), dtype=np.float64)
    vectors[:, 0] = 1.0
    query = np.zeros(dimensions, dtype=np.float64)
    query[0] = 1.0
    space = EmbeddingSpace("benchmark", "numeric-rank-duplicate-ties", "1", dimensions)
    with tempfile.TemporaryDirectory() as directory:
        database = Path(directory) / "ties.sqlite"
        with SQLiteVectorStore(database) as writer:
            for batch in records(vectors, space):
                writer.upsert_vectors(batch)
        store = SQLiteVectorStore(database, numpy_cache_max_bytes=16 * 1024 * 1024)
        try:
            queries = [tuple(float(value) for value in query)]
            expected = store.search_vectors_batch(queries, space=space, limit=k)
            key = (space.provider, space.model, space.version, space.dimensions)
            ranks = build_ranks(store._numpy_cache[key][3])
            with numeric_rank_ordering(ranks):
                actual = store.search_vectors_batch(queries, space=space, limit=k)
            exact_equal(expected, actual, "duplicate cutoff ties")
            return {
                "exact_ids_and_scores_match": True,
                "deterministic_chunk_id_order": [
                    item.chunk_id for item in actual[0]
                ] == [f"chunk-{index:08d}" for index in range(k)],
            }
        finally:
            store.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", default="1000,5000,10000")
    parser.add_argument("--dimensions", type=int, default=384)
    parser.add_argument("--queries", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--ks", default="10,50,100")
    parser.add_argument("--seed", type=int, default=155)
    args = parser.parse_args()
    counts = [int(value) for value in args.counts.split(",")]
    ks = [int(value) for value in args.ks.split(",")]
    if (
        not counts or any(value <= 0 for value in counts)
        or not ks or any(value <= 0 for value in ks)
        or min(args.dimensions, args.queries, args.repeats) <= 0
        or len(set(counts)) != len(counts) or len(set(ks)) != len(ks)
        or max(counts) * args.dimensions > 10_000_000
        or args.queries * args.dimensions > 1_000_000
    ):
        parser.error("counts, ks, dimensions, queries and repeats must be positive and within safety bounds")

    results = [
        run_case(count, args.dimensions, args.queries, args.repeats, args.seed, k)
        for count in counts for k in ks
    ]
    report = {
        "benchmark": "sqlite-batch-numeric-rank-e2e",
        "synthetic": True,
        "seed": args.seed,
        "methodology": [
            "Both paths use the public SQLiteVectorStore.search_vectors_batch API and identical warm SQLite snapshots.",
            "Numeric ranks are built once from the cache's chunk IDs and reused across repeated batch calls.",
            "End-to-end timing includes scoring, exact top-k, SQLite hydration, metadata decoding and SearchResult construction.",
            "The benchmark-only NumPy monkeypatch is single-threaded; production code and defaults are unchanged.",
            "Rank build cost, O(N) int64 memory, warm speedup and first-batch cost are reported separately.",
        ],
        "duplicate_tie_validation": validate_duplicate_ties(args.dimensions, min(10, max(1, min(ks)))),
        "results": results,
        "limitations": [
            "Synthetic Gaussian vectors and constructed duplicate ties; production score distributions and query batch sizes may differ.",
            "Results represent one local SQLite/NumPy configuration and do not establish production workload performance.",
            "The monkeypatch is a benchmark harness, not an application implementation.",
        ],
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
