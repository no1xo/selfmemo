#!/usr/bin/env python3
"""Compare exact per-query and axis-vectorized NumPy batch top-k selection.

Research-only. No production code or retrieval defaults are changed.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time

import numpy as np


def summarize(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)
    return {
        "p50_ms": round(statistics.median(samples) * 1000, 4),
        "p95_ms": round(ordered[min(len(ordered) - 1, math.ceil(len(ordered) * .95) - 1)] * 1000, 4),
        "mean_ms": round(statistics.mean(samples) * 1000, 4),
    }


def per_query_topk(scores: np.ndarray, chunk_ids: np.ndarray, k: int):
    count, query_count = scores.shape
    take = min(k, count)
    selected = []
    for query_index in range(query_count):
        column = scores[:, query_index]
        if take == count:
            candidates = np.arange(count)
        else:
            partial = np.argpartition(column, count - take)[-take:]
            cutoff = float(np.min(column[partial]))
            candidates = np.flatnonzero(column >= cutoff)
        ordered = candidates[np.lexsort((chunk_ids[candidates], -column[candidates]))][:take]
        selected.append((ordered, column[ordered]))
    return selected


def axis_vectorized_topk(scores: np.ndarray, chunk_ids: np.ndarray, k: int):
    count, query_count = scores.shape
    take = min(k, count)
    if take == count:
        partitions = np.broadcast_to(np.arange(count)[:, None], (count, query_count))
    else:
        partitions = np.argpartition(scores, count - take, axis=0)[-take:, :]
    selected = []
    for query_index in range(query_count):
        column = scores[:, query_index]
        if take == count:
            candidates = partitions[:, query_index]
        else:
            cutoff = float(np.min(column[partitions[:, query_index]]))
            candidates = np.flatnonzero(column >= cutoff)
        ordered = candidates[np.lexsort((chunk_ids[candidates], -column[candidates]))][:take]
        selected.append((ordered, column[ordered]))
    return selected


def full_sort_topk(scores: np.ndarray, chunk_ids: np.ndarray, k: int):
    count, query_count = scores.shape
    take = min(k, count)
    selected = []
    for query_index in range(query_count):
        column = scores[:, query_index]
        ordered = np.lexsort((chunk_ids, -column))[:take]
        selected.append((ordered, column[ordered]))
    return selected


def assert_same(reference, candidate, *, label: str):
    assert len(reference) == len(candidate), label
    for expected, actual in zip(reference, candidate):
        assert np.array_equal(expected[0], actual[0]), f"{label}: selected row IDs differ"
        assert np.array_equal(expected[1], actual[1]), f"{label}: selected scores differ"


def measure(fn, repeats: int):
    samples = []
    result = None
    for _ in range(repeats):
        started = time.perf_counter()
        result = fn()
        samples.append(time.perf_counter() - started)
    return summarize(samples), result


def benchmark_case(count: int, dimensions: int, query_count: int, repeats: int, seed: int, k: int):
    rng = np.random.default_rng(seed + count)
    matrix = rng.standard_normal((count, dimensions), dtype=np.float64)
    queries = rng.standard_normal((dimensions, query_count), dtype=np.float64)
    norms = np.linalg.norm(matrix, axis=1)
    query_norms = np.linalg.norm(queries, axis=0)
    scores = (matrix @ queries) / (norms[:, None] * query_norms[None, :])
    chunk_ids = np.asarray([f"chunk-{i:08d}" for i in range(count)])

    reference, expected = measure(lambda: per_query_topk(scores, chunk_ids, k), repeats)
    vectorized, actual = measure(lambda: axis_vectorized_topk(scores, chunk_ids, k), repeats)
    full_sort, sorted_result = measure(lambda: full_sort_topk(scores, chunk_ids, k), repeats)
    assert_same(expected, actual, label="axis-vectorized")
    assert_same(expected, sorted_result, label="full-sort")

    return {
        "vectors": count,
        "dimensions": dimensions,
        "queries": query_count,
        "k": k,
        "score_matrix_bytes": int(scores.nbytes),
        "per_query_partition": reference,
        "axis_vectorized_partition": vectorized,
        "full_sort_reference": full_sort,
        "axis_vectorized_speedup": round(reference["p50_ms"] / max(vectorized["p50_ms"], 1e-9), 4),
        "full_sort_speedup": round(reference["p50_ms"] / max(full_sort["p50_ms"], 1e-9), 4),
        "exact_ids_and_scores_match": True,
    }


def validate_adversarial_ties(k: int):
    dimensions = 32
    query = np.ones(dimensions, dtype=np.float64)
    matrix = np.tile(query, (257, 1))
    # Duplicate vectors produce a large cutoff tie; lexical chunk order is the contract.
    chunk_ids = np.asarray([f"z-{i:04d}" if i % 2 == 0 else f"a-{i:04d}" for i in range(len(matrix))])
    scores = (matrix @ query[:, None]) / (
        np.linalg.norm(matrix, axis=1)[:, None] * np.linalg.norm(query)[None, None]
    )
    reference = per_query_topk(scores, chunk_ids, k)
    candidate = axis_vectorized_topk(scores, chunk_ids, k)
    assert_same(reference, candidate, label="duplicate-vector ties")

    # Scores separated near machine precision exercise the exact cutoff boundary.
    near = np.tile(query, (257, 1))
    near[:, 0] += np.arange(len(near), dtype=np.float64) * 1e-13
    near_scores = (near @ query[:, None]) / (
        np.linalg.norm(near, axis=1)[:, None] * np.linalg.norm(query)[None, None]
    )
    reference = per_query_topk(near_scores, chunk_ids, k)
    candidate = axis_vectorized_topk(near_scores, chunk_ids, k)
    assert_same(reference, candidate, label="near-tie scores")
    return {"duplicate_vector_cutoff_ties": True, "near_tie_scores": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", default="1000,5000,10000")
    parser.add_argument("--dimensions", type=int, default=384)
    parser.add_argument("--queries", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=152)
    args = parser.parse_args()
    counts = [int(value) for value in args.counts.split(",")]
    if (not counts or any(value <= 0 for value in counts)
            or min(args.dimensions, args.queries, args.repeats, args.k) <= 0
            or len(set(counts)) != len(counts)
            or max(counts) * args.dimensions > 10_000_000
            or args.queries * args.dimensions > 1_000_000):
        parser.error("counts, dimensions, queries, repeats and k must be positive and within safety bounds")

    report = {
        "benchmark": "numpy-batch-topk-vectorization",
        "synthetic": True,
        "seed": args.seed,
        "methodology": [
            "All methods consume the same precomputed float64 cosine score matrix; scoring cost is excluded from top-k timing.",
            "The per-query implementation mirrors the current production partition/tie-expansion/lexsort policy.",
            "The axis-vectorized candidate performs one argpartition along the query axis, then preserves per-query cutoff-tie expansion and deterministic chunk-ID ordering.",
            "Full lexicographic sort is an exact reference, not a proposed production implementation.",
        ],
        "adversarial_validation": validate_adversarial_ties(args.k),
        "results": [
            benchmark_case(count, args.dimensions, args.queries, args.repeats, args.seed, args.k)
            for count in counts
        ],
        "limitations": [
            "Synthetic Gaussian vectors; production distributions and query counts may differ.",
            "Top-k timings exclude score-matrix construction, SQLite snapshot handling, SQL hydration and result decoding.",
            "No production behavior or default is changed by this benchmark.",
        ],
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
