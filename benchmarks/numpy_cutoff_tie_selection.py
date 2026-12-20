#!/usr/bin/env python3
"""Benchmark exact cutoff-tie handling strategies for NumPy top-k retrieval.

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


def current_full_scan(scores: np.ndarray, chunk_ids: np.ndarray, k: int):
    count, query_count = scores.shape
    take = min(k, count)
    output = []
    for query_index in range(query_count):
        column = scores[:, query_index]
        if take == count:
            candidates = np.arange(count)
        else:
            partial = np.argpartition(column, count - take)[-take:]
            cutoff = float(np.min(column[partial]))
            candidates = np.flatnonzero(column >= cutoff)
        ordered = candidates[np.lexsort((chunk_ids[candidates], -column[candidates]))][:take]
        output.append((ordered, column[ordered]))
    return output


def count_before_materialize(scores: np.ndarray, chunk_ids: np.ndarray, k: int):
    """Avoid allocating a full candidate-index array when cutoff is unique."""
    count, query_count = scores.shape
    take = min(k, count)
    output = []
    for query_index in range(query_count):
        column = scores[:, query_index]
        if take == count:
            candidates = np.arange(count)
        else:
            partial = np.argpartition(column, count - take)[-take:]
            cutoff = float(np.min(column[partial]))
            if np.count_nonzero(column == cutoff) == 1:
                candidates = partial
            else:
                candidates = np.flatnonzero(column >= cutoff)
        ordered = candidates[np.lexsort((chunk_ids[candidates], -column[candidates]))][:take]
        output.append((ordered, column[ordered]))
    return output


def full_sort_reference(scores: np.ndarray, chunk_ids: np.ndarray, k: int):
    count, query_count = scores.shape
    take = min(k, count)
    return [
        (order := np.lexsort((chunk_ids, -scores[:, query_index]))[:take],
         scores[order, query_index])
        for query_index in range(query_count)
    ]


def assert_same(reference, candidate, label: str):
    assert len(reference) == len(candidate), label
    for expected, actual in zip(reference, candidate):
        assert np.array_equal(expected[0], actual[0]), f"{label}: IDs differ"
        assert np.array_equal(expected[1], actual[1]), f"{label}: scores differ"


def measure(fn, repeats: int):
    samples = []
    result = None
    for _ in range(repeats):
        started = time.perf_counter()
        result = fn()
        samples.append(time.perf_counter() - started)
    return summarize(samples), result


def validate_adversarial(k: int):
    ids = np.asarray([f"id-{i:04d}" for i in range(257)])
    duplicate_scores = np.ones((257, 3), dtype=np.float64)
    duplicate_scores[:, 1] = np.linspace(0.0, 1.0, 257)
    duplicate_scores[:, 2] = np.linspace(1.0, 0.0, 257)
    reference = full_sort_reference(duplicate_scores, ids, k)
    assert_same(reference, current_full_scan(duplicate_scores, ids, k), "duplicate baseline")
    assert_same(reference, count_before_materialize(duplicate_scores, ids, k), "duplicate candidate")

    near_tie = np.tile(np.linspace(0.0, 1.0, 257)[:, None], (1, 3))
    near_tie[-32:, :] = 0.9 + np.arange(32, dtype=np.float64)[:, None] * 1e-14
    reference = full_sort_reference(near_tie, ids, k)
    assert_same(reference, current_full_scan(near_tie, ids, k), "near-tie baseline")
    assert_same(reference, count_before_materialize(near_tie, ids, k), "near-tie candidate")
    return {
        "large_duplicate_cutoff_ties": True,
        "near_tie_scores": True,
        "deterministic_chunk_id_order": True,
    }


def benchmark_case(count: int, dimensions: int, queries: int, repeats: int, seed: int, k: int):
    rng = np.random.default_rng(seed + count)
    vectors = rng.standard_normal((count, dimensions), dtype=np.float64)
    query_matrix = rng.standard_normal((dimensions, queries), dtype=np.float64)
    scores = (vectors @ query_matrix) / (
        np.linalg.norm(vectors, axis=1)[:, None]
        * np.linalg.norm(query_matrix, axis=0)[None, :]
    )
    chunk_ids = np.asarray([f"chunk-{i:08d}" for i in range(count)])

    baseline_metrics, baseline = measure(
        lambda: current_full_scan(scores, chunk_ids, k), repeats
    )
    candidate_metrics, candidate = measure(
        lambda: count_before_materialize(scores, chunk_ids, k), repeats
    )
    reference = full_sort_reference(scores, chunk_ids, k)
    assert_same(reference, baseline, "current full scan")
    assert_same(reference, candidate, "count-before-materialize")

    return {
        "vectors": count,
        "dimensions": dimensions,
        "queries": queries,
        "k": min(k, count),
        "score_matrix_bytes": int(scores.nbytes),
        "current_full_scan": baseline_metrics,
        "count_before_materialize": candidate_metrics,
        "candidate_speedup": round(
            baseline_metrics["p50_ms"] / max(candidate_metrics["p50_ms"], 1e-9), 4
        ),
        "exact_ids_and_scores_match": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", default="1000,5000,10000")
    parser.add_argument("--dimensions", type=int, default=384)
    parser.add_argument("--queries", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=153)
    args = parser.parse_args()
    counts = [int(value) for value in args.counts.split(",")]
    if (
        not counts
        or any(value <= 0 for value in counts)
        or min(args.dimensions, args.queries, args.repeats, args.k) <= 0
        or len(set(counts)) != len(counts)
        or max(counts) * args.dimensions > 10_000_000
        or args.queries * args.dimensions > 1_000_000
    ):
        parser.error("counts, dimensions, queries, repeats and k must be positive and within safety bounds")

    report = {
        "benchmark": "numpy-cutoff-tie-selection",
        "synthetic": True,
        "seed": args.seed,
        "methodology": [
            "Both methods consume the same precomputed float64 cosine score matrix; score computation is excluded.",
            "The baseline materializes all indices whose score is at least the argpartition cutoff.",
            "The candidate counts exact cutoff matches first and reuses the k argpartition indices when the cutoff is unique; it falls back to the baseline scan when ties exist.",
            "Full lexicographic sorting is used only as an exact reference.",
        ],
        "adversarial_validation": validate_adversarial(args.k),
        "results": [
            benchmark_case(count, args.dimensions, args.queries, args.repeats, args.seed, args.k)
            for count in counts
        ],
        "limitations": [
            "Synthetic Gaussian vectors; production score distributions and tie rates may differ.",
            "Timings exclude matrix scoring, SQLite snapshots, SQL hydration and result decoding.",
            "No production code or defaults are changed by this benchmark.",
        ],
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
