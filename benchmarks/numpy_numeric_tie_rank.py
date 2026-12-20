#!/usr/bin/env python3
"""Benchmark deterministic exact top-k tie-ranking strategies.

Research-only. Compares string chunk-ID lexicographic ordering with a cached
numeric rank representation; includes rank-build cost and cache-memory impact.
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


def candidate_indices(scores: np.ndarray, k: int) -> np.ndarray:
    count = len(scores)
    take = min(k, count)
    if take == count:
        return np.arange(count)
    partial = np.argpartition(scores, count - take)[-take:]
    cutoff = float(np.min(scores[partial]))
    if np.count_nonzero(scores == cutoff) == 1:
        return partial
    return np.flatnonzero(scores >= cutoff)


def rank_string_ids(scores: np.ndarray, chunk_ids: np.ndarray, k: int):
    candidates = candidate_indices(scores, k)
    order = np.lexsort((chunk_ids[candidates], -scores[candidates]))[:k]
    selected = candidates[order]
    return selected, scores[selected]


def rank_numeric_ids(scores: np.ndarray, chunk_rank: np.ndarray, k: int):
    candidates = candidate_indices(scores, k)
    order = np.lexsort((chunk_rank[candidates], -scores[candidates]))[:k]
    selected = candidates[order]
    return selected, scores[selected]


def rank_stable_two_pass(scores: np.ndarray, chunk_rank: np.ndarray, k: int):
    candidates = candidate_indices(scores, k)
    by_id = candidates[np.argsort(chunk_rank[candidates], kind="stable")]
    by_score = np.argsort(-scores[by_id], kind="stable")[:k]
    selected = by_id[by_score]
    return selected, scores[selected]


def full_reference(scores: np.ndarray, chunk_ids: np.ndarray, k: int):
    selected = np.lexsort((chunk_ids, -scores))[:k]
    return selected, scores[selected]


def measure(fn, repeats: int):
    samples = []
    result = None
    for _ in range(repeats):
        started = time.perf_counter()
        result = fn()
        samples.append(time.perf_counter() - started)
    return summarize(samples), result


def run_case(count: int, dimensions: int, queries: int, repeats: int, k: int, seed: int):
    rng = np.random.default_rng(seed + count + k)
    vectors = rng.standard_normal((count, dimensions), dtype=np.float64)
    query_matrix = rng.standard_normal((dimensions, queries), dtype=np.float64)
    scores = (vectors @ query_matrix) / (
        np.linalg.norm(vectors, axis=1)[:, None]
        * np.linalg.norm(query_matrix, axis=0)[None, :]
    )
    chunk_ids = np.asarray([f"chunk-{i:08d}" for i in rng.permutation(count)])
    rank_started = time.perf_counter()
    id_order = np.argsort(chunk_ids, kind="stable")
    chunk_rank = np.empty(count, dtype=np.int64)
    chunk_rank[id_order] = np.arange(count, dtype=np.int64)
    rank_build_ms = (time.perf_counter() - rank_started) * 1000

    methods = {
        "string_lexsort": lambda col: rank_string_ids(col, chunk_ids, k),
        "numeric_rank_lexsort": lambda col: rank_numeric_ids(col, chunk_rank, k),
        "numeric_rank_stable_two_pass": lambda col: rank_stable_two_pass(col, chunk_rank, k),
    }
    timings = {}
    parity = True
    for name, method in methods.items():
        metrics, outputs = measure(
            lambda: [method(scores[:, q]) for q in range(queries)], repeats
        )
        timings[name] = metrics
        reference = [full_reference(scores[:, q], chunk_ids, k) for q in range(queries)]
        for expected, actual in zip(reference, outputs):
            if not np.array_equal(expected[0], actual[0]) or not np.array_equal(expected[1], actual[1]):
                parity = False
                raise AssertionError(f"{name} differs from full lexicographic reference")
    baseline = timings["string_lexsort"]["p50_ms"]
    return {
        "vectors": count,
        "dimensions": dimensions,
        "queries": queries,
        "k": min(k, count),
        "rank_build_ms": round(rank_build_ms, 4),
        "numeric_rank_bytes": int(chunk_rank.nbytes),
        "timings": timings,
        "speedup_vs_string": {
            name: round(baseline / max(metrics["p50_ms"], 1e-9), 4)
            for name, metrics in timings.items()
        },
        "exact_ids_and_scores_match": parity,
    }


def validate_adversarial(k: int):
    ids = np.asarray([f"id-{i:04d}" for i in range(257)])
    ranks_order = np.argsort(ids, kind="stable")
    ranks = np.empty(len(ids), dtype=np.int64)
    ranks[ranks_order] = np.arange(len(ids), dtype=np.int64)
    fixtures = [
        np.ones(257, dtype=np.float64),
        np.linspace(0.0, 1.0, 257, dtype=np.float64),
        np.concatenate([np.linspace(0.0, .9, 225), .9 + np.arange(32) * 1e-14]),
    ]
    for scores in fixtures:
        expected = full_reference(scores, ids, k)
        for actual in (
            rank_string_ids(scores, ids, k),
            rank_numeric_ids(scores, ranks, k),
            rank_stable_two_pass(scores, ranks, k),
        ):
            assert np.array_equal(expected[0], actual[0])
            assert np.array_equal(expected[1], actual[1])
    return {
        "large_duplicate_cutoff_ties": True,
        "near_tie_scores": True,
        "deterministic_chunk_id_order": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", default="1000,5000,10000")
    parser.add_argument("--ks", default="10,50,100")
    parser.add_argument("--dimensions", type=int, default=384)
    parser.add_argument("--queries", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--seed", type=int, default=154)
    args = parser.parse_args()
    counts = [int(x) for x in args.counts.split(",")]
    ks = [int(x) for x in args.ks.split(",")]
    if (not counts or not ks or any(x <= 0 for x in counts + ks)
        or min(args.dimensions, args.queries, args.repeats) <= 0
        or len(set(counts)) != len(counts) or len(set(ks)) != len(ks)
        or max(counts) * args.dimensions > 10_000_000
        or args.queries * args.dimensions > 1_000_000):
        parser.error("all sizes must be positive, unique and within safety bounds")
    report = {
        "benchmark": "numpy-numeric-tie-rank",
        "synthetic": True,
        "seed": args.seed,
        "methodology": [
            "All strategies consume the same precomputed float64 score matrix.",
            "Numeric ranks are built once from lexicographically sorted chunk IDs and reused across queries.",
            "Rank construction time and int64 memory are reported separately from per-query selection.",
            "Every output is checked against a full lexicographic exact reference.",
        ],
        "adversarial_validation": validate_adversarial(max(1, min(10, max(ks)))),
        "results": [
            run_case(count, args.dimensions, args.queries, args.repeats, k, args.seed)
            for count in counts for k in ks
        ],
        "limitations": [
            "Synthetic Gaussian vectors; production score distributions and requested k values may differ.",
            "Timings exclude SQLite snapshot, vector hydration, metadata decoding and result construction.",
            "Numeric rank adds O(N) int64 cache memory and one-time O(N log N) construction.",
            "No production code or defaults are changed by this benchmark.",
        ],
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
