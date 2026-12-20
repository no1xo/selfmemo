#!/usr/bin/env python3
"""Evaluate float32 storage/scoring against float64 exact cosine search.

Synthetic benchmark only. It reports ranking parity rather than assuming that
lower precision preserves the exact float64 ordering.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time

import numpy as np


def percentile(samples: list[float], fraction: float) -> float:
    ordered = sorted(samples)
    return round(ordered[min(len(ordered) - 1, int((len(ordered) - 1) * fraction))] * 1000, 4)


def measure(operation, repeats: int) -> tuple[dict[str, float], np.ndarray]:
    samples = []
    result = None
    for _ in range(repeats):
        started = time.perf_counter()
        result = operation()
        samples.append(time.perf_counter() - started)
    return {
        "p50_ms": percentile(samples, 0.50),
        "p95_ms": percentile(samples, 0.95),
        "p99_ms": percentile(samples, 0.99),
        "mean_ms": round(statistics.mean(samples) * 1000, 4),
    }, result


def exact_topk(scores: np.ndarray, ids: np.ndarray, k: int) -> np.ndarray:
    take = min(k, len(scores))
    if take == len(scores):
        candidates = np.arange(len(scores))
    else:
        partial = np.argpartition(scores, len(scores) - take)[-take:]
        cutoff = float(np.min(scores[partial]))
        candidates = np.flatnonzero(scores >= cutoff)
    return candidates[np.lexsort((ids[candidates], -scores[candidates]))][:take]


def score64(matrix: np.ndarray, norms: np.ndarray, query: np.ndarray) -> np.ndarray:
    return (matrix @ query) / (norms * np.linalg.norm(query))


def score32(matrix: np.ndarray, norms: np.ndarray, query: np.ndarray) -> np.ndarray:
    return (matrix @ query) / (norms * np.linalg.norm(query))


def run_case(count: int, dimensions: int, queries: int, k: int, repeats: int, seed: int):
    rng = np.random.default_rng(seed + count)
    raw64 = rng.standard_normal((count, dimensions), dtype=np.float64)
    query64 = rng.standard_normal((queries, dimensions), dtype=np.float64)
    ids = np.asarray([f"chunk-{i:08d}" for i in range(count)])

    started = time.perf_counter()
    norms64 = np.linalg.norm(raw64, axis=1)
    build64_ms = (time.perf_counter() - started) * 1000

    started = time.perf_counter()
    raw32 = raw64.astype(np.float32)
    norms32 = np.linalg.norm(raw32, axis=1)
    build32_ms = (time.perf_counter() - started) * 1000
    query32 = query64.astype(np.float32)

    current_samples, reduced_samples = [], []
    exact_matches = 0
    max_abs_error = 0.0
    for q64, q32 in zip(query64, query32):
        current_stats, reference = measure(lambda: score64(raw64, norms64, q64), repeats)
        reduced_stats, candidate = measure(lambda: score32(raw32, norms32, q32), repeats)
        current_samples.append(current_stats["p50_ms"] / 1000)
        reduced_samples.append(reduced_stats["p50_ms"] / 1000)
        max_abs_error = max(max_abs_error, float(np.max(np.abs(reference - candidate.astype(np.float64)))))
        exact_matches += int(np.array_equal(exact_topk(reference, ids, k), exact_topk(candidate, ids, k)))

    current_latency = {
        "p50_ms": percentile(current_samples, 0.50),
        "p95_ms": percentile(current_samples, 0.95),
        "p99_ms": percentile(current_samples, 0.99),
        "mean_ms": round(statistics.mean(current_samples) * 1000, 4),
    }
    reduced_latency = {
        "p50_ms": percentile(reduced_samples, 0.50),
        "p95_ms": percentile(reduced_samples, 0.95),
        "p99_ms": percentile(reduced_samples, 0.99),
        "mean_ms": round(statistics.mean(reduced_samples) * 1000, 4),
    }
    return {
        "vectors": count,
        "dimensions": dimensions,
        "queries": queries,
        "k": k,
        "float64_matrix_and_norm_bytes": int(raw64.nbytes + count * 8),
        "float32_matrix_and_norm_bytes": int(raw32.nbytes + count * 4),
        "float64_norm_build_ms": round(build64_ms, 4),
        "float32_conversion_and_norm_build_ms": round(build32_ms, 4),
        "float64_exact_scoring": current_latency,
        "float32_scoring": reduced_latency,
        "warm_query_speedup_p50": round(current_latency["p50_ms"] / max(reduced_latency["p50_ms"], 1e-12), 4),
        "max_absolute_score_error": max_abs_error,
        "exact_top_k_matches": exact_matches,
        "exact_top_k_total": queries,
    }


def near_tie_stress(dimensions: int, seed: int, k: int) -> dict[str, object]:
    """Construct candidates whose float64 scores differ below float32 resolution."""
    if dimensions < 2:
        raise ValueError("near-tie stress requires at least two dimensions")
    count = 128
    query64 = np.zeros(dimensions, dtype=np.float64)
    query64[0] = 1.0
    scores = 0.5 + np.arange(count, dtype=np.float64) * 1e-9
    matrix64 = np.zeros((count, dimensions), dtype=np.float64)
    matrix64[:, 0] = scores
    matrix64[:, 1] = np.sqrt(1.0 - scores * scores)
    matrix32 = matrix64.astype(np.float32)
    query32 = query64.astype(np.float32)
    ids = np.asarray([f"chunk-{i:08d}" for i in range(count)])
    norms64 = np.linalg.norm(matrix64, axis=1)
    norms32 = np.linalg.norm(matrix32, axis=1)
    reference = score64(matrix64, norms64, query64)
    candidate = score32(matrix32, norms32, query32)
    return {
        "vectors": count,
        "dimensions": dimensions,
        "k": min(k, count),
        "exact_top_k_match": bool(np.array_equal(exact_topk(reference, ids, k), exact_topk(candidate, ids, k))),
        "max_absolute_score_error": float(np.max(np.abs(reference - candidate.astype(np.float64)))),
        "float64_distinct_scores": int(len(np.unique(reference))),
        "float32_distinct_scores": int(len(np.unique(candidate))),
        "note": "Adversarial near-ties expose ranking changes caused by float32 quantization; this is not a random-distribution estimate.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", default="1000,10000,50000")
    parser.add_argument("--dimensions", type=int, default=384)
    parser.add_argument("--queries", type=int, default=20)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    counts = [int(value) for value in args.counts.split(",")]
    if not counts or any(value <= 0 for value in counts):
        parser.error("--counts must contain positive integers")
    if min(args.dimensions, args.queries, args.k, args.repeats) <= 0:
        parser.error("dimensions, queries, k, and repeats must be positive")
    report = {
        "benchmark": "numpy-float32-exact-search-evaluation",
        "synthetic": True,
        "seed": args.seed,
        "results": [
            run_case(n, args.dimensions, args.queries, args.k, args.repeats, args.seed)
            for n in counts
        ],
        "near_tie_stress": near_tie_stress(args.dimensions, args.seed, args.k),
        "limitations": [
            "Synthetic Gaussian vectors do not represent every embedding distribution.",
            "Timing excludes SQLite snapshot validation, JSON decoding, and row hydration.",
            "Float32 changes score precision and can change the exact float64 ranking for near-tied candidates.",
            "Reported array bytes exclude Python, NumPy allocator, chunk-ID, and SQLite memory.",
        ],
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
