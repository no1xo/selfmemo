#!/usr/bin/env python3
"""Compare repeated cosine scoring with a pre-normalized exact-search matrix.

This is an evaluation benchmark only; production storage and scoring are unchanged.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time

import numpy as np


def stats(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)
    def pct(p: float) -> float:
        return round(ordered[min(len(ordered) - 1, int((len(ordered) - 1) * p))] * 1000, 4)
    return {
        "p50_ms": pct(0.50),
        "p95_ms": pct(0.95),
        "p99_ms": pct(0.99),
        "mean_ms": round(statistics.mean(samples) * 1000, 4),
    }


def timed(operation, repeats: int) -> tuple[dict[str, float], object]:
    samples = []
    result = None
    for _ in range(repeats):
        started = time.perf_counter()
        result = operation()
        samples.append(time.perf_counter() - started)
    return stats(samples), result


def topk(scores: np.ndarray, ids: np.ndarray, k: int) -> np.ndarray:
    take = min(k, len(scores))
    if take == len(scores):
        candidates = np.arange(len(scores))
    else:
        partial = np.argpartition(scores, len(scores) - take)[-take:]
        cutoff = float(np.min(scores[partial]))
        candidates = np.flatnonzero(scores >= cutoff)
    return candidates[np.lexsort((ids[candidates], -scores[candidates]))][:take]


def run_case(count: int, dimensions: int, queries: int, k: int, repeats: int, seed: int):
    rng = np.random.default_rng(seed + count)
    raw = rng.standard_normal((count, dimensions), dtype=np.float64)
    norms = np.linalg.norm(raw, axis=1)
    started = time.perf_counter()
    normalized = raw / norms[:, None]
    normalization_build_ms = (time.perf_counter() - started) * 1000
    ids = np.asarray([f"chunk-{i:08d}" for i in range(count)])
    query_vectors = rng.standard_normal((queries, dimensions), dtype=np.float64)

    def current(query):
        qnorm = np.linalg.norm(query)
        return (raw @ query) / (norms * qnorm)

    def pre_normalized(query):
        return normalized @ (query / np.linalg.norm(query))

    current_samples, normalized_samples = [], []
    max_abs_error = 0.0
    exact_topk_matches = 0
    for query in query_vectors:
        current_stats, current_scores = timed(lambda: current(query), repeats)
        normalized_stats, normalized_scores = timed(lambda: pre_normalized(query), repeats)
        current_samples.append(current_stats["p50_ms"] / 1000)
        normalized_samples.append(normalized_stats["p50_ms"] / 1000)
        max_abs_error = max(max_abs_error, float(np.max(np.abs(current_scores - normalized_scores))))
        exact_topk_matches += int(np.array_equal(topk(current_scores, ids, k), topk(normalized_scores, ids, k)))

    current_latency = stats(current_samples)
    normalized_latency = stats(normalized_samples)
    return {
        "vectors": count,
        "dimensions": dimensions,
        "queries": queries,
        "k": k,
        "matrix_bytes_current": int(raw.nbytes + norms.nbytes),
        "matrix_bytes_pre_normalized": int(normalized.nbytes),
        "pre_normalization_build_ms": round(normalization_build_ms, 4),
        "current_cosine_scoring": current_latency,
        "pre_normalized_dot_scoring": normalized_latency,
        "warm_query_speedup_p50": round(current_latency["p50_ms"] / max(normalized_latency["p50_ms"], 1e-12), 4),
        "max_absolute_score_error": max_abs_error,
        "exact_top_k_matches": exact_topk_matches,
        "exact_top_k_total": queries,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", default="1000,10000,50000")
    parser.add_argument("--dimensions", type=int, default=384)
    parser.add_argument("--queries", type=int, default=20)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    counts = [int(v) for v in args.counts.split(",")]
    if not counts or any(v <= 0 for v in counts):
        parser.error("--counts must contain positive integers")
    if min(args.dimensions, args.queries, args.k, args.repeats) <= 0:
        parser.error("dimensions, queries, k, and repeats must be positive")
    report = {
        "benchmark": "pre-normalized-cosine-evaluation",
        "synthetic": True,
        "seed": args.seed,
        "results": [run_case(n, args.dimensions, args.queries, args.k, args.repeats, args.seed) for n in counts],
        "limitations": [
            "Synthetic Gaussian vectors do not represent every embedding distribution.",
            "Warm scoring excludes SQLite snapshot validation and row hydration.",
            "Pre-normalization build time is reported separately and must be amortized over queries.",
            "Floating-point rounding can alter extremely close rankings; exact top-k parity is explicitly reported.",
        ],
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
