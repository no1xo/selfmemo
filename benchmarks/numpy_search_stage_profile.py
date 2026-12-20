#!/usr/bin/env python3
"""Profile the NumPy exact-search hot path by computational stage.

This is a synthetic microbenchmark. It does not model SQLite snapshot checks,
JSON decoding, or application-level result hydration.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time

import numpy as np


def percentile_ms(samples: list[float], fraction: float) -> float:
    ordered = sorted(samples)
    index = min(len(ordered) - 1, int((len(ordered) - 1) * fraction))
    return round(ordered[index] * 1000, 4)


def measure(operation, repeats: int) -> dict[str, float]:
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        operation()
        samples.append(time.perf_counter() - started)
    return {
        "p50_ms": percentile_ms(samples, 0.50),
        "p95_ms": percentile_ms(samples, 0.95),
        "p99_ms": percentile_ms(samples, 0.99),
        "mean_ms": round(statistics.mean(samples) * 1000, 4),
    }


def run_case(count: int, dimensions: int, k: int, repeats: int, seed: int) -> dict[str, object]:
    rng = np.random.default_rng(seed + count + dimensions)
    matrix = rng.standard_normal((count, dimensions), dtype=np.float64)
    norms = np.linalg.norm(matrix, axis=1)
    query = rng.standard_normal(dimensions, dtype=np.float64)
    query_norm = np.linalg.norm(query)
    chunk_ids = np.asarray([f"chunk-{i:08d}" for i in range(count)])
    take = min(k, count)

    scores_holder: dict[str, np.ndarray] = {}

    def dot_product() -> None:
        scores_holder["dot"] = matrix @ query

    def cosine_normalization() -> None:
        dot = scores_holder.get("dot")
        if dot is None:
            dot = matrix @ query
        scores_holder["scores"] = dot / (norms * query_norm)

    def partition_and_tie_expansion() -> None:
        scores = scores_holder["scores"]
        if take == count:
            candidates = np.arange(count)
        else:
            partial = np.argpartition(scores, count - take)[-take:]
            cutoff = float(np.min(scores[partial]))
            candidates = np.flatnonzero(scores >= cutoff)
        scores_holder["candidates"] = candidates

    def deterministic_order() -> None:
        candidates = scores_holder["candidates"]
        scores = scores_holder["scores"]
        ordered = candidates[np.lexsort((chunk_ids[candidates], -scores[candidates]))][:take]
        scores_holder["ordered"] = ordered

    # Warm every stage and validate exact parity against a full deterministic sort.
    dot_product()
    cosine_normalization()
    partition_and_tie_expansion()
    deterministic_order()
    oracle = np.lexsort((chunk_ids, -scores_holder["scores"]))[:take]
    if not np.array_equal(scores_holder["ordered"], oracle):
        raise AssertionError("partition path differs from full deterministic sort")

    # Each measurement includes only the named stage; prerequisites are prepared
    # outside the timed operation so stage costs can be compared independently.
    dot = measure(dot_product, repeats)
    dot_product()
    normalization = measure(cosine_normalization, repeats)
    cosine_normalization()
    partition = measure(partition_and_tie_expansion, repeats)
    partition_and_tie_expansion()
    ordering = measure(deterministic_order, repeats)

    def full_numpy_path() -> None:
        scores = (matrix @ query) / (norms * query_norm)
        if take == count:
            candidates = np.arange(count)
        else:
            partial = np.argpartition(scores, count - take)[-take:]
            cutoff = float(np.min(scores[partial]))
            candidates = np.flatnonzero(scores >= cutoff)
        candidates[np.lexsort((chunk_ids[candidates], -scores[candidates]))][:take]

    full = measure(full_numpy_path, repeats)
    return {
        "vectors": count,
        "dimensions": dimensions,
        "k": take,
        "matrix_bytes": int(matrix.nbytes),
        "dot_product": dot,
        "cosine_normalization": normalization,
        "partition_and_tie_expansion": partition,
        "deterministic_ordering": ordering,
        "full_numpy_path": full,
        "exact_top_k_parity": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", default="1000,10000,50000")
    parser.add_argument("--dimensions", type=int, default=384)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    counts = [int(value) for value in args.counts.split(",")]
    if not counts or any(value <= 0 for value in counts):
        parser.error("--counts must contain positive integers")
    if min(args.dimensions, args.k, args.repeats) <= 0:
        parser.error("dimensions, k, and repeats must be positive")
    report = {
        "benchmark": "numpy-exact-search-stage-profile",
        "synthetic": True,
        "seed": args.seed,
        "results": [
            run_case(count, args.dimensions, args.k, args.repeats, args.seed)
            for count in counts
        ],
        "limitations": [
            "Synthetic Gaussian vectors do not represent every embedding distribution.",
            "Stage timings exclude SQLite snapshot validation, cache lookup, and row hydration.",
            "Shared CI runner timings are diagnostic, not production latency guarantees.",
        ],
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
