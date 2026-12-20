#!/usr/bin/env python3
"""Evaluate error-bounded float32 candidate screening with float64 refinement.

The screening bound covers float32 input quantization plus a conservative
standard floating-point dot/norm/division error allowance. It assumes IEEE-754
round-to-nearest operations without float32 overflow or underflow. This is a
research benchmark, not a production implementation.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time

import numpy as np


_FLOAT32_EPS = float(np.finfo(np.float32).eps)
_FLOAT32_UNIT_ROUNDOFF = _FLOAT32_EPS / 2.0


def percentile_ms(samples: list[float], fraction: float) -> float:
    ordered = sorted(samples)
    return round(ordered[min(len(ordered) - 1, int((len(ordered) - 1) * fraction))] * 1000, 4)


def timing(operation, repeats: int):
    samples = []
    result = None
    for _ in range(repeats):
        started = time.perf_counter()
        result = operation()
        samples.append(time.perf_counter() - started)
    return {
        "p50_ms": percentile_ms(samples, 0.50),
        "p95_ms": percentile_ms(samples, 0.95),
        "p99_ms": percentile_ms(samples, 0.99),
        "mean_ms": round(statistics.mean(samples) * 1000, 4),
    }, result


def topk(scores: np.ndarray, ids: np.ndarray, k: int) -> np.ndarray:
    take = min(k, len(scores))
    if take == len(scores):
        candidates = np.arange(len(scores))
    else:
        partial = np.argpartition(scores, len(scores) - take)[-take:]
        cutoff = float(np.min(scores[partial]))
        candidates = np.flatnonzero(scores >= cutoff)
    return candidates[np.lexsort((ids[candidates], -scores[candidates]))][:take]


def cosine64(matrix: np.ndarray, norms: np.ndarray, query: np.ndarray) -> np.ndarray:
    return (matrix @ query) / (norms * np.linalg.norm(query))


def cosine32(matrix: np.ndarray, norms: np.ndarray, query: np.ndarray) -> np.ndarray:
    return (matrix @ query) / (norms * np.linalg.norm(query))


def gamma_n(operations: int) -> float:
    product = operations * _FLOAT32_UNIT_ROUNDOFF
    if product >= 1.0:
        raise ValueError("dimension is too large for the floating-point error model")
    return product / (1.0 - product)


def screening_error_bounds(
    raw64: np.ndarray,
    raw32: np.ndarray,
    row_norms64: np.ndarray,
    query64: np.ndarray,
    query32: np.ndarray,
) -> np.ndarray:
    """Per-row absolute score-error bounds under the documented FP model."""
    row_error = np.linalg.norm(raw32.astype(np.float64) - raw64, axis=1)
    query_error = float(np.linalg.norm(query32.astype(np.float64) - query64))
    row_relative = np.divide(
        row_error, row_norms64, out=np.full_like(row_error, np.inf), where=row_norms64 > 0
    )
    query_relative = query_error / float(np.linalg.norm(query64))
    # Unit-vector perturbation: ||a/||a|| - b/||b|||| <= 2||a-b||/||a||.
    quantization = 2.0 * row_relative + 2.0 * query_relative
    # Conservative allowance for float32 dot, two norm reductions, sqrt and division.
    roundoff = 8.0 * gamma_n(raw64.shape[1] + 2) + 16.0 * _FLOAT32_UNIT_ROUNDOFF
    return np.nextafter(quantization + roundoff, np.inf)


def adaptive_refine(
    approximate_scores: np.ndarray,
    error_bounds: np.ndarray,
    raw64: np.ndarray,
    norms64: np.ndarray,
    query64: np.ndarray,
    ids: np.ndarray,
    k: int,
) -> tuple[np.ndarray, int, float]:
    """Refine every candidate whose upper bound can reach the kth lower bound."""
    lower = approximate_scores - error_bounds
    upper = approximate_scores + error_bounds
    kth_lower = float(np.partition(lower, len(lower) - min(k, len(lower)))[len(lower) - min(k, len(lower))])
    candidates = np.flatnonzero(upper >= kth_lower)
    exact_candidate_scores = cosine64(raw64[candidates], norms64[candidates], query64)
    refined_scores = np.full(len(approximate_scores), -np.inf, dtype=np.float64)
    refined_scores[candidates] = exact_candidate_scores
    selected = candidates[np.lexsort((ids[candidates], -refined_scores[candidates]))[:min(k, len(candidates))]]
    return selected, len(candidates), kth_lower


def run_case(count: int, dimensions: int, queries: int, k: int, repeats: int, seed: int):
    rng = np.random.default_rng(seed + count + dimensions)
    raw64 = rng.standard_normal((count, dimensions), dtype=np.float64)
    norms64 = np.linalg.norm(raw64, axis=1)
    raw32 = raw64.astype(np.float32)
    norms32 = np.linalg.norm(raw32, axis=1)
    ids = np.asarray([f"chunk-{i:08d}" for i in range(count)])
    query_vectors = rng.standard_normal((queries, dimensions), dtype=np.float64)

    build_started = time.perf_counter()
    # These row-wise quantization terms are cache-build metadata in this model.
    row_error = np.linalg.norm(raw32.astype(np.float64) - raw64, axis=1)
    row_quantization_bound = 2.0 * row_error / norms64
    bound_build_ms = (time.perf_counter() - build_started) * 1000

    exact_matches = 0
    candidate_counts = []
    max_observed_error = 0.0
    min_bound_margin = math.inf
    exact_times, adaptive_times = [], []
    for query64 in query_vectors:
        query32 = query64.astype(np.float32)
        query_error = float(np.linalg.norm(query32.astype(np.float64) - query64))
        query_quantization_bound = 2.0 * query_error / float(np.linalg.norm(query64))
        roundoff = 8.0 * gamma_n(dimensions + 2) + 16.0 * _FLOAT32_UNIT_ROUNDOFF
        bounds = np.nextafter(row_quantization_bound + query_quantization_bound + roundoff, np.inf)

        exact_stats, _ = timing(
            lambda: topk(cosine64(raw64, norms64, query64), ids, k), repeats
        )
        exact_scores = cosine64(raw64, norms64, query64)
        exact_times.append(exact_stats["p50_ms"] / 1000)
        approx_scores = cosine32(raw32, norms32, query32)

        def adaptive():
            approximate_scores = cosine32(raw32, norms32, query32)
            return adaptive_refine(
                approximate_scores, bounds, raw64, norms64, query64, ids, k
            )

        adaptive_stats, (selected, candidate_count, kth_lower) = timing(adaptive, repeats)
        adaptive_times.append(adaptive_stats["p50_ms"] / 1000)
        reference = topk(exact_scores, ids, k)
        exact_matches += int(np.array_equal(selected, reference))
        candidate_counts.append(candidate_count)
        observed = np.abs(approx_scores - exact_scores)
        max_observed_error = max(max_observed_error, float(np.max(observed)))
        min_bound_margin = min(min_bound_margin, float(np.min(bounds - observed)))
        # Independently verify that every float64 top-k member survives screening.
        if not set(reference).issubset(set(np.flatnonzero(approx_scores + bounds >= kth_lower))):
            raise AssertionError("error-bound screening discarded a float64 top-k candidate")

    exact_p50 = percentile_ms(exact_times, 0.50)
    adaptive_p50 = percentile_ms(adaptive_times, 0.50)
    return {
        "vectors": count,
        "dimensions": dimensions,
        "queries": queries,
        "k": k,
        "float64_matrix_bytes": int(raw64.nbytes + norms64.nbytes),
        "float32_matrix_bytes": int(raw32.nbytes + norms32.nbytes),
        "row_error_bound_build_ms": round(bound_build_ms, 4),
        "float64_exact_query_p50_ms": exact_p50,
        "float32_adaptive_refine_query_p50_ms": adaptive_p50,
        "adaptive_speedup_p50": round(exact_p50 / max(adaptive_p50, 1e-12), 4),
        "candidate_count_p50": int(np.median(candidate_counts)),
        "candidate_fraction_p50": round(float(np.median(candidate_counts)) / count, 6),
        "candidate_count_max": max(candidate_counts),
        "exact_top_k_matches": exact_matches,
        "exact_top_k_total": queries,
        "max_observed_score_error": max_observed_error,
        "minimum_bound_margin": min_bound_margin,
    }


def adversarial_cases(dimensions: int, seed: int, k: int) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    cases = []
    # Scores separated below float32 resolution: adaptive bounds must retain
    # every exact winner even though raw float32 ranking collapses distinctions.
    q = np.zeros(dimensions, dtype=np.float64)
    q[0] = 1.0
    scores = 0.5 + np.arange(128, dtype=np.float64) * 1e-9
    near = np.zeros((128, dimensions), dtype=np.float64)
    near[:, 0] = scores
    near[:, 1] = np.sqrt(1.0 - scores * scores)
    cases.append(("near_tie", near, q))
    # Exact ties test deterministic chunk-id ordering at the kth boundary.
    tied = np.zeros((64, dimensions), dtype=np.float64)
    tied[:, 0] = 1.0
    cases.append(("exact_tie", tied, q))
    # Broad dynamic range probes quantization error bounds for small components.
    scaled = rng.standard_normal((96, dimensions), dtype=np.float64)
    scaled *= np.geomspace(1e-3, 1e3, len(scaled))[:, None]
    q_scaled = rng.standard_normal(dimensions, dtype=np.float64)
    cases.append(("dynamic_range", scaled, q_scaled))

    reports = []
    for name, matrix64, query64 in cases:
        matrix32 = matrix64.astype(np.float32)
        norms64 = np.linalg.norm(matrix64, axis=1)
        norms32 = np.linalg.norm(matrix32, axis=1)
        query32 = query64.astype(np.float32)
        approx = cosine32(matrix32, norms32, query32)
        exact = cosine64(matrix64, norms64, query64)
        ids = np.asarray([f"id-{i:04d}" for i in range(len(matrix64))])
        bounds = screening_error_bounds(matrix64, matrix32, norms64, query64, query32)
        selected, candidate_count, threshold = adaptive_refine(
            approx, bounds, matrix64, norms64, query64, ids, k
        )
        reference = topk(exact, ids, k)
        assert np.array_equal(selected, reference), f"{name}: adaptive top-k mismatch"
        assert np.all(bounds >= np.abs(approx - exact)), f"{name}: score error exceeded bound"
        reports.append({
            "case": name,
            "float32_top_k_matches": bool(np.array_equal(topk(approx, ids, k), reference)),
            "adaptive_top_k_matches": True,
            "candidate_count": candidate_count,
            "candidate_total": len(matrix64),
            "bound_covers_all_scores": True,
            "kth_lower_bound": threshold,
        })
    return {"cases": reports, "all_adaptive_exact": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", default="1000,10000,50000")
    parser.add_argument("--dimensions", type=int, default=384)
    parser.add_argument("--queries", type=int, default=20)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=44)
    args = parser.parse_args()
    counts = [int(value) for value in args.counts.split(",")]
    if not counts or any(value <= 0 for value in counts):
        parser.error("--counts must contain positive integers")
    if min(args.dimensions, args.queries, args.k, args.repeats) <= 0:
        parser.error("dimensions, queries, k, and repeats must be positive")
    report = {
        "benchmark": "numpy-float32-adaptive-refinement",
        "synthetic": True,
        "seed": args.seed,
        "error_model": {
            "input_quantization": "2*||x32-x64||/||x64|| per row plus the corresponding query term",
            "arithmetic": "8*gamma_(dimensions+2) + 16*u32 conservative allowance",
            "assumptions": [
                "IEEE-754 round-to-nearest",
                "float32 dot, norm, square-root and division operations do not overflow or underflow",
                "the standard gamma_n floating-point model applies to the NumPy/BLAS reductions",
            ],
            "screening_rule": "refine all rows with approximate_score + error_bound >= kth_largest(approximate_score - error_bound)",
        },
        "results": [
            run_case(n, args.dimensions, args.queries, args.k, args.repeats, args.seed)
            for n in counts
        ],
        "adversarial": adversarial_cases(args.dimensions, args.seed, args.k),
        "limitations": [
            "Synthetic vectors do not represent every embedding distribution.",
            "The benchmark retains float64 source rows to model exact refinement; production would fetch selected rows from SQLite.",
            "The error guarantee is conditional on the stated floating-point model and normal-range operations.",
            "Timing excludes SQLite snapshot validation, JSON decoding and database row hydration.",
            "A large error interval can expand the candidate set to the full corpus, preserving correctness but eliminating speedup.",
        ],
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
