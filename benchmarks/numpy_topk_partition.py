#!/usr/bin/env python3
"""Benchmark exact NumPy top-k partition strategies without changing ranking semantics."""
from __future__ import annotations

import argparse
import json
import statistics
import time

import numpy as np


def rank(scores: np.ndarray, chunk_ids: np.ndarray, k: int, strategy: str) -> list[str]:
    take = min(k, len(scores))
    if take == len(scores):
        candidates = np.arange(len(scores))
    else:
        if strategy == "negated":
            partial = np.argpartition(-scores, take - 1)[:take]
        elif strategy == "ascending":
            partial = np.argpartition(scores, len(scores) - take)[-take:]
        else:
            raise ValueError(f"unknown partition strategy: {strategy}")
        cutoff = float(np.min(scores[partial]))
        candidates = np.flatnonzero(scores >= cutoff)
    ordered = candidates[np.lexsort((chunk_ids[candidates], -scores[candidates]))][:take]
    return [str(chunk_ids[index]) for index in ordered]


def summarize(samples_ns: list[int]) -> dict[str, float]:
    ordered = sorted(samples_ns)

    def percentile(fraction: float) -> float:
        index = min(len(ordered) - 1, int((len(ordered) - 1) * fraction))
        return round(ordered[index] / 1_000_000, 4)

    return {
        "p50_ms": percentile(0.50),
        "p95_ms": percentile(0.95),
        "p99_ms": percentile(0.99),
        "mean_ms": round(statistics.mean(ordered) / 1_000_000, 4),
    }


def run_case(count: int, repeats: int, k: int, seed: int) -> dict[str, object]:
    rng = np.random.default_rng(seed + count)
    scores = rng.random(count, dtype=np.float64)
    chunk_ids = np.asarray([f"chunk-{index:08d}" for index in range(count)])

    expected = rank(scores, chunk_ids, k, "negated")
    actual = rank(scores, chunk_ids, k, "ascending")
    if actual != expected:
        raise AssertionError("ascending partition changed exact ordered top-k results")

    tie_scores = rng.integers(0, 32, size=count).astype(np.float64)
    tie_expected = rank(tie_scores, chunk_ids, k, "negated")
    tie_actual = rank(tie_scores, chunk_ids, k, "ascending")
    if tie_actual != tie_expected:
        raise AssertionError("ascending partition changed tie-heavy ordered top-k results")

    for _ in range(10):
        rank(scores, chunk_ids, k, "negated")
        rank(scores, chunk_ids, k, "ascending")

    timings = {"negated": [], "ascending": []}
    for _ in range(repeats):
        for strategy in ("negated", "ascending"):
            started = time.perf_counter_ns()
            result = rank(scores, chunk_ids, k, strategy)
            timings[strategy].append(time.perf_counter_ns() - started)
            if result != expected:
                raise AssertionError(f"{strategy} partition diverged from exact top-k")

    baseline = summarize(timings["negated"])
    candidate = summarize(timings["ascending"])
    return {
        "scores": count,
        "k": k,
        "repeats": repeats,
        "negated_partition": baseline,
        "ascending_partition": candidate,
        "p50_speedup": round(baseline["p50_ms"] / candidate["p50_ms"], 4)
        if candidate["p50_ms"] > 0
        else None,
        "random_exact_order_parity": True,
        "tie_heavy_exact_order_parity": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", default="1000,10000,100000")
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    counts = tuple(int(value) for value in args.counts.split(","))
    if not counts or any(value <= 0 for value in counts) or args.repeats <= 0 or args.k <= 0:
        parser.error("counts, repeats, and k must be positive")
    report = {
        "benchmark": "numpy-negated-vs-ascending-argpartition",
        "synthetic": True,
        "seed": args.seed,
        "results": [run_case(count, args.repeats, args.k, args.seed) for count in counts],
        "limitations": [
            "Scores and chunk IDs are synthetic; this isolates partition and deterministic ordering.",
            "The report does not measure cosine-score computation or SQLite row materialization.",
            "Timing is observational and is not used as a flaky CI pass/fail threshold.",
        ],
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
