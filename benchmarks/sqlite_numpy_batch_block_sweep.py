#!/usr/bin/env python3
"""Sweep the SQLite NumPy batch query block size without changing production defaults.

Synthetic, research-only benchmark. The private block constant is changed only inside
this process and restored before exit; the public search API is exercised throughout.
"""
from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np

import selfmemo.vector_store as vector_store_module
from selfmemo import EmbeddingSpace, SQLiteVectorStore, VectorRecord


def percentile_ms(samples: list[float], fraction: float) -> float:
    ordered = sorted(samples)
    return round(ordered[min(len(ordered) - 1, int((len(ordered) - 1) * fraction))] * 1000, 4)


def make_records(matrix: np.ndarray, space: EmbeddingSpace):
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


def run_case(count: int, dimensions: int, query_count: int, blocks: list[int],
             repeats: int, seed: int, limit: int) -> dict[str, object]:
    rng = np.random.default_rng(seed + count + dimensions)
    vectors = rng.standard_normal((count, dimensions), dtype=np.float64)
    queries = [
        tuple(float(value) for value in query)
        for query in rng.standard_normal((query_count, dimensions), dtype=np.float64)
    ]
    space = EmbeddingSpace("benchmark", f"sqlite-block-sweep-{count}", "1", dimensions)

    with tempfile.TemporaryDirectory() as directory:
        database = Path(directory) / "vectors.sqlite"
        with SQLiteVectorStore(database) as writer:
            for batch in make_records(vectors, space):
                writer.upsert_vectors(batch)

        store = SQLiteVectorStore(database, numpy_cache_max_bytes=512 * 1024 * 1024)
        original_block = vector_store_module._NUMPY_BATCH_QUERY_BLOCK_SIZE
        try:
            # Build one warm immutable cache before comparing block sizes.
            store.search_vectors(queries[0], space=space, limit=limit)
            baseline = store.search_vectors_batch(queries, space=space, limit=limit)
            measurements = []
            for block in blocks:
                vector_store_module._NUMPY_BATCH_QUERY_BLOCK_SIZE = block
                actual = store.search_vectors_batch(queries, space=space, limit=limit)
                exact = len(actual) == len(baseline) and all(
                    [item.chunk_id for item in left] == [item.chunk_id for item in right]
                    and all(abs(a.score - b.score) <= 1e-12
                            for a, b in zip(left, right))
                    for left, right in zip(actual, baseline)
                )
                if not exact:
                    raise AssertionError(f"block size {block} changed exact results")

                samples = []
                for _ in range(repeats):
                    started = time.perf_counter()
                    store.search_vectors_batch(queries, space=space, limit=limit)
                    samples.append(time.perf_counter() - started)

                measurements.append({
                    "query_block_size": block,
                    "p50_ms": percentile_ms(samples, .50),
                    "p95_ms": percentile_ms(samples, .95),
                    "p99_ms": percentile_ms(samples, .99),
                    "score_matrix_bytes_upper_bound": count * min(query_count, block) * 8,
                    "score_matrix_mib_upper_bound": round(
                        count * min(query_count, block) * 8 / (1024 * 1024), 4
                    ),
                    "exact_top_k_matches": len(actual),
                    "exact_top_k_total": query_count,
                    "exact_parity": exact,
                })
            return {
                "vectors": count,
                "dimensions": dimensions,
                "queries": query_count,
                "k": limit,
                "measurements": measurements,
            }
        finally:
            vector_store_module._NUMPY_BATCH_QUERY_BLOCK_SIZE = original_block
            store.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", default="1000,5000,10000")
    parser.add_argument("--dimensions", type=int, default=384)
    parser.add_argument("--queries", type=int, default=64)
    parser.add_argument("--blocks", default="8,16,32,64")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=150)
    args = parser.parse_args()
    counts = [int(value) for value in args.counts.split(",")]
    blocks = [int(value) for value in args.blocks.split(",")]
    if (not counts or not blocks or any(value <= 0 for value in counts + blocks)
            or min(args.dimensions, args.queries, args.repeats, args.k) <= 0
            or len(set(counts)) != len(counts) or len(set(blocks)) != len(blocks)):
        parser.error("counts, blocks, dimensions, queries, repeats and k must be positive and unique")
    if max(counts) * args.dimensions > 10_000_000:
        parser.error("counts * dimensions exceeds the 10,000,000 element safety bound")
    if args.queries * args.dimensions > 1_000_000:
        parser.error("queries * dimensions exceeds the 1,000,000 element safety bound")

    report = {
        "benchmark": "sqlite-numpy-batch-query-block-sweep",
        "synthetic": True,
        "seed": args.seed,
        "production_default_block_size": 32,
        "blocks": blocks,
        "results": [
            run_case(count, args.dimensions, args.queries, blocks,
                     args.repeats, args.seed, args.k)
            for count in counts
        ],
        "limitations": [
            "Synthetic Gaussian vectors; production query distributions and hardware may differ.",
            "The reported score-matrix bound counts float64 matrix elements only, not BLAS workspace or process RSS.",
            "The benchmark changes a private module constant only in-process; no production default or API is changed.",
            "All block sizes are checked against exact top-k IDs and cosine scores.",
        ],
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
