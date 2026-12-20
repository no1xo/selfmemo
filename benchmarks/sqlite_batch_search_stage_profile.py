#!/usr/bin/env python3
"""Profile the stages of exact SQLite/NumPy batch retrieval.

Research-only: production code and defaults are not modified.
"""
from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np

from selfmemo import EmbeddingSpace, SQLiteVectorStore, VectorRecord
from selfmemo.models import SearchResult


def measure(fn, repeats: int) -> dict[str, float]:
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    ordered = sorted(samples)
    return {
        "p50_ms": round(statistics.median(samples) * 1000, 4),
        "p95_ms": round(ordered[min(len(ordered) - 1, int((len(ordered) - 1) * .95))] * 1000, 4),
        "mean_ms": round(statistics.mean(samples) * 1000, 4),
    }


def make_records(matrix: np.ndarray, space: EmbeddingSpace):
    for start in range(0, len(matrix), 500):
        yield [
            VectorRecord(
                document_id=f"doc-{i:08d}",
                chunk_id=f"chunk-{i:08d}",
                space=space,
                values=tuple(float(v) for v in matrix[i]),
                metadata={"ordinal": i, "tags": ["synthetic", "profile"]},
                text=f"synthetic retrieval payload {i}",
            )
            for i in range(start, min(start + 500, len(matrix)))
        ]


def profile_case(count: int, dimensions: int, query_count: int, repeats: int, seed: int, k: int):
    rng = np.random.default_rng(seed + count)
    vectors = rng.standard_normal((count, dimensions), dtype=np.float64)
    query_matrix = rng.standard_normal((query_count, dimensions), dtype=np.float64)
    query_tuples = [tuple(float(v) for v in q) for q in query_matrix]
    space = EmbeddingSpace("benchmark", f"sqlite-stage-{count}", "1", dimensions)
    key = (space.provider, space.model, space.version, space.dimensions)

    with tempfile.TemporaryDirectory() as directory:
        database = Path(directory) / "profile.sqlite"
        with SQLiteVectorStore(database) as writer:
            for batch in make_records(vectors, space):
                writer.upsert_vectors(batch)

        store = SQLiteVectorStore(database, numpy_cache_max_bytes=512 * 1024 * 1024)
        try:
            # Warm the immutable cache and establish the exact public API reference.
            expected = store.search_vectors_batch(query_tuples, space=space, limit=k)
            cache = store._numpy_cache[key]
            data_version = int(store._connection.execute("PRAGMA data_version").fetchone()[0])
            matrix_cache, norms, chunk_ids = cache[1], cache[2], cache[3]
            block = min(query_count, 32)
            qblock = query_matrix[:block]
            selected_ids: list[str] = []
            selected_scores: list[tuple[str, float]] = []

            def snapshot_probe():
                store._connection.execute("BEGIN")
                try:
                    before = int(store._connection.execute("PRAGMA data_version").fetchone()[0])
                    store._connection.execute(
                        "SELECT 1 FROM vectors WHERE provider=? AND model=? AND version=? AND dimensions=? LIMIT 1",
                        key,
                    ).fetchone()
                    after = int(store._connection.execute("PRAGMA data_version").fetchone()[0])
                    assert before == after
                finally:
                    store._connection.rollback()

            def cache_lookup():
                current_version = int(store._connection.execute("PRAGMA data_version").fetchone()[0])
                entry = store._numpy_cache.get(key)
                assert entry is not None and entry[0] == current_version == data_version

            score_holder = {}

            def score_matrix():
                qnorms = np.linalg.norm(qblock, axis=1)
                score_holder["scores"] = (matrix_cache @ qblock.T) / (norms[:, None] * qnorms[None, :])

            def rank_topk():
                scores = score_holder["scores"]
                chosen = []
                for query_index in range(len(qblock)):
                    column = scores[:, query_index]
                    take = min(k, len(column))
                    if take == len(column):
                        candidates = np.arange(len(column))
                    else:
                        partial = np.argpartition(column, len(column) - take)[-take:]
                        cutoff = float(np.min(column[partial]))
                        candidates = np.flatnonzero(column >= cutoff)
                    ordered = candidates[np.lexsort((chunk_ids[candidates], -column[candidates]))][:take]
                    chosen.append([(str(chunk_ids[i]), float(column[i])) for i in ordered])
                score_holder["selected"] = chosen

            def hydration_sql():
                union = list(dict.fromkeys(
                    chunk_id for row in score_holder["selected"] for chunk_id, _ in row
                ))
                rows_by_id = {}
                for offset in range(0, len(union), 900):
                    ids = union[offset:offset + 900]
                    marks = ",".join("?" for _ in ids)
                    rows = store._connection.execute(
                        f"""SELECT document_id, chunk_id, metadata_json, text FROM vectors
                            WHERE provider=? AND model=? AND version=? AND dimensions=?
                              AND chunk_id IN ({marks})""",
                        (*key, *ids),
                    )
                    rows_by_id.update((row["chunk_id"], row) for row in rows)
                score_holder["rows"] = rows_by_id

            def payload_decode():
                rows_by_id = score_holder["rows"]
                decoded = [
                    SearchResult(
                        document_id=rows_by_id[chunk_id]["document_id"],
                        chunk_id=chunk_id,
                        text=rows_by_id[chunk_id]["text"],
                        score=score,
                        metadata=json.loads(rows_by_id[chunk_id]["metadata_json"]),
                        source="sqlite-vector",
                    )
                    for row in score_holder["selected"]
                    for chunk_id, score in row
                    if chunk_id in rows_by_id
                ]
                score_holder["decoded"] = decoded

            def scoring_and_ranking():
                score_matrix()
                rank_topk()

            def hydration_and_decode():
                hydration_sql()
                payload_decode()

            stages = {
                "snapshot_probe": measure(snapshot_probe, repeats),
                "cache_lookup": measure(cache_lookup, repeats),
                "matrix_multiply_and_cosine": measure(score_matrix, repeats),
                "topk_partition_ties_and_order": measure(rank_topk, repeats),
                "selected_row_sql_fetch": measure(hydration_sql, repeats),
                "metadata_decode_and_result_objects": measure(payload_decode, repeats),
                "scoring_plus_ranking": measure(scoring_and_ranking, repeats),
                "hydration_plus_decode": measure(hydration_and_decode, repeats),
                "public_batch_api_end_to_end": measure(
                    lambda: store.search_vectors_batch(query_tuples, space=space, limit=k),
                    repeats,
                ),
            }

            # Independently reconstructed top-k must match the public API exactly.
            score_matrix()
            rank_topk()
            reconstructed = score_holder["selected"]
            parity = all(
                [chunk_id for chunk_id, _ in reconstructed[i]]
                == [item.chunk_id for item in expected[i][:block]]
                and all(abs(score - item.score) <= 1e-12
                        for (_, score), item in zip(reconstructed[i], expected[i][:block]))
                for i in range(block)
            )
            assert parity

            return {
                "vectors": count,
                "dimensions": dimensions,
                "queries": query_count,
                "query_block_size": block,
                "k": k,
                "cache_array_bytes": int(matrix_cache.nbytes + norms.nbytes + chunk_ids.nbytes),
                "hydrated_unique_rows_per_block": len({
                    item.chunk_id for row in expected[:block] for item in row
                }),
                "stage_timings": stages,
                "reconstructed_top_k_exact": parity,
                "public_api_result_count": sum(len(row) for row in expected),
            }
        finally:
            store.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", default="1000,5000,10000")
    parser.add_argument("--dimensions", type=int, default=384)
    parser.add_argument("--queries", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=151)
    args = parser.parse_args()
    counts = [int(value) for value in args.counts.split(",")]
    if (not counts or any(value <= 0 for value in counts)
            or min(args.dimensions, args.queries, args.repeats, args.k) <= 0
            or len(set(counts)) != len(counts)
            or max(counts) * args.dimensions > 10_000_000
            or args.queries * args.dimensions > 1_000_000):
        parser.error("counts, dimensions, queries, repeats and k must be positive and within safety bounds")

    report = {
        "benchmark": "sqlite-batch-search-stage-profile",
        "synthetic": True,
        "seed": args.seed,
        "methodology": [
            "Warm-cache measurements isolate snapshot probe, cache lookup, scoring, top-k, SQL hydration and payload decoding.",
            "Stage timings are independently sampled and are not expected to sum exactly to end-to-end latency.",
            "Public API end-to-end timing includes snapshot handling, block iteration, ranking, SQL and object construction.",
            "SQLite statement timings exclude database creation and vector ingestion.",
        ],
        "results": [
            profile_case(count, args.dimensions, args.queries, args.repeats, args.seed, args.k)
            for count in counts
        ],
        "limitations": [
            "Synthetic Gaussian vectors and metadata; production distributions, payload sizes and storage devices differ.",
            "Private implementation details are instrumented for diagnosis; no production code or defaults are changed.",
            "Cache lookup and snapshot probe timings are micro-stage measurements, not full lock-contention measurements.",
        ],
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
