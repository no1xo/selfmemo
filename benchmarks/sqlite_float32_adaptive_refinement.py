#!/usr/bin/env python3
"""End-to-end SQLite evaluation of float32 screening with SQLite float64 refinement.

Research-only: production SQLiteVectorStore remains unchanged. The error interval
is conditional on IEEE-754 round-to-nearest, normal-range float32 operations,
and the documented gamma_n reduction model.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np

from selfmemo import EmbeddingSpace, SQLiteVectorStore, VectorRecord
from selfmemo.models import SearchResult

_U32 = float(np.finfo(np.float32).eps) / 2.0


def percentile(samples: list[float], fraction: float) -> float:
    values = sorted(samples)
    return round(values[min(len(values) - 1, int((len(values) - 1) * fraction))] * 1000, 4)


def summary(samples: list[float]) -> dict[str, float]:
    return {
        "p50_ms": percentile(samples, .50),
        "p95_ms": percentile(samples, .95),
        "p99_ms": percentile(samples, .99),
        "mean_ms": round(statistics.mean(samples) * 1000, 4),
    }


def gamma_n(operations: int) -> float:
    value = operations * _U32
    if value >= 1:
        raise ValueError("dimension exceeds the float32 error model")
    return value / (1.0 - value)


class SQLiteAdaptiveSearch:
    """Benchmark-only float32 cache; exact candidate vectors are read from SQLite."""

    def __init__(self, store: SQLiteVectorStore, space: EmbeddingSpace, *, strategy: str = "baseline"):
        if strategy not in {"baseline", "batched-vectorized"}:
            raise ValueError("strategy must be 'baseline' or 'batched-vectorized'")
        self.strategy = strategy
        self.store = store
        self.space = space
        self.key = (space.provider, space.model, space.version, space.dimensions)
        self.cache = None
        self.data_version = None
        self.cache_build_ms = 0.0
        self.last_candidate_count = 0
        self.last_hydrated_count = 0
        self.last_candidate_fetch_queries = 0
        self.last_hydration_queries = 0

    def _build_cache(self):
        started = time.perf_counter()
        rows = self.store._connection.execute(
            """SELECT chunk_id, vector_json FROM vectors
               WHERE provider=? AND model=? AND version=? AND dimensions=?
               ORDER BY chunk_id""", self.key
        )
        ids, vectors64 = [], []
        for row in rows:
            ids.append(row["chunk_id"])
            vectors64.append(json.loads(row["vector_json"]))
        if not vectors64:
            self.cache = None
            self.cache_build_ms = (time.perf_counter() - started) * 1000
            return
        matrix64 = np.asarray(vectors64, dtype=np.float64)
        matrix32 = matrix64.astype(np.float32)
        norms64 = np.linalg.norm(matrix64, axis=1)
        norms32 = np.linalg.norm(matrix32, axis=1)
        row_error = np.linalg.norm(matrix32.astype(np.float64) - matrix64, axis=1)
        self.cache = {
            "ids": ids,
            "matrix32": matrix32,
            "norms32": norms32,
            "norms64": norms64,
            "row_error": row_error,
            "array_bytes": int(matrix32.nbytes + norms32.nbytes + norms64.nbytes + row_error.nbytes),
        }
        self.cache_build_ms = (time.perf_counter() - started) * 1000

    def search(self, query: tuple[float, ...], limit: int):
        connection = self.store._connection
        connection.execute("BEGIN")
        try:
            before = int(connection.execute("PRAGMA data_version").fetchone()[0])
            connection.execute(
                """SELECT 1 FROM vectors
                   WHERE provider=? AND model=? AND version=? AND dimensions=? LIMIT 1""",
                self.key,
            ).fetchone()
            after = int(connection.execute("PRAGMA data_version").fetchone()[0])
            if before != after:
                raise RuntimeError("SQLite data_version changed while establishing snapshot")
            if self.data_version != after:
                self._build_cache()
                self.data_version = after
            if self.cache is None:
                connection.rollback()
                return [], 0
            cache = self.cache
            matrix32, norms32 = cache["matrix32"], cache["norms32"]
            query64 = np.asarray(query, dtype=np.float64)
            query32 = query64.astype(np.float32)
            qnorm64 = float(np.linalg.norm(query64))
            qnorm32 = float(np.linalg.norm(query32))
            approx = (matrix32 @ query32) / (norms32 * qnorm32)

            query_error = float(np.linalg.norm(query32.astype(np.float64) - query64))
            query_relative = query_error / qnorm64
            row_relative = np.divide(
                cache["row_error"], cache["norms64"],
                out=np.full_like(cache["row_error"], np.inf),
                where=cache["norms64"] > 0,
            )
            rounding = 8.0 * gamma_n(self.space.dimensions + 2) + 16.0 * _U32
            bounds = np.nextafter(2.0 * row_relative + 2.0 * query_relative + rounding, np.inf)
            lower, upper = approx - bounds, approx + bounds
            take = min(limit, len(approx))
            kth_lower = float(np.partition(lower, len(lower) - take)[len(lower) - take])
            candidates = np.flatnonzero(upper >= kth_lower)
            ids = cache["ids"]

            candidate_ids = [ids[int(i)] for i in candidates]
            qnorm = float(np.linalg.norm(query64))
            self.last_candidate_fetch_queries = 0
            self.last_hydration_queries = 0

            if self.strategy == "batched-vectorized":
                # One bounded SQL read carries exact vectors and final result payloads.
                # Reconstruct matrix order explicitly: SQLite does not guarantee IN ordering.
                candidate_rows = {}
                for offset in range(0, len(candidate_ids), 900):
                    batch = candidate_ids[offset:offset + 900]
                    marks = ",".join("?" for _ in batch)
                    rows = connection.execute(
                        f"""SELECT document_id, chunk_id, vector_json, metadata_json, text
                            FROM vectors
                            WHERE provider=? AND model=? AND version=? AND dimensions=?
                              AND chunk_id IN ({marks})""",
                        (*self.key, *batch),
                    )
                    candidate_rows.update((row["chunk_id"], row) for row in rows)
                    self.last_candidate_fetch_queries += 1
                candidate_matrix = np.asarray(
                    [json.loads(candidate_rows[cid]["vector_json"]) for cid in candidate_ids],
                    dtype=np.float64,
                )
                candidate_norms = np.linalg.norm(candidate_matrix, axis=1)
                scores = (candidate_matrix @ query64) / (candidate_norms * qnorm)
                order = np.lexsort((np.asarray(candidate_ids), -scores))[:take]
                selected_ids = [candidate_ids[int(index)] for index in order]
                selected_scores = {
                    candidate_ids[int(index)]: float(scores[int(index)]) for index in order
                }
                hydrated = candidate_rows
            else:
                # Baseline: candidate vectors, Python per-vector scoring, then a second
                # SQL query for selected metadata/text.
                candidate_vectors = {}
                for offset in range(0, len(candidate_ids), 900):
                    batch = candidate_ids[offset:offset + 900]
                    marks = ",".join("?" for _ in batch)
                    rows = connection.execute(
                        f"""SELECT chunk_id, vector_json FROM vectors
                            WHERE provider=? AND model=? AND version=? AND dimensions=?
                              AND chunk_id IN ({marks})""",
                        (*self.key, *batch),
                    )
                    candidate_vectors.update((r["chunk_id"], json.loads(r["vector_json"])) for r in rows)
                    self.last_candidate_fetch_queries += 1

                ranked = []
                for chunk_id in candidate_ids:
                    vector = np.asarray(candidate_vectors[chunk_id], dtype=np.float64)
                    score = float(np.dot(vector, query64) / (np.linalg.norm(vector) * qnorm))
                    ranked.append((score, chunk_id))
                ranked.sort(key=lambda item: (-item[0], item[1]))
                selected = ranked[:take]
                selected_ids = [item[1] for item in selected]
                selected_scores = {chunk_id: score for score, chunk_id in selected}
                hydrated = {}
                for offset in range(0, len(selected_ids), 900):
                    batch = selected_ids[offset:offset + 900]
                    marks = ",".join("?" for _ in batch)
                    rows = connection.execute(
                        f"""SELECT document_id, chunk_id, metadata_json, text FROM vectors
                            WHERE provider=? AND model=? AND version=? AND dimensions=?
                              AND chunk_id IN ({marks})""",
                        (*self.key, *batch),
                    )
                    hydrated.update((r["chunk_id"], r) for r in rows)
                    self.last_hydration_queries += 1

            results = [
                SearchResult(
                    document_id=hydrated[cid]["document_id"], chunk_id=cid,
                    text=hydrated[cid]["text"], score=selected_scores[cid],
                    metadata=json.loads(hydrated[cid]["metadata_json"]),
                    source="sqlite-vector",
                )
                for cid in selected_ids
            ]
            self.last_candidate_count = len(candidates)
            self.last_hydrated_count = len(results)
            connection.rollback()
            return results, len(candidates)
        except Exception:
            if connection.in_transaction:
                connection.rollback()
            raise


def make_records(matrix: np.ndarray, space: EmbeddingSpace, *, prefix: str = "chunk"):
    for start in range(0, len(matrix), 500):
        yield [
            VectorRecord(
                document_id=f"doc-{i:08d}",
                chunk_id=f"{prefix}-{i:08d}",
                space=space,
                values=tuple(float(v) for v in matrix[i]),
                metadata={"ordinal": i, "kind": "synthetic"},
                text=f"synthetic text {i}",
            )
            for i in range(start, min(start + 500, len(matrix)))
        ]


def run_case(count: int, dimensions: int, queries: int, repeats: int, seed: int):
    rng = np.random.default_rng(seed + count + dimensions)
    matrix = rng.standard_normal((count, dimensions), dtype=np.float64)
    query_vectors = rng.standard_normal((queries, dimensions), dtype=np.float64)
    space = EmbeddingSpace("benchmark", f"sqlite-adaptive-{count}", "1", dimensions)

    with tempfile.TemporaryDirectory() as directory:
        database = Path(directory) / "vectors.sqlite"
        with SQLiteVectorStore(database) as writer:
            for batch in make_records(matrix, space):
                writer.upsert_vectors(batch)

        exact = SQLiteVectorStore(database, numpy_cache_max_bytes=512 * 1024 * 1024)
        adaptive_store = SQLiteVectorStore(database)
        adaptive = SQLiteAdaptiveSearch(adaptive_store, space, strategy="baseline")
        optimized_store = SQLiteVectorStore(database)
        optimized = SQLiteAdaptiveSearch(optimized_store, space, strategy="batched-vectorized")
        try:
            # Cold query includes each strategy's actual cache construction.
            first_query = tuple(float(v) for v in query_vectors[0])
            cold_start = time.perf_counter()
            exact_first = exact.search_vectors(first_query, space=space, limit=10)
            exact_cold_ms = (time.perf_counter() - cold_start) * 1000
            cold_start = time.perf_counter()
            adaptive_first, first_candidates = adaptive.search(first_query, 10)
            adaptive_cold_ms = (time.perf_counter() - cold_start) * 1000
            cold_start = time.perf_counter()
            optimized_first, optimized_first_candidates = optimized.search(first_query, 10)
            optimized_cold_ms = (time.perf_counter() - cold_start) * 1000
            expected_ids = [x.chunk_id for x in exact_first]
            assert [x.chunk_id for x in adaptive_first] == expected_ids
            assert [x.chunk_id for x in optimized_first] == expected_ids

            exact_samples, adaptive_samples, optimized_samples, candidate_counts = [], [], [], []
            baseline_candidate_queries, optimized_candidate_queries = [], []
            baseline_hydration_queries, optimized_hydration_queries = [], []
            parity = 0
            for query_values in query_vectors:
                query = tuple(float(v) for v in query_values)
                expected = exact.search_vectors(query, space=space, limit=10)
                actual, candidates = adaptive.search(query, 10)
                optimized_actual, optimized_candidates = optimized.search(query, 10)
                expected_ids = [x.chunk_id for x in expected]
                assert [x.chunk_id for x in actual] == expected_ids
                assert [x.chunk_id for x in optimized_actual] == expected_ids
                assert all(abs(a.score - b.score) <= 1e-12 for a, b in zip(actual, expected))
                assert all(abs(a.score - b.score) <= 1e-12 for a, b in zip(optimized_actual, expected))
                parity += 1
                candidate_counts.append(candidates)
                baseline_candidate_queries.append(adaptive.last_candidate_fetch_queries)
                optimized_candidate_queries.append(optimized.last_candidate_fetch_queries)
                baseline_hydration_queries.append(adaptive.last_hydration_queries)
                optimized_hydration_queries.append(optimized.last_hydration_queries)
                for _ in range(repeats):
                    started = time.perf_counter()
                    exact.search_vectors(query, space=space, limit=10)
                    exact_samples.append(time.perf_counter() - started)
                    started = time.perf_counter()
                    adaptive.search(query, 10)
                    adaptive_samples.append(time.perf_counter() - started)
                    started = time.perf_counter()
                    optimized.search(query, 10)
                    optimized_samples.append(time.perf_counter() - started)

            # External writer commit must invalidate the experimental cache and preserve parity.
            extra = VectorRecord(
                "external-doc", "external-new", space,
                tuple(float(v) for v in query_vectors[-1]),
                metadata={"external": True}, text="external write",
            )
            with SQLiteVectorStore(database) as writer:
                writer.upsert_vectors([extra])
            external_started = time.perf_counter()
            external_actual, external_candidates = adaptive.search(first_query, 10)
            external_rebuild_ms = (time.perf_counter() - external_started) * 1000
            external_optimized_started = time.perf_counter()
            external_optimized_actual, external_optimized_candidates = optimized.search(first_query, 10)
            external_optimized_rebuild_ms = (time.perf_counter() - external_optimized_started) * 1000
            external_expected = exact.search_vectors(first_query, space=space, limit=10)
            external_expected_ids = [x.chunk_id for x in external_expected]
            external_parity = [x.chunk_id for x in external_actual] == external_expected_ids
            external_optimized_parity = [x.chunk_id for x in external_optimized_actual] == external_expected_ids

            cache = adaptive.cache
            optimized_cache = optimized.cache
            exact_cache_bytes = exact._numpy_cache_bytes
            return {
                "vectors": count, "dimensions": dimensions, "queries": queries, "k": 10,
                "exact_numpy_cache_cold_query_ms": round(exact_cold_ms, 4),
                "adaptive_sqlite_cold_query_ms": round(adaptive_cold_ms, 4),
                "optimized_batched_vectorized_cold_query_ms": round(optimized_cold_ms, 4),
                "exact_numpy_cache_warm": summary(exact_samples),
                "adaptive_sqlite_end_to_end": summary(adaptive_samples),
                "optimized_batched_vectorized_end_to_end": summary(optimized_samples),
                "baseline_vs_optimized_speedup_p50": round(percentile(adaptive_samples, .50) / max(percentile(optimized_samples, .50), 1e-9), 4),
                "exact_cache_vs_optimized_speedup_p50": round(percentile(exact_samples, .50) / max(percentile(optimized_samples, .50), 1e-9), 4),
                "adaptive_candidate_count_p50": int(np.median(candidate_counts)),
                "adaptive_candidate_count_max": max(candidate_counts),
                "adaptive_candidate_fraction_p50": round(float(np.median(candidate_counts)) / count, 6),
                "adaptive_cache_array_bytes": cache["array_bytes"] if cache else 0,
                "exact_numpy_cache_array_bytes": exact_cache_bytes,
                "exact_top_k_matches": parity,
                "exact_top_k_total": queries,
                "external_write_invalidation_parity": external_parity,
                "optimized_external_write_invalidation_parity": external_optimized_parity,
                "external_write_rebuild_ms": round(external_rebuild_ms, 4),
                "optimized_external_write_rebuild_ms": round(external_optimized_rebuild_ms, 4),
                "external_write_candidate_count": external_candidates,
                "optimized_external_write_candidate_count": external_optimized_candidates,
                "baseline_candidate_fetch_queries_p50": int(np.median(baseline_candidate_queries)),
                "optimized_candidate_fetch_queries_p50": int(np.median(optimized_candidate_queries)),
                "baseline_hydration_queries_p50": int(np.median(baseline_hydration_queries)),
                "optimized_hydration_queries_p50": int(np.median(optimized_hydration_queries)),
                "optimized_candidate_rows_reused_for_hydration": True,
                "metadata_hydration_rows_per_query": 10,
                "vector_json_refinement_rows_p50": int(np.median(candidate_counts)),
                "all_queries_exact": parity == queries and external_parity and external_optimized_parity,
            }
        finally:
            exact.close()
            adaptive_store.close()
            optimized_store.close()


def adversarial_sqlite(dimensions: int, seed: int) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    query = np.zeros(dimensions, dtype=np.float64)
    query[0] = 1.0
    values = 0.5 + np.arange(128, dtype=np.float64) * 1e-9
    values[1] = values[0]  # exact tie exercises chunk_id ascending as a secondary key
    matrix = np.zeros((128, dimensions), dtype=np.float64)
    matrix[:, 0] = values
    matrix[:, 1] = np.sqrt(1.0 - values * values)
    space = EmbeddingSpace("benchmark", "sqlite-adaptive-near-tie", "1", dimensions)
    with tempfile.TemporaryDirectory() as directory:
        database = Path(directory) / "near-tie.sqlite"
        with SQLiteVectorStore(database) as writer:
            for batch in make_records(matrix, space, prefix="near"):
                writer.upsert_vectors(batch)
        exact = SQLiteVectorStore(database, numpy_cache_max_bytes=16 * 1024 * 1024)
        adaptive_store = SQLiteVectorStore(database)
        adaptive = SQLiteAdaptiveSearch(adaptive_store, space, strategy="baseline")
        optimized_store = SQLiteVectorStore(database)
        optimized = SQLiteAdaptiveSearch(optimized_store, space, strategy="batched-vectorized")
        try:
            expected = exact.search_vectors(tuple(query), space=space, limit=10)
            actual, candidates = adaptive.search(tuple(query), 10)
            optimized_actual, optimized_candidates = optimized.search(tuple(query), 10)
            expected_ids = [x.chunk_id for x in expected]
            assert [x.chunk_id for x in actual] == expected_ids
            assert [x.chunk_id for x in optimized_actual] == expected_ids
            return {
                "exact_top_k_match": True,
                "optimized_exact_top_k_match": True,
                "candidate_count": candidates,
                "optimized_candidate_count": optimized_candidates,
                "candidate_total": len(matrix),
                "exact_duplicate_tie_order": expected_ids[:2] == ["near-00000000", "near-00000001"],
                "all_near_ties_refined_as_needed": candidates >= 10,
            }
        finally:
            exact.close()
            adaptive_store.close()
            optimized_store.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", default="1000,5000,10000")
    parser.add_argument("--dimensions", type=int, default=384)
    parser.add_argument("--queries", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=145)
    args = parser.parse_args()
    counts = [int(v) for v in args.counts.split(",")]
    if not counts or any(v <= 0 for v in counts) or min(args.dimensions, args.queries, args.repeats) <= 0:
        parser.error("counts, dimensions, queries and repeats must be positive")
    report = {
        "benchmark": "sqlite-float32-adaptive-refinement-e2e",
        "synthetic": True,
        "seed": args.seed,
        "error_model": "2*row_relative_quantization + 2*query_relative_quantization + 8*gamma_(d+2) + 16*u32",
        "results": [run_case(n, args.dimensions, args.queries, args.repeats, args.seed) for n in counts],
        "adversarial_near_tie": adversarial_sqlite(args.dimensions, args.seed),
        "limitations": [
            "Synthetic Gaussian and constructed near-tie corpora; production embedding distributions may differ.",
            "Float32 error intervals are conditional on IEEE-754 round-to-nearest, normal-range operations, and the stated NumPy/BLAS gamma_n model.",
            "Benchmark-only implementation; production SQLiteVectorStore is unchanged.",
            "Cache array bytes exclude Python object overhead, SQLite page cache, and process RSS.",
            "Warm baseline timings include SQLite snapshot checks, candidate vector JSON reads, Python per-vector float64 scoring, and a second metadata/text hydration query; optimized timings include one batched candidate-row read, vectorized float64 scoring, and candidate-row reuse for hydration.",
            "The optimized strategy remains benchmark-only; synthetic exactness and latency results do not establish production suitability.",
        ],
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
