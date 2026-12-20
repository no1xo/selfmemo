#!/usr/bin/env python3
"""Compare SQLite COUNT(*) and bounded existence probes for embedding-space snapshots."""
from __future__ import annotations

import argparse
import json
import sqlite3
import statistics
import time


COUNT_SQL = """
    SELECT COUNT(*) FROM vectors
    WHERE provider=? AND model=? AND version=? AND dimensions=?
"""
EXISTS_SQL = """
    SELECT 1 FROM vectors
    WHERE provider=? AND model=? AND version=? AND dimensions=?
    LIMIT 1
"""
SPACE = ("benchmark", "snapshot-probe", "1", 384)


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


def run_case(count: int, repeats: int) -> dict[str, object]:
    connection = sqlite3.connect(":memory:")
    try:
        connection.executescript(
            """
            CREATE TABLE vectors (
                document_id TEXT NOT NULL,
                chunk_id TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                version TEXT NOT NULL,
                dimensions INTEGER NOT NULL,
                vector_json TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                text TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (chunk_id, provider, model, version, dimensions)
            );
            CREATE INDEX idx_vectors_space
            ON vectors(provider, model, version, dimensions);
            """
        )
        started = time.perf_counter()
        with connection:
            connection.executemany(
                """
                INSERT INTO vectors(
                    document_id, chunk_id, provider, model, version,
                    dimensions, vector_json, metadata_json, text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    (
                        f"doc-{index:08d}",
                        f"chunk-{index:08d}",
                        *SPACE,
                        "[]",
                        "{}",
                        "",
                    )
                    for index in range(count)
                ),
            )
        build_seconds = time.perf_counter() - started

        empty_space = ("benchmark", "empty-space", "1", 384)
        count_value = int(connection.execute(COUNT_SQL, SPACE).fetchone()[0])
        exists_value = connection.execute(EXISTS_SQL, SPACE).fetchone() is not None
        empty_count = int(connection.execute(COUNT_SQL, empty_space).fetchone()[0])
        empty_exists = connection.execute(EXISTS_SQL, empty_space).fetchone() is not None
        if count_value != count or exists_value != (count > 0):
            raise AssertionError("COUNT and existence probe disagree for populated space")
        if empty_count != 0 or empty_exists:
            raise AssertionError("COUNT and existence probe disagree for empty space")

        count_plan = " | ".join(
            str(row[3]) for row in connection.execute("EXPLAIN QUERY PLAN " + COUNT_SQL, SPACE)
        )
        exists_plan = " | ".join(
            str(row[3]) for row in connection.execute("EXPLAIN QUERY PLAN " + EXISTS_SQL, SPACE)
        )
        if "idx_vectors_space" not in count_plan or "idx_vectors_space" not in exists_plan:
            raise AssertionError("both probes must use the embedding-space index")

        for _ in range(10):
            connection.execute(COUNT_SQL, SPACE).fetchone()
            connection.execute(EXISTS_SQL, SPACE).fetchone()

        count_samples: list[int] = []
        exists_samples: list[int] = []
        for _ in range(repeats):
            probe_started = time.perf_counter_ns()
            observed_count = int(connection.execute(COUNT_SQL, SPACE).fetchone()[0])
            count_samples.append(time.perf_counter_ns() - probe_started)

            probe_started = time.perf_counter_ns()
            observed_exists = connection.execute(EXISTS_SQL, SPACE).fetchone() is not None
            exists_samples.append(time.perf_counter_ns() - probe_started)

            if observed_count != count or observed_exists is not True:
                raise AssertionError("probe result changed during benchmark")

        count_summary = summarize(count_samples)
        exists_summary = summarize(exists_samples)
        return {
            "rows": count,
            "repeats": repeats,
            "build_seconds": round(build_seconds, 4),
            "count_probe": count_summary,
            "bounded_exists_probe": exists_summary,
            "p50_speedup": round(count_summary["p50_ms"] / exists_summary["p50_ms"], 4)
            if exists_summary["p50_ms"] > 0
            else None,
            "count_query_plan": count_plan,
            "exists_query_plan": exists_plan,
            "empty_space_parity": True,
            "populated_space_parity": True,
        }
    finally:
        connection.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", default="1000,10000,100000")
    parser.add_argument("--repeats", type=int, default=200)
    args = parser.parse_args()
    counts = tuple(int(value) for value in args.counts.split(","))
    if not counts or any(value <= 0 for value in counts) or args.repeats <= 0:
        parser.error("counts and repeats must be positive")
    report = {
        "benchmark": "sqlite-count-vs-bounded-existence-probe",
        "synthetic": True,
        "index": "idx_vectors_space",
        "results": [run_case(count, args.repeats) for count in counts],
        "limitations": [
            "Synthetic rows model the embedding-space index, not production page-cache state.",
            "Timing is observational and is not used as a flaky CI pass/fail threshold.",
            "The benchmark measures the snapshot probe only, not end-to-end vector search.",
        ],
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
