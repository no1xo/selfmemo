"""Dependency-free SQLite vector persistence and cosine-similarity retrieval."""
from __future__ import annotations
import heapq
import json
import math
import sqlite3
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Sequence
from .models import EmbeddingSpace, SearchResult, VectorRecord

def _validated_vector(values: Sequence[float], dimensions: int) -> tuple[float, ...]:
    vector = tuple(float(value) for value in values)
    if len(vector) != dimensions: raise ValueError("vector length does not match embedding space dimensions")
    if not all(math.isfinite(value) for value in vector): raise ValueError("vector values must be finite numbers")
    if not any(value != 0.0 for value in vector): raise ValueError("zero vectors cannot be searched or indexed")
    return vector

def _cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0.0 or right_norm == 0.0: raise ValueError("cosine similarity is undefined for zero vectors")
    return dot / (left_norm * right_norm)

class SQLiteVectorStore:
    """Local reference VectorStore; vectors are isolated by full embedding-space identity."""
    def __init__(self, database: str | Path = ":memory:", *, numpy_cache_max_bytes: int = 0) -> None:
        if isinstance(numpy_cache_max_bytes, bool) or not isinstance(numpy_cache_max_bytes, int) or numpy_cache_max_bytes < 0:
            raise ValueError("numpy_cache_max_bytes must be a non-negative integer")
        self.database = str(database)
        self.numpy_cache_max_bytes = numpy_cache_max_bytes
        self._cache_lock = threading.RLock()
        self._numpy_cache = OrderedDict()
        self._numpy_cache_bytes = 0
        if self.database != ":memory:":
            Path(self.database).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(self.database)
        self._connection.row_factory = sqlite3.Row
        self._initialize()

    def _initialize(self) -> None:
        with self._connection:
            self._connection.execute("""
                CREATE TABLE IF NOT EXISTS vectors (
                    document_id TEXT NOT NULL, chunk_id TEXT NOT NULL,
                    provider TEXT NOT NULL, model TEXT NOT NULL, version TEXT NOT NULL,
                    dimensions INTEGER NOT NULL, vector_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL, text TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY (chunk_id, provider, model, version, dimensions)
                )
            """)
            self._connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_vectors_space
                ON vectors(provider, model, version, dimensions)
            """)
            self._connection.execute("CREATE INDEX IF NOT EXISTS idx_vectors_document ON vectors(document_id)")

    def upsert_vectors(self, records: Sequence[VectorRecord]) -> None:
        prepared = []
        namespaces = set()
        for record in records:
            values = _validated_vector(record.values, record.space.dimensions)
            namespaces.add((record.document_id, record.space.provider, record.space.model,
                            record.space.version, record.space.dimensions))
            prepared.append((record.document_id, record.chunk_id, record.space.provider,
                record.space.model, record.space.version, record.space.dimensions,
                json.dumps(values), json.dumps(record.metadata, ensure_ascii=False), record.text))
        with self._cache_lock, self._connection:
            for document_id, provider, model, version, dimensions in namespaces:
                self._connection.execute("""
                    DELETE FROM vectors WHERE document_id=? AND provider=? AND model=?
                    AND version=? AND dimensions=?
                """, (document_id, provider, model, version, dimensions))
            self._connection.executemany("""
                INSERT INTO vectors(document_id, chunk_id, provider, model, version,
                                    dimensions, vector_json, metadata_json, text)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, prepared)
            if prepared:
                self._clear_numpy_cache()

    def list_vectors(self, *, space: EmbeddingSpace) -> list[dict[str, object]]:
        """Inspect raw vector rows in one embedding space without decoding JSON payloads."""
        rows = self._connection.execute("""
            SELECT document_id, chunk_id, vector_json, metadata_json, text
            FROM vectors
            WHERE provider=? AND model=? AND version=? AND dimensions=?
            ORDER BY document_id, chunk_id
        """, (space.provider, space.model, space.version, space.dimensions)).fetchall()
        return [{
            "document_id": row["document_id"], "chunk_id": row["chunk_id"],
            "vector_json": row["vector_json"], "metadata_json": row["metadata_json"],
            "text": row["text"],
        } for row in rows]

    def _clear_numpy_cache(self) -> None:
        self._numpy_cache.clear()
        self._numpy_cache_bytes = 0

    def _load_numpy_cache(self, space: EmbeddingSpace, data_version: int):
        """Build a bounded immutable exact-search snapshot for one embedding space."""
        import numpy as np

        key = (space.provider, space.model, space.version, space.dimensions)
        cached = self._numpy_cache.get(key)
        if cached is not None and cached[0] == data_version:
            self._numpy_cache.move_to_end(key)
            return cached[1], cached[2], cached[3]

        count, max_id_length = self._connection.execute("""
            SELECT COUNT(*), COALESCE(MAX(LENGTH(chunk_id)), 0) FROM vectors
            WHERE provider=? AND model=? AND version=? AND dimensions=?
        """, key).fetchone()
        if count == 0:
            return None
        estimated_bytes = (
            int(count) * space.dimensions * 8
            + int(count) * 8
            + int(count) * int(max_id_length) * 4
        )
        if estimated_bytes > self.numpy_cache_max_bytes:
            return None

        matrix = np.empty((count, space.dimensions), dtype=np.float64)
        chunk_ids = np.empty((count,), dtype=f"<U{max(1, int(max_id_length))}")
        rows = self._connection.execute("""
            SELECT chunk_id, vector_json FROM vectors
            WHERE provider=? AND model=? AND version=? AND dimensions=?
        """, key)
        for index, row in enumerate(rows):
            matrix[index, :] = json.loads(row["vector_json"])
            chunk_ids[index] = row["chunk_id"]
        norms = np.linalg.norm(matrix, axis=1)
        actual_bytes = int(matrix.nbytes + norms.nbytes + chunk_ids.nbytes)
        if actual_bytes > self.numpy_cache_max_bytes:
            return None

        while self._numpy_cache and self._numpy_cache_bytes + actual_bytes > self.numpy_cache_max_bytes:
            _, evicted = self._numpy_cache.popitem(last=False)
            self._numpy_cache_bytes -= evicted[4]
        self._numpy_cache[key] = (data_version, matrix, norms, chunk_ids, actual_bytes)
        self._numpy_cache_bytes += actual_bytes
        return matrix, norms, chunk_ids

    def _search_numpy_snapshot(self, query: tuple[float, ...], *, space: EmbeddingSpace,
                               limit: int) -> list[SearchResult] | None:
        """Run an exact NumPy search inside a consistent SQLite read snapshot."""
        import numpy as np

        key = (space.provider, space.model, space.version, space.dimensions)
        for _ in range(3):
            self._connection.execute("BEGIN")
            try:
                before = int(self._connection.execute("PRAGMA data_version").fetchone()[0])
                # A bounded existence probe establishes the SQLite read snapshot
                # without scanning every matching index entry as COUNT(*) does.
                self._connection.execute("""
                    SELECT 1 FROM vectors
                    WHERE provider=? AND model=? AND version=? AND dimensions=?
                    LIMIT 1
                """, key).fetchone()
                after = int(self._connection.execute("PRAGMA data_version").fetchone()[0])
                if before != after:
                    self._connection.rollback()
                    continue
                if any(entry[0] != after for entry in self._numpy_cache.values()):
                    self._clear_numpy_cache()
                snapshot = self._load_numpy_cache(space, after)
                if snapshot is None:
                    self._connection.rollback()
                    return None
                matrix, norms, chunk_ids = snapshot
                if len(chunk_ids) == 0:
                    self._connection.rollback()
                    return []

                query_array = np.asarray(query, dtype=np.float64)
                scores = (matrix @ query_array) / (norms * np.linalg.norm(query_array))
                take = min(limit, len(scores))
                if take == len(scores):
                    candidates = np.arange(len(scores))
                else:
                    partial = np.argpartition(scores, len(scores) - take)[-take:]
                    cutoff = float(np.min(scores[partial]))
                    candidates = np.flatnonzero(scores >= cutoff)
                ordered = candidates[np.lexsort((chunk_ids[candidates], -scores[candidates]))][:take]
                selected_ids = [str(chunk_ids[index]) for index in ordered]
                selected_scores = {str(chunk_ids[index]): float(scores[index]) for index in ordered}
                rows_by_id = {}
                for offset in range(0, len(selected_ids), 900):
                    batch = selected_ids[offset:offset + 900]
                    placeholders = ",".join("?" for _ in batch)
                    rows = self._connection.execute(f"""
                        SELECT document_id, chunk_id, metadata_json, text FROM vectors
                        WHERE provider=? AND model=? AND version=? AND dimensions=?
                          AND chunk_id IN ({placeholders})
                    """, (*key, *batch))
                    rows_by_id.update((row["chunk_id"], row) for row in rows)
                results = [
                    SearchResult(
                        document_id=rows_by_id[chunk_id]["document_id"],
                        chunk_id=chunk_id,
                        text=rows_by_id[chunk_id]["text"],
                        score=selected_scores[chunk_id],
                        metadata=json.loads(rows_by_id[chunk_id]["metadata_json"]),
                        source="sqlite-vector",
                    )
                    for chunk_id in selected_ids if chunk_id in rows_by_id
                ]
                self._connection.rollback()
                return results
            except Exception:
                if self._connection.in_transaction:
                    self._connection.rollback()
                raise
        raise RuntimeError("could not establish a stable SQLite read snapshot for NumPy search")

    def search_vectors(self, query_vector: Sequence[float], *, space: EmbeddingSpace,
                       limit: int = 5) -> list[SearchResult]:
        if limit <= 0: raise ValueError("limit must be positive")
        query = _validated_vector(query_vector, space.dimensions)
        if self.numpy_cache_max_bytes:
            try:
                with self._cache_lock:
                    cached_results = self._search_numpy_snapshot(query, space=space, limit=limit)
                if cached_results is not None:
                    return cached_results
            except ImportError as exc:
                raise RuntimeError(
                    "NumPy exact cache requires the optional dependency; install selfmemo[vector-numpy]"
                ) from exc
        rows = self._connection.execute("""
            SELECT document_id, chunk_id, vector_json, metadata_json, text FROM vectors
            WHERE provider=? AND model=? AND version=?
              AND dimensions=?
        """, (space.provider, space.model, space.version, space.dimensions))

        # Keep the best k rows while consuming the SQLite cursor. heapq.nsmallest
        # retains O(k) candidates and applies the same deterministic ordering as
        # the former full sort: score descending, then chunk_id ascending.
        def scored_rows():
            for row in rows:
                score = _cosine_similarity(query, json.loads(row["vector_json"]))
                yield score, row

        ranked = heapq.nsmallest(
            limit,
            scored_rows(),
            key=lambda item: (-item[0], item[1]["chunk_id"]),
        )
        return [SearchResult(document_id=row["document_id"], chunk_id=row["chunk_id"],
            text=row["text"], score=score, metadata=json.loads(row["metadata_json"]),
            source="sqlite-vector") for score, row in ranked]

    def delete_document(self, document_id: str, *, space: EmbeddingSpace | None = None) -> int:
        with self._cache_lock, self._connection:
            if space is None:
                cursor = self._connection.execute("DELETE FROM vectors WHERE document_id=?", (document_id,))
            else:
                cursor = self._connection.execute("""
                    DELETE FROM vectors WHERE document_id=? AND provider=? AND model=?
                    AND version=? AND dimensions=?
                """, (document_id, space.provider, space.model, space.version, space.dimensions))
            deleted = cursor.rowcount
            if deleted:
                self._clear_numpy_cache()
            return deleted

    def close(self) -> None:
        with self._cache_lock:
            self._clear_numpy_cache()
            self._connection.close()
    def __enter__(self) -> "SQLiteVectorStore": return self
    def __exit__(self, *_: object) -> None: self.close()
