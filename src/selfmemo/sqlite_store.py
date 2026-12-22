"""Transactional local document store, lexical retrieval, and durable vector-sync outbox."""
from __future__ import annotations

import json
import math
import sqlite3
from uuid import uuid4
from pathlib import Path
from typing import Sequence

from .models import Chunk, Document, EmbeddingSpace, SearchResult


class SQLiteStore:
    def __init__(self, database: str | Path = ":memory:") -> None:
        self.database = str(database)
        if self.database != ":memory:":
            Path(self.database).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(self.database)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA foreign_keys = ON")
        self._initialize()

    def _initialize(self) -> None:
        with self._connection:
            self._connection.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    text TEXT NOT NULL,
                    metadata_json TEXT NOT NULL
                )
            """)
            self._connection.execute("""
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    text TEXT NOT NULL,
                    ordinal INTEGER NOT NULL,
                    metadata_json TEXT NOT NULL
                )
            """)
            self._connection.execute("""
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts
                USING fts5(chunk_id UNINDEXED, document_id UNINDEXED, text, tokenize='unicode61')
            """)
            self._connection.execute("""
                CREATE TABLE IF NOT EXISTS vector_sync_outbox (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    version TEXT NOT NULL,
                    dimensions INTEGER NOT NULL,
                    operation TEXT NOT NULL CHECK(operation IN ('upsert', 'delete')),
                    payload_json TEXT NOT NULL,
                    revision INTEGER NOT NULL DEFAULT 1,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT,
                    claim_owner TEXT,
                    claim_until REAL,
                    claim_token INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(document_id, provider, model, version, dimensions)
                )
            """)
            columns = {row["name"] for row in self._connection.execute(
                "PRAGMA table_info(vector_sync_outbox)"
            ).fetchall()}
            for name, declaration in (
                ("claim_owner", "TEXT"),
                ("claim_until", "REAL"),
                ("claim_token", "INTEGER NOT NULL DEFAULT 0"),
            ):
                if name not in columns:
                    self._connection.execute(
                        f"ALTER TABLE vector_sync_outbox ADD COLUMN {name} {declaration}"
                    )
            self._connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_vector_sync_outbox_pending
                ON vector_sync_outbox(updated_at, id)
            """)
            self._connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_vector_sync_outbox_claim
                ON vector_sync_outbox(claim_owner, claim_until, updated_at, id)
            """)
            self._connection.execute("""
                CREATE TABLE IF NOT EXISTS active_embedding_space (
                    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
                    provider TEXT NOT NULL, model TEXT NOT NULL,
                    version TEXT NOT NULL, dimensions INTEGER NOT NULL
                )
            """)

    def _write_document(self, document: Document, chunks: Sequence[Chunk]) -> None:
        self._connection.execute(
            "INSERT INTO documents(id, text, metadata_json) VALUES (?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET text=excluded.text, metadata_json=excluded.metadata_json",
            (document.id, document.text, json.dumps(document.metadata, ensure_ascii=False)),
        )
        self._connection.execute("DELETE FROM chunks_fts WHERE document_id = ?", (document.id,))
        self._connection.execute("DELETE FROM chunks WHERE document_id = ?", (document.id,))
        for chunk in chunks:
            self._connection.execute(
                "INSERT INTO chunks(id, document_id, text, ordinal, metadata_json) VALUES (?, ?, ?, ?, ?)",
                (chunk.id, chunk.document_id, chunk.text, chunk.ordinal,
                 json.dumps(chunk.metadata, ensure_ascii=False)),
            )
            self._connection.execute(
                "INSERT INTO chunks_fts(chunk_id, document_id, text) VALUES (?, ?, ?)",
                (chunk.id, chunk.document_id, chunk.text),
            )

    def upsert_document(self, document: Document, chunks: Sequence[Chunk]) -> None:
        """Replace a document and all its chunks atomically."""
        with self._connection:
            self._write_document(document, chunks)

    def _enqueue_vector_sync(
        self, operation: str, document_id: str, space: EmbeddingSpace,
        payload: dict[str, object],
    ) -> tuple[int, int]:
        if operation not in {"upsert", "delete"}:
            raise ValueError("outbox operation must be 'upsert' or 'delete'")
        encoded = json.dumps(payload, ensure_ascii=False)
        self._connection.execute("""
            INSERT INTO vector_sync_outbox(
                document_id, provider, model, version, dimensions, operation, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(document_id, provider, model, version, dimensions) DO UPDATE SET
                operation=excluded.operation,
                payload_json=excluded.payload_json,
                revision=vector_sync_outbox.revision + 1,
                attempts=0,
                last_error=NULL,
                claim_owner=NULL,
                claim_until=NULL,
                updated_at=CURRENT_TIMESTAMP
        """, (document_id, space.provider, space.model, space.version,
              space.dimensions, operation, encoded))
        row = self._connection.execute("""
            SELECT id, revision FROM vector_sync_outbox
            WHERE document_id=? AND provider=? AND model=? AND version=? AND dimensions=?
        """, (document_id, space.provider, space.model, space.version, space.dimensions)).fetchone()
        return int(row["id"]), int(row["revision"])

    def upsert_document_with_outbox(
        self, document: Document, chunks: Sequence[Chunk], space: EmbeddingSpace
    ) -> tuple[int, int]:
        """Commit local content and its vector-sync intent in one SQLite transaction."""
        payload = {"chunks": [
            {"id": chunk.id, "document_id": chunk.document_id, "text": chunk.text,
             "ordinal": chunk.ordinal, "metadata": chunk.metadata}
            for chunk in chunks
        ]}
        with self._connection:
            self._write_document(document, chunks)
            return self._enqueue_vector_sync("upsert", document.id, space, payload)

    def delete_document_with_outbox(
        self, document_id: str, space: EmbeddingSpace
    ) -> tuple[bool, int, int]:
        """Commit local deletion and its vector tombstone atomically."""
        with self._connection:
            self._connection.execute("DELETE FROM chunks_fts WHERE document_id = ?", (document_id,))
            cursor = self._connection.execute("DELETE FROM documents WHERE id = ?", (document_id,))
            item_id, revision = self._enqueue_vector_sync("delete", document_id, space, {})
            return cursor.rowcount > 0, item_id, revision

    def pending_vector_sync(self, *, limit: int = 100, space: EmbeddingSpace | None = None) -> list[dict[str, object]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        sql = """
            SELECT id, document_id, provider, model, version, dimensions,
                   operation, payload_json, revision, attempts, last_error
            FROM vector_sync_outbox
        """
        parameters: tuple[object, ...] = ()
        if space is not None:
            sql += " WHERE provider=? AND model=? AND version=? AND dimensions=?"
            parameters = (space.provider, space.model, space.version, space.dimensions)
        sql += " ORDER BY updated_at, id LIMIT ?"
        rows = self._connection.execute(sql, (*parameters, limit)).fetchall()
        return [{
            "id": int(row["id"]), "document_id": row["document_id"],
            "space": EmbeddingSpace(row["provider"], row["model"], row["version"], row["dimensions"]),
            "operation": row["operation"], "payload": json.loads(row["payload_json"]),
            "revision": int(row["revision"]), "attempts": int(row["attempts"]),
            "last_error": row["last_error"],
        } for row in rows]

    def claim_vector_sync(
        self, *, worker_id: str, limit: int = 100, lease_seconds: float = 300.0,
        space: EmbeddingSpace | None = None,
    ) -> list[dict[str, object]]:
        """Atomically claim eligible outbox rows using SQLite's database clock.

        The monotonically increasing claim_token fences acknowledgements from
        workers whose leases have been replaced. It cannot fence side effects
        inside a vector backend that does not support conditional writes.
        """
        if not isinstance(worker_id, str) or not worker_id.strip() or len(worker_id) > 255:
            raise ValueError("worker_id must be a non-empty string of at most 255 characters")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        try:
            lease_duration = float(lease_seconds)
        except (OverflowError, TypeError, ValueError):
            lease_duration = math.inf
        if (isinstance(lease_seconds, bool) or not isinstance(lease_seconds, (int, float))
                or not math.isfinite(lease_duration) or lease_duration <= 0):
            raise ValueError("lease_seconds must be a positive finite number")

        # A unique owner per claim call lets long-lived workers claim
        # multiple batches without receiving earlier active rows again.
        claim_owner = f"{worker_id[:220]}:{uuid4().hex}"
        where = "(claim_owner IS NULL OR claim_until <= julianday('now'))"
        parameters: list[object] = [claim_owner, lease_duration]
        if space is not None:
            where += " AND provider=? AND model=? AND version=? AND dimensions=?"
            parameters.extend((space.provider, space.model, space.version, space.dimensions))
        parameters.append(limit)
        with self._connection:
            self._connection.execute(f"""
                UPDATE vector_sync_outbox
                SET claim_owner=?,
                    claim_until=julianday('now') + (? / 86400.0),
                    claim_token=claim_token + 1
                WHERE id IN (
                    SELECT id FROM vector_sync_outbox
                    WHERE {where}
                    ORDER BY updated_at, id
                    LIMIT ?
                )
            """, tuple(parameters))
            rows = self._connection.execute("""
                SELECT id, document_id, provider, model, version, dimensions,
                       operation, payload_json, revision, attempts, last_error, claim_token
                FROM vector_sync_outbox
                WHERE claim_owner=? AND claim_until > julianday('now')
                ORDER BY updated_at, id
                LIMIT ?
            """, (claim_owner, limit)).fetchall()
            return [{
                "id": int(row["id"]), "document_id": row["document_id"],
                "space": EmbeddingSpace(row["provider"], row["model"], row["version"], row["dimensions"]),
                "operation": row["operation"], "payload": json.loads(row["payload_json"]),
                "revision": int(row["revision"]), "attempts": int(row["attempts"]),
                "last_error": row["last_error"], "claim_token": int(row["claim_token"]),
                "claim_owner": claim_owner,
            } for row in rows]

    def renew_vector_sync_claim(
        self, item_id: int, revision: int, *, worker_id: str,
        fencing_token: int, lease_seconds: float = 300.0,
    ) -> bool:
        if not isinstance(worker_id, str) or not worker_id.strip() or len(worker_id) > 255:
            raise ValueError("worker_id must be a non-empty string of at most 255 characters")
        try:
            lease_duration = float(lease_seconds)
        except (OverflowError, TypeError, ValueError):
            lease_duration = math.inf
        if (isinstance(lease_seconds, bool) or not isinstance(lease_seconds, (int, float))
                or not math.isfinite(lease_duration) or lease_duration <= 0):
            raise ValueError("lease_seconds must be a positive finite number")
        with self._connection:
            cursor = self._connection.execute("""
                UPDATE vector_sync_outbox
                SET claim_until=julianday('now') + (? / 86400.0)
                WHERE id=? AND revision=? AND claim_owner=? AND claim_token=?
                  AND claim_until > julianday('now')
            """, (lease_duration, item_id, revision, worker_id, fencing_token))
            return cursor.rowcount == 1

    def release_claimed_vector_sync(
        self, item_id: int, revision: int, *, worker_id: str, fencing_token: int,
    ) -> bool:
        """Release an unprocessed claim without increasing its retry count."""
        with self._connection:
            cursor = self._connection.execute("""
                UPDATE vector_sync_outbox
                SET claim_owner=NULL, claim_until=NULL
                WHERE id=? AND revision=? AND claim_owner=? AND claim_token=?
                  AND claim_until > julianday('now')
            """, (item_id, revision, worker_id, fencing_token))
            return cursor.rowcount == 1

    def complete_claimed_vector_sync(
        self, item_id: int, revision: int, *, worker_id: str, fencing_token: int,
    ) -> bool:
        with self._connection:
            cursor = self._connection.execute("""
                DELETE FROM vector_sync_outbox
                WHERE id=? AND revision=? AND claim_owner=? AND claim_token=?
                  AND claim_until > julianday('now')
            """, (item_id, revision, worker_id, fencing_token))
            return cursor.rowcount == 1

    def fail_claimed_vector_sync(
        self, item_id: int, revision: int, error: str, *,
        worker_id: str, fencing_token: int,
    ) -> bool:
        with self._connection:
            cursor = self._connection.execute("""
                UPDATE vector_sync_outbox
                SET attempts=attempts+1, last_error=?, updated_at=CURRENT_TIMESTAMP,
                    claim_owner=NULL, claim_until=NULL
                WHERE id=? AND revision=? AND claim_owner=? AND claim_token=?
                  AND claim_until > julianday('now')
            """, (str(error), item_id, revision, worker_id, fencing_token))
            return cursor.rowcount == 1

    def complete_vector_sync(self, item_id: int, revision: int) -> bool:
        """Acknowledge only the exact outbox revision that was processed."""
        with self._connection:
            cursor = self._connection.execute(
                "DELETE FROM vector_sync_outbox WHERE id=? AND revision=?", (item_id, revision)
            )
            return cursor.rowcount == 1

    def fail_vector_sync(self, item_id: int, revision: int, error: str) -> bool:
        with self._connection:
            cursor = self._connection.execute("""
                UPDATE vector_sync_outbox
                SET attempts=attempts+1, last_error=?, updated_at=CURRENT_TIMESTAMP
                WHERE id=? AND revision=?
            """, (str(error), item_id, revision))
            return cursor.rowcount == 1

    def vector_sync_status(self) -> dict[str, int]:
        row = self._connection.execute("""
            SELECT COUNT(*) AS pending, COALESCE(SUM(attempts), 0) AS attempts
            FROM vector_sync_outbox
        """).fetchone()
        return {"pending": int(row["pending"]), "attempts": int(row["attempts"])}

    def list_document_chunks(self) -> list[Chunk]:
        """Return the authoritative local chunk inventory in deterministic order."""
        rows = self._connection.execute("""
            SELECT id, document_id, text, ordinal, metadata_json
            FROM chunks ORDER BY document_id, ordinal, id
        """).fetchall()
        return [Chunk(row["id"], row["document_id"], row["text"], int(row["ordinal"]),
                      json.loads(row["metadata_json"])) for row in rows]

    def get_active_embedding_space(self) -> EmbeddingSpace | None:
        row = self._connection.execute("""
            SELECT provider, model, version, dimensions
            FROM active_embedding_space WHERE singleton=1
        """).fetchone()
        if row is None:
            return None
        return EmbeddingSpace(row["provider"], row["model"], row["version"],
                              int(row["dimensions"]))

    def set_active_embedding_space(self, space: EmbeddingSpace) -> None:
        if not isinstance(space, EmbeddingSpace):
            raise TypeError("space must be an EmbeddingSpace")
        with self._connection:
            self._connection.execute("""
                INSERT INTO active_embedding_space(singleton, provider, model, version, dimensions)
                VALUES (1, ?, ?, ?, ?)
                ON CONFLICT(singleton) DO UPDATE SET
                    provider=excluded.provider, model=excluded.model,
                    version=excluded.version, dimensions=excluded.dimensions
            """, (space.provider, space.model, space.version, space.dimensions))

    def get_document(self, document_id: str) -> Document | None:
        row = self._connection.execute(
            "SELECT id, text, metadata_json FROM documents WHERE id = ?", (document_id,)
        ).fetchone()
        if row is None:
            return None
        return Document(row["id"], row["text"], json.loads(row["metadata_json"]))

    def list_documents(self, *, limit: int = 100) -> list[dict[str, object]]:
        """Return bounded document summaries for local operator interfaces."""
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 500:
            raise ValueError("limit must be an integer between 1 and 500")
        rows = self._connection.execute("""
            SELECT d.id, d.text, d.metadata_json,
                   (SELECT COUNT(*) FROM chunks c WHERE c.document_id=d.id) AS chunk_count
            FROM documents d
            ORDER BY rowid DESC
            LIMIT ?
        """, (limit,)).fetchall()
        return [{
            "id": row["id"],
            "character_count": len(row["text"]),
            "chunk_count": int(row["chunk_count"]),
            "metadata": json.loads(row["metadata_json"]),
        } for row in rows]

    def delete_document(self, document_id: str) -> bool:
        with self._connection:
            self._connection.execute("DELETE FROM chunks_fts WHERE document_id = ?", (document_id,))
            cursor = self._connection.execute("DELETE FROM documents WHERE id = ?", (document_id,))
            return cursor.rowcount > 0

    def search(self, query: str, *, limit: int = 5) -> list[SearchResult]:
        if limit <= 0:
            raise ValueError("limit must be positive")
        terms = [term for term in query.split() if term]
        if not terms:
            return []
        match_expression = " AND ".join('"' + term.replace('"', '""') + '"' for term in terms)
        rows = self._connection.execute("""
            SELECT f.chunk_id, f.document_id, f.text,
                   bm25(chunks_fts) AS rank, c.metadata_json
            FROM chunks_fts AS f
            JOIN chunks AS c ON c.id = f.chunk_id
            WHERE chunks_fts MATCH ?
            ORDER BY rank
            LIMIT ?
        """, (match_expression, limit)).fetchall()
        return [
            SearchResult(
                document_id=row["document_id"], chunk_id=row["chunk_id"],
                text=row["text"], score=float(-row["rank"]),
                metadata=json.loads(row["metadata_json"]), source="sqlite-fts5",
            )
            for row in rows
        ]

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> "SQLiteStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
