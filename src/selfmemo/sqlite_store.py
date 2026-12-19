"""Transactional local document store and lexical retriever using SQLite FTS5."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Sequence

from .models import Chunk, Document, SearchResult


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

    def upsert_document(self, document: Document, chunks: Sequence[Chunk]) -> None:
        """Replace a document and all its chunks atomically."""
        with self._connection:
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

    def get_document(self, document_id: str) -> Document | None:
        row = self._connection.execute(
            "SELECT id, text, metadata_json FROM documents WHERE id = ?", (document_id,)
        ).fetchone()
        if row is None:
            return None
        return Document(row["id"], row["text"], json.loads(row["metadata_json"]))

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
        # Quote each token so user text is treated as FTS input, not query syntax.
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
                document_id=row["document_id"],
                chunk_id=row["chunk_id"],
                text=row["text"],
                score=float(-row["rank"]),
                metadata=json.loads(row["metadata_json"]),
                source="sqlite-fts5",
            )
            for row in rows
        ]

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> "SQLiteStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
