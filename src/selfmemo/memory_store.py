"""SQLite-backed persistent memory records and full-text retrieval."""
from __future__ import annotations
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence
from .models import MemoryRecord

def _utc_iso(value: str | None = None) -> str:
    parsed = datetime.now(timezone.utc) if value is None else datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None: raise ValueError("timestamps must include a timezone")
    return parsed.astimezone(timezone.utc).isoformat()

class SQLiteMemoryStore:
    """Local memory repository. SQLite is authoritative; FTS5 provides lexical recall."""
    def __init__(self, database: str | Path = ":memory:") -> None:
        self.database = str(database)
        if self.database != ":memory:":
            Path(self.database).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(self.database)
        self._connection.row_factory = sqlite3.Row
        self._initialize()

    def _initialize(self) -> None:
        with self._connection:
            self._connection.execute("""
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    memory_type TEXT NOT NULL CHECK(memory_type IN ('episodic','semantic','procedural')),
                    metadata_json TEXT NOT NULL,
                    importance REAL NOT NULL CHECK(importance >= 0 AND importance <= 1),
                    confidence REAL NOT NULL CHECK(confidence >= 0 AND confidence <= 1),
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    last_accessed_at TEXT,
                    access_count INTEGER NOT NULL CHECK(access_count >= 0),
                    expires_at TEXT
                )
            """)
            self._connection.execute("""
                CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts
                USING fts5(memory_id UNINDEXED, content, memory_type UNINDEXED, tokenize='unicode61')
            """)
            self._connection.execute("CREATE INDEX IF NOT EXISTS idx_memories_type ON memories(memory_type)")
            self._connection.execute("CREATE INDEX IF NOT EXISTS idx_memories_expiry ON memories(expires_at)")

    @staticmethod
    def _from_row(row: sqlite3.Row) -> MemoryRecord:
        return MemoryRecord(
            id=row["id"], content=row["content"], memory_type=row["memory_type"],
            metadata=json.loads(row["metadata_json"]), importance=row["importance"],
            confidence=row["confidence"], created_at=row["created_at"],
            updated_at=row["updated_at"], last_accessed_at=row["last_accessed_at"],
            access_count=row["access_count"], expires_at=row["expires_at"],
        )

    def upsert_memory(self, memory: MemoryRecord) -> None:
        with self._connection:
            self._connection.execute("""
                INSERT INTO memories(id, content, memory_type, metadata_json, importance,
                    confidence, created_at, updated_at, last_accessed_at, access_count, expires_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET content=excluded.content,
                    memory_type=excluded.memory_type, metadata_json=excluded.metadata_json,
                    importance=excluded.importance, confidence=excluded.confidence,
                    updated_at=excluded.updated_at, last_accessed_at=excluded.last_accessed_at,
                    access_count=excluded.access_count, expires_at=excluded.expires_at
            """, (memory.id, memory.content, memory.memory_type, json.dumps(memory.metadata, ensure_ascii=False),
                  memory.importance, memory.confidence, memory.created_at, memory.updated_at,
                  memory.last_accessed_at, memory.access_count, memory.expires_at))
            self._connection.execute("DELETE FROM memories_fts WHERE memory_id=?", (memory.id,))
            self._connection.execute("INSERT INTO memories_fts(memory_id, content, memory_type) VALUES (?, ?, ?)",
                                     (memory.id, memory.content, memory.memory_type))

    def get_memory(self, memory_id: str) -> MemoryRecord | None:
        row = self._connection.execute("SELECT * FROM memories WHERE id=?", (memory_id,)).fetchone()
        return None if row is None else self._from_row(row)

    def search_memories(self, query: str, *, memory_type: str | None = None,
                        limit: int = 5, now: str | None = None) -> list[tuple[MemoryRecord, float]]:
        if limit <= 0: raise ValueError("limit must be positive")
        terms = [term for term in query.split() if term]
        if not terms: return []
        match = " AND ".join('"' + term.replace('"', '""') + '"' for term in terms)
        current = _utc_iso(now)
        sql = """
            SELECT m.*, bm25(memories_fts) AS rank
            FROM memories_fts f JOIN memories m ON m.id=f.memory_id
            WHERE memories_fts MATCH ? AND (m.expires_at IS NULL OR m.expires_at > ?)
        """
        params: list[object] = [match, current]
        if memory_type is not None:
            sql += " AND m.memory_type=?"
            params.append(memory_type)
        sql += " ORDER BY rank ASC, m.importance DESC, m.id ASC LIMIT ?"
        params.append(limit)
        rows = self._connection.execute(sql, params).fetchall()
        return [(self._from_row(row), max(0.0, -float(row["rank"]))) for row in rows]

    def touch_memory(self, memory_id: str, *, accessed_at: str | None = None) -> MemoryRecord | None:
        timestamp = _utc_iso(accessed_at)
        with self._connection:
            cursor = self._connection.execute("""
                UPDATE memories SET access_count=access_count+1, last_accessed_at=?
                WHERE id=? AND (expires_at IS NULL OR expires_at > ?)
            """, (timestamp, memory_id, timestamp))
        return self.get_memory(memory_id) if cursor.rowcount else None

    def delete_memory(self, memory_id: str) -> bool:
        with self._connection:
            self._connection.execute("DELETE FROM memories_fts WHERE memory_id=?", (memory_id,))
            cursor = self._connection.execute("DELETE FROM memories WHERE id=?", (memory_id,))
            return cursor.rowcount > 0

    def purge_expired(self, *, now: str | None = None) -> int:
        timestamp = _utc_iso(now)
        with self._connection:
            self._connection.execute("""
                DELETE FROM memories_fts WHERE memory_id IN
                (SELECT id FROM memories WHERE expires_at IS NOT NULL AND expires_at <= ?)
            """, (timestamp,))
            cursor = self._connection.execute(
                "DELETE FROM memories WHERE expires_at IS NOT NULL AND expires_at <= ?", (timestamp,))
            return cursor.rowcount

    def close(self) -> None: self._connection.close()
    def __enter__(self) -> "SQLiteMemoryStore": return self
    def __exit__(self, *_: object) -> None: self.close()
