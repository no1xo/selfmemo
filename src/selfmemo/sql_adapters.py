"""Optional DB-API SQL storage adapters for PostgreSQL, MySQL, and MariaDB.

The adapter deliberately uses portable SQL and LIKE-based lexical retrieval.
SQLite/FTS5 remains the local-first reference implementation. Remote stores
can be registered independently; callers own credentials and TLS configuration.
"""
from __future__ import annotations

import json
import math
from threading import RLock
from typing import Any, Sequence

from .models import Chunk, Document, SearchResult


class DBAPIStorageProvider:
    """Synchronous DB-API 2.0 document store for PostgreSQL/MySQL-compatible servers.

    A single connection is serialized with a re-entrant lock. This is safe for
    shared use but intentionally not a connection pool. Use one provider
    instance per database endpoint; use a pool outside this adapter when needed.
    """

    _DIALECTS = frozenset({"postgresql", "mysql", "mariadb"})

    def __init__(self, connection: Any, *, dialect: str, close_connection: bool = True) -> None:
        if dialect not in self._DIALECTS:
            raise ValueError("dialect must be postgresql, mysql, or mariadb")
        if connection is None or not callable(getattr(connection, "cursor", None)):
            raise TypeError("connection must implement the DB-API cursor interface")
        if type(close_connection) is not bool:
            raise TypeError("close_connection must be a boolean")
        self._connection = connection
        self.dialect = dialect
        self._close_connection = close_connection
        self._lock = RLock()
        self._closed = False
        self._initialize()

    @classmethod
    def connect_postgresql(cls, *, host: str, database: str, user: str,
                           password: str, port: int = 5432,
                           timeout_seconds: float = 10.0,
                           connect_kwargs: dict[str, Any] | None = None) -> "DBAPIStorageProvider":
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)) or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be finite and positive")
        try:
            import pg8000.dbapi
        except ImportError as exc:
            raise ImportError("PostgreSQL support requires the optional 'sql-postgresql' extra (pg8000)") from exc
        kwargs = dict(connect_kwargs or {})
        forbidden = {"host", "database", "user", "password", "port", "timeout"} & kwargs.keys()
        if forbidden:
            raise ValueError(f"connect_kwargs cannot override managed options: {', '.join(sorted(forbidden))}")
        connection = pg8000.dbapi.connect(host=host, database=database, user=user,
                                          password=password, port=port,
                                          timeout=float(timeout_seconds), **kwargs)
        return cls(connection) if cls is not DBAPIStorageProvider else cls(connection, dialect="postgresql")

    @classmethod
    def connect_mysql(cls, *, host: str, database: str, user: str,
                      password: str, port: int = 3306,
                      timeout_seconds: float = 10.0,
                      connect_kwargs: dict[str, Any] | None = None,
                      dialect: str = "mysql") -> "DBAPIStorageProvider":
        if dialect not in {"mysql", "mariadb"}:
            raise ValueError("dialect must be mysql or mariadb")
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)) or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be finite and positive")
        try:
            import pymysql
        except ImportError as exc:
            raise ImportError("MySQL/MariaDB support requires the optional 'sql-mysql' extra (PyMySQL)") from exc
        kwargs = dict(connect_kwargs or {})
        forbidden = {"host", "database", "user", "password", "port", "connect_timeout"} & kwargs.keys()
        if forbidden:
            raise ValueError(f"connect_kwargs cannot override managed options: {', '.join(sorted(forbidden))}")
        connection = pymysql.connect(host=host, database=database, user=user,
                                     password=password, port=port,
                                     connect_timeout=max(1, int(timeout_seconds)),
                                     read_timeout=max(1, int(timeout_seconds)),
                                     write_timeout=max(1, int(timeout_seconds)),
                                     autocommit=False, **kwargs)
        return cls(connection) if cls is not DBAPIStorageProvider else cls(connection, dialect=dialect)

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("SQL storage provider is closed")

    def _execute(self, sql: str, params: tuple[Any, ...] = ()) -> tuple[list[dict[str, Any]], int]:
        cursor = self._connection.cursor()
        try:
            cursor.execute(sql, params)
            description = cursor.description
            rows = []
            if description:
                names = [column[0] for column in description]
                rows = [dict(zip(names, row)) for row in cursor.fetchall()]
            return rows, int(getattr(cursor, "rowcount", -1))
        finally:
            cursor.close()

    def _initialize(self) -> None:
        if self.dialect == "postgresql":
            docs = "id VARCHAR(255) PRIMARY KEY, text TEXT NOT NULL, metadata_json TEXT NOT NULL"
            chunks = ("id VARCHAR(255) PRIMARY KEY, document_id VARCHAR(255) NOT NULL, "
                      "text TEXT NOT NULL, ordinal INTEGER NOT NULL, metadata_json TEXT NOT NULL")
        else:
            docs = "id VARCHAR(255) PRIMARY KEY, text LONGTEXT NOT NULL, metadata_json LONGTEXT NOT NULL"
            chunks = ("id VARCHAR(255) PRIMARY KEY, document_id VARCHAR(255) NOT NULL, "
                      "text LONGTEXT NOT NULL, ordinal INTEGER NOT NULL, metadata_json LONGTEXT NOT NULL")
        with self._lock:
            self._ensure_open()
            try:
                self._execute(f"CREATE TABLE IF NOT EXISTS selfmemo_documents ({docs})")
                self._execute(f"CREATE TABLE IF NOT EXISTS selfmemo_chunks ({chunks})")
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise

    def _upsert_document_sql(self) -> str:
        if self.dialect == "postgresql":
            return ("INSERT INTO selfmemo_documents(id, text, metadata_json) VALUES (%s, %s, %s) "
                    "ON CONFLICT(id) DO UPDATE SET text=EXCLUDED.text, metadata_json=EXCLUDED.metadata_json")
        return ("INSERT INTO selfmemo_documents(id, text, metadata_json) VALUES (%s, %s, %s) "
                "ON DUPLICATE KEY UPDATE text=VALUES(text), metadata_json=VALUES(metadata_json)")

    def upsert_document(self, document: Document, chunks: Sequence[Chunk]) -> None:
        if not isinstance(document, Document):
            raise TypeError("document must be a Document")
        prepared = []
        for chunk in chunks:
            if not isinstance(chunk, Chunk) or chunk.document_id != document.id:
                raise ValueError("all chunks must be Chunk instances belonging to the document")
            prepared.append(chunk)
        with self._lock:
            self._ensure_open()
            try:
                self._execute(self._upsert_document_sql(), (
                    document.id, document.text, json.dumps(document.metadata, ensure_ascii=False)))
                self._execute("DELETE FROM selfmemo_chunks WHERE document_id=%s", (document.id,))
                for chunk in prepared:
                    self._execute(
                        "INSERT INTO selfmemo_chunks(id, document_id, text, ordinal, metadata_json) "
                        "VALUES (%s, %s, %s, %s, %s)",
                        (chunk.id, chunk.document_id, chunk.text, chunk.ordinal,
                         json.dumps(chunk.metadata, ensure_ascii=False)))
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise

    def get_document(self, document_id: str) -> Document | None:
        with self._lock:
            self._ensure_open()
            rows, _ = self._execute(
                "SELECT id, text, metadata_json FROM selfmemo_documents WHERE id=%s", (document_id,))
            if not rows:
                return None
            row = rows[0]
            return Document(row["id"], row["text"], json.loads(row["metadata_json"]))

    def delete_document(self, document_id: str) -> bool:
        with self._lock:
            self._ensure_open()
            try:
                self._execute("DELETE FROM selfmemo_chunks WHERE document_id=%s", (document_id,))
                _, count = self._execute("DELETE FROM selfmemo_documents WHERE id=%s", (document_id,))
                self._connection.commit()
                return count > 0
            except Exception:
                self._connection.rollback()
                raise

    def search(self, query: str, *, limit: int = 5) -> list[SearchResult]:
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        terms = [term for term in query.split() if term]
        if not terms:
            return []
        clauses = " AND ".join("LOWER(text) LIKE LOWER(%s) ESCAPE '!' " for _ in terms)
        patterns = tuple("%" + term.replace("!", "!!").replace("%", "!%").replace("_", "!_") + "%" for term in terms)
        score_terms = " + ".join(
            "CASE WHEN LOWER(text) LIKE LOWER(%s) ESCAPE '!' THEN 1 ELSE 0 END"
            for _ in terms
        )
        sql = ("SELECT id AS chunk_id, document_id, text, metadata_json, "
               f"({score_terms}) AS match_score FROM selfmemo_chunks "
               f"WHERE {clauses} ORDER BY match_score DESC, document_id, ordinal, id LIMIT %s")
        with self._lock:
            self._ensure_open()
            rows, _ = self._execute(sql, (*patterns, *patterns, limit))
        results = []
        for row in rows:
            results.append(SearchResult(
                document_id=row["document_id"], chunk_id=row["chunk_id"],
                text=row["text"], score=float(row["match_score"]) / len(terms),
                metadata=json.loads(row["metadata_json"]), source=f"{self.dialect}-like"))
        return results

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._close_connection:
                self._connection.close()

    def __enter__(self) -> "DBAPIStorageProvider":
        self._ensure_open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class PostgreSQLStore(DBAPIStorageProvider):
    """PostgreSQL StorageProvider using the optional pure-Python pg8000 driver."""

    def __init__(self, connection: Any, *, close_connection: bool = True) -> None:
        super().__init__(connection, dialect="postgresql", close_connection=close_connection)


class MySQLStore(DBAPIStorageProvider):
    """MySQL StorageProvider using the optional pure-Python PyMySQL driver."""

    def __init__(self, connection: Any, *, close_connection: bool = True) -> None:
        super().__init__(connection, dialect="mysql", close_connection=close_connection)


class MariaDBStore(DBAPIStorageProvider):
    """MariaDB StorageProvider using the MySQL wire protocol and PyMySQL driver."""

    def __init__(self, connection: Any, *, close_connection: bool = True) -> None:
        super().__init__(connection, dialect="mariadb", close_connection=close_connection)
