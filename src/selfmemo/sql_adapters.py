"""Optional DB-API SQL stores with bounded pooling and transactional vector outbox."""
from __future__ import annotations

import hashlib
import json
import math
from contextlib import contextmanager
from threading import RLock
from typing import Any, Iterator, Sequence
from uuid import uuid4

from .models import Chunk, Document, EmbeddingSpace, SearchResult
from .sql_pool import DBAPIConnectionPool


class StaleReplicationTokenError(RuntimeError):
    """Raised when a replica receives an operation from a fenced-out worker."""


class DBAPIStorageProvider:
    """DB-API 2.0 SQL store with optional pooling and durable vector-sync intents.

    PostgreSQL uses pg8000; MySQL and MariaDB use PyMySQL. The direct-connection
    constructor remains available for caller-managed connections. Factory
    constructors create a bounded pool. Reads may retry once after a classified
    transient connection error; writes are never blindly retried after an
    ambiguous commit outcome.
    """

    _DIALECTS = frozenset({"postgresql", "mysql", "mariadb"})

    def __init__(
        self,
        connection: Any = None,
        *,
        dialect: str,
        close_connection: bool = True,
        connection_pool: DBAPIConnectionPool | None = None,
        read_retries: int = 1,
        enable_native_fts: bool = True,
    ) -> None:
        if dialect not in self._DIALECTS:
            raise ValueError("dialect must be postgresql, mysql, or mariadb")
        if (connection is None) == (connection_pool is None):
            raise ValueError("provide exactly one of connection or connection_pool")
        if connection is not None and not callable(getattr(connection, "cursor", None)):
            raise TypeError("connection must implement the DB-API cursor interface")
        if connection_pool is not None and not isinstance(connection_pool, DBAPIConnectionPool):
            raise TypeError("connection_pool must be a DBAPIConnectionPool")
        if type(close_connection) is not bool:
            raise TypeError("close_connection must be a boolean")
        if type(enable_native_fts) is not bool:
            raise TypeError("enable_native_fts must be a boolean")
        if isinstance(read_retries, bool) or not isinstance(read_retries, int) or not 0 <= read_retries <= 3:
            raise ValueError("read_retries must be an integer from 0 to 3")
        self._connection = connection
        self._pool = connection_pool
        self._close_connection = close_connection
        self._lock = RLock()
        self._closed = False
        self._read_retries = read_retries
        self.enable_native_fts = enable_native_fts
        self.dialect = dialect
        self._initialize()

    @classmethod
    def connect_postgresql(
        cls, *, host: str, database: str, user: str, password: str,
        port: int = 5432, timeout_seconds: float = 10.0,
        pool_size: int = 5, acquire_timeout: float = 10.0,
        connect_kwargs: dict[str, Any] | None = None,
    ) -> "DBAPIStorageProvider":
        cls._validate_timeout(timeout_seconds)
        kwargs = dict(connect_kwargs or {})
        forbidden = {"host", "database", "user", "password", "port", "timeout"} & kwargs.keys()
        if forbidden:
            raise ValueError(f"connect_kwargs cannot override managed options: {', '.join(sorted(forbidden))}")
        try:
            import pg8000.dbapi
        except ImportError as exc:
            raise ImportError("PostgreSQL support requires the optional 'sql-postgresql' extra (pg8000)") from exc

        def factory() -> Any:
            return pg8000.dbapi.connect(
                host=host, database=database, user=user, password=password,
                port=port, timeout=float(timeout_seconds), **kwargs,
            )

        pool = DBAPIConnectionPool(factory, max_size=pool_size, acquire_timeout=acquire_timeout)
        if cls is DBAPIStorageProvider:
            return cls(dialect="postgresql", connection_pool=pool)
        return cls(connection_pool=pool)

    @classmethod
    def connect_mysql(
        cls, *, host: str, database: str, user: str, password: str,
        port: int = 3306, timeout_seconds: float = 10.0,
        pool_size: int = 5, acquire_timeout: float = 10.0,
        connect_kwargs: dict[str, Any] | None = None,
        dialect: str = "mysql",
    ) -> "DBAPIStorageProvider":
        if dialect not in {"mysql", "mariadb"}:
            raise ValueError("dialect must be mysql or mariadb")
        cls._validate_timeout(timeout_seconds)
        kwargs = dict(connect_kwargs or {})
        forbidden = {"host", "database", "user", "password", "port", "connect_timeout",
                     "read_timeout", "write_timeout", "autocommit"} & kwargs.keys()
        if forbidden:
            raise ValueError(f"connect_kwargs cannot override managed options: {', '.join(sorted(forbidden))}")
        try:
            import pymysql
        except ImportError as exc:
            raise ImportError("MySQL/MariaDB support requires the optional 'sql-mysql' extra (PyMySQL)") from exc

        def factory() -> Any:
            return pymysql.connect(
                host=host, database=database, user=user, password=password, port=port,
                connect_timeout=max(1, int(timeout_seconds)),
                read_timeout=max(1, int(timeout_seconds)),
                write_timeout=max(1, int(timeout_seconds)),
                autocommit=False, **kwargs,
            )

        pool = DBAPIConnectionPool(factory, max_size=pool_size, acquire_timeout=acquire_timeout)
        if cls is DBAPIStorageProvider:
            return cls(dialect=dialect, connection_pool=pool)
        return cls(connection_pool=pool)

    @staticmethod
    def _validate_timeout(value: float) -> None:
        try:
            finite = math.isfinite(float(value))
        except (OverflowError, TypeError, ValueError):
            finite = False
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not finite or value <= 0:
            raise ValueError("timeout_seconds must be finite and positive")

    @staticmethod
    def _is_transient_error(exc: Exception) -> bool:
        name = type(exc).__name__.lower()
        if name in {"operationalerror", "interfaceerror", "connectionerror", "timeout"}:
            return True
        sqlstate = getattr(exc, "sqlstate", None) or getattr(exc, "pgcode", None)
        if isinstance(sqlstate, str) and (sqlstate.startswith("08") or sqlstate in {"57P01", "57P02", "57P03"}):
            return True
        args = getattr(exc, "args", ())
        return bool(args and isinstance(args[0], int) and args[0] in {2006, 2013, 2055, 2003, 2002})

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("SQL storage provider is closed")

    @contextmanager
    def _lease(self) -> Iterator[Any]:
        self._ensure_open()
        if self._pool is not None:
            with self._pool.connection() as connection:
                yield connection
        else:
            with self._lock:
                self._ensure_open()
                yield self._connection

    def _read(self, operation: Any) -> Any:
        attempts = self._read_retries if self._pool is not None else 0
        for attempt in range(attempts + 1):
            try:
                with self._lease() as connection:
                    result = operation(connection)
                    # End the implicit read transaction before returning a pooled
                    # connection; otherwise REPEATABLE READ can retain a stale
                    # snapshot across unrelated leases.
                    if self._pool is not None:
                        connection.commit()
                    return result
            except Exception as exc:
                if attempt >= attempts or not self._is_transient_error(exc):
                    raise
        raise RuntimeError("unreachable SQL read retry state")

    @staticmethod
    def _execute(connection: Any, sql: str, params: tuple[Any, ...] = ()) -> tuple[list[dict[str, Any]], int]:
        cursor = connection.cursor()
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

    @contextmanager
    def _transaction(self) -> Iterator[Any]:
        with self._lease() as connection:
            try:
                yield connection
                connection.commit()
            except BaseException:
                try:
                    connection.rollback()
                except Exception:
                    pass
                raise

    def _keyset_column(self, column: str) -> str:
        """Use bytewise ordering consistently across PostgreSQL and MySQL dialects."""
        if self.dialect == "postgresql":
            return f'{column} COLLATE "C"'
        return f"BINARY {column}"

    def _keyset_parameter(self) -> str:
        if self.dialect == "postgresql":
            return '%s COLLATE "C"'
        return "BINARY %s"

    def _initialize(self) -> None:
        if self.dialect == "postgresql":
            docs = "id VARCHAR(255) PRIMARY KEY, text TEXT NOT NULL, metadata_json TEXT NOT NULL"
            chunks = ("id VARCHAR(255) PRIMARY KEY, document_id VARCHAR(255) NOT NULL, "
                      "text TEXT NOT NULL, ordinal INTEGER NOT NULL, metadata_json TEXT NOT NULL")
            outbox_id = "BIGSERIAL PRIMARY KEY"
        else:
            docs = "id VARCHAR(255) PRIMARY KEY, text LONGTEXT NOT NULL, metadata_json LONGTEXT NOT NULL"
            chunks = ("id VARCHAR(255) PRIMARY KEY, document_id VARCHAR(255) NOT NULL, "
                      "text LONGTEXT NOT NULL, ordinal INTEGER NOT NULL, metadata_json LONGTEXT NOT NULL")
            outbox_id = "BIGINT AUTO_INCREMENT PRIMARY KEY"
        with self._transaction() as connection:
            self._execute(connection, f"CREATE TABLE IF NOT EXISTS selfmemo_documents ({docs})")
            self._execute(connection, f"CREATE TABLE IF NOT EXISTS selfmemo_chunks ({chunks})")
            self._execute(connection, f"""
                CREATE TABLE IF NOT EXISTS selfmemo_vector_sync_outbox (
                    id {outbox_id},
                    sync_key CHAR(64) NOT NULL UNIQUE,
                    document_id VARCHAR(255) NOT NULL,
                    provider VARCHAR(255) NOT NULL,
                    model VARCHAR(255) NOT NULL,
                    version VARCHAR(255) NOT NULL,
                    dimensions INTEGER NOT NULL,
                    operation VARCHAR(16) NOT NULL,
                    payload_json {"TEXT" if self.dialect == "postgresql" else "LONGTEXT"} NOT NULL,
                    revision BIGINT NOT NULL DEFAULT 1,
                    attempts BIGINT NOT NULL DEFAULT 0,
                    last_error {"TEXT" if self.dialect == "postgresql" else "LONGTEXT"},
                    claim_owner VARCHAR(255) NULL,
                    claim_until {"TIMESTAMPTZ(6) NULL" if self.dialect == "postgresql" else "TIMESTAMP(6) NULL"},
                    claim_token BIGINT NOT NULL DEFAULT 0,
                    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)
            if self.dialect == "postgresql":
                column_rows, _ = self._execute(connection,
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema=current_schema() AND table_name=%s",
                    ("selfmemo_vector_sync_outbox",))
            else:
                column_rows, _ = self._execute(connection,
                    "SELECT COLUMN_NAME AS column_name FROM information_schema.columns "
                    "WHERE table_schema=DATABASE() AND table_name=%s",
                    ("selfmemo_vector_sync_outbox",))
            existing_columns = {str(row["column_name"]).lower() for row in column_rows}
            for name, declaration in (
                ("claim_owner", "VARCHAR(255) NULL"),
                ("claim_until", "TIMESTAMPTZ(6) NULL" if self.dialect == "postgresql" else "TIMESTAMP(6) NULL"),
                ("claim_token", "BIGINT NOT NULL DEFAULT 0"),
            ):
                if name not in existing_columns:
                    self._execute(connection,
                        f"ALTER TABLE selfmemo_vector_sync_outbox ADD COLUMN {name} {declaration}")
            if self.dialect == "postgresql":
                index_rows, _ = self._execute(connection,
                    "SELECT indexname AS index_name FROM pg_indexes "
                    "WHERE schemaname=current_schema() AND tablename=%s",
                    ("selfmemo_vector_sync_outbox",))
            else:
                index_rows, _ = self._execute(connection,
                    "SELECT INDEX_NAME AS index_name FROM information_schema.statistics "
                    "WHERE table_schema=DATABASE() AND table_name=%s",
                    ("selfmemo_vector_sync_outbox",))
            index_names = {str(row["index_name"]).lower() for row in index_rows}
            if "idx_selfmemo_vector_sync_claim" not in index_names:
                self._execute(connection,
                    "CREATE INDEX idx_selfmemo_vector_sync_claim "
                    "ON selfmemo_vector_sync_outbox(claim_owner, claim_until, updated_at, id)")
            self._execute(connection, """
                CREATE TABLE IF NOT EXISTS selfmemo_active_embedding_space (
                    singleton INTEGER PRIMARY KEY,
                    provider VARCHAR(255) NOT NULL,
                    model VARCHAR(255) NOT NULL,
                    version VARCHAR(255) NOT NULL,
                    dimensions INTEGER NOT NULL
                )
            """)
            self._execute(connection, """
                CREATE TABLE IF NOT EXISTS selfmemo_coordination_leases (
                    lease_name VARCHAR(255) PRIMARY KEY,
                    owner_id VARCHAR(255) NOT NULL,
                    lease_until TIMESTAMP(6) NOT NULL,
                    fencing_token BIGINT NOT NULL DEFAULT 0
                )
            """)
            self._execute(connection, """
                CREATE TABLE IF NOT EXISTS selfmemo_replication_fences (
                    replication_group VARCHAR(255) PRIMARY KEY,
                    fencing_token BIGINT NOT NULL
                )
            """)
            replication_id = "BIGSERIAL PRIMARY KEY" if self.dialect == "postgresql" else "BIGINT AUTO_INCREMENT PRIMARY KEY"
            self._execute(connection, f"""
                CREATE TABLE IF NOT EXISTS selfmemo_replication_outbox (
                    id {replication_id},
                    sync_key CHAR(64) NOT NULL UNIQUE,
                    target_backend_id VARCHAR(255) NOT NULL,
                    document_id VARCHAR(255) NOT NULL,
                    operation VARCHAR(16) NOT NULL,
                    payload_json {"TEXT" if self.dialect == "postgresql" else "LONGTEXT"} NOT NULL,
                    revision BIGINT NOT NULL DEFAULT 1,
                    attempts BIGINT NOT NULL DEFAULT 0,
                    last_error {"TEXT" if self.dialect == "postgresql" else "LONGTEXT"},
                    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)
            # Transactional clock row serializes journal sequence allocation with commit order.
            self._execute(connection, """
                CREATE TABLE IF NOT EXISTS selfmemo_replication_clock (
                    singleton INTEGER PRIMARY KEY,
                    sequence_value BIGINT NOT NULL
                )
            """)
            if self.dialect == "postgresql":
                self._execute(connection,
                    "INSERT INTO selfmemo_replication_clock(singleton, sequence_value) "
                    "VALUES (1, 0) ON CONFLICT(singleton) DO NOTHING")
            else:
                self._execute(connection,
                    "INSERT IGNORE INTO selfmemo_replication_clock(singleton, sequence_value) VALUES (1, 0)")
            self._execute(connection, f"""
                CREATE TABLE IF NOT EXISTS selfmemo_replication_journal (
                    sequence_value BIGINT PRIMARY KEY,
                    document_id VARCHAR(255) NOT NULL,
                    operation VARCHAR(16) NOT NULL,
                    payload_json {"TEXT" if self.dialect == "postgresql" else "LONGTEXT"} NOT NULL,
                    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)
            self._execute(connection, f"""
                CREATE TABLE IF NOT EXISTS selfmemo_replication_journal_chunks (
                    sequence_value BIGINT NOT NULL,
                    chunk_id VARCHAR(255) NOT NULL,
                    document_id VARCHAR(255) NOT NULL,
                    text {"TEXT" if self.dialect == "postgresql" else "LONGTEXT"} NOT NULL,
                    ordinal INTEGER NOT NULL,
                    metadata_json {"TEXT" if self.dialect == "postgresql" else "LONGTEXT"} NOT NULL,
                    PRIMARY KEY (sequence_value, chunk_id)
                )
            """)
            self._execute(connection, f"""
                CREATE TABLE IF NOT EXISTS selfmemo_replication_bootstrap_runs (
                    run_id VARCHAR(64) PRIMARY KEY,
                    target_backend_id VARCHAR(255) NOT NULL,
                    start_sequence BIGINT NOT NULL,
                    phase VARCHAR(32) NOT NULL,
                    status VARCHAR(16) NOT NULL,
                    document_cursor VARCHAR(255),
                    chunk_cursor VARCHAR(255),
                    journal_cursor BIGINT NOT NULL DEFAULT 0,
                    replica_cursor VARCHAR(255),
                    verification_watermark BIGINT,
                    verify_document_cursor VARCHAR(255),
                    documents_complete INTEGER NOT NULL DEFAULT 0,
                    chunks_complete INTEGER NOT NULL DEFAULT 0,
                    fencing_token BIGINT NOT NULL DEFAULT 0,
                    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)
            self._execute(connection, """
                CREATE TABLE IF NOT EXISTS selfmemo_replication_bootstrap_claims (
                    target_backend_id VARCHAR(255) PRIMARY KEY,
                    run_id VARCHAR(64) NOT NULL UNIQUE
                )
            """)
            self._execute(connection, f"""
                CREATE TABLE IF NOT EXISTS selfmemo_replication_bootstrap_documents (
                    run_id VARCHAR(64) NOT NULL,
                    document_id VARCHAR(255) NOT NULL,
                    text {"TEXT" if self.dialect == "postgresql" else "LONGTEXT"} NOT NULL,
                    metadata_json {"TEXT" if self.dialect == "postgresql" else "LONGTEXT"} NOT NULL,
                    PRIMARY KEY (run_id, document_id)
                )
            """)
            self._execute(connection, f"""
                CREATE TABLE IF NOT EXISTS selfmemo_replication_bootstrap_target_documents (
                    run_id VARCHAR(64) NOT NULL,
                    document_id VARCHAR(255) NOT NULL,
                    text {"TEXT" if self.dialect == "postgresql" else "LONGTEXT"} NOT NULL,
                    metadata_json {"TEXT" if self.dialect == "postgresql" else "LONGTEXT"} NOT NULL,
                    PRIMARY KEY (run_id, document_id)
                )
            """)
            self._execute(connection, f"""
                CREATE TABLE IF NOT EXISTS selfmemo_replication_bootstrap_target_chunks (
                    run_id VARCHAR(64) NOT NULL,
                    chunk_id VARCHAR(255) NOT NULL,
                    document_id VARCHAR(255) NOT NULL,
                    text {"TEXT" if self.dialect == "postgresql" else "LONGTEXT"} NOT NULL,
                    ordinal INTEGER NOT NULL,
                    metadata_json {"TEXT" if self.dialect == "postgresql" else "LONGTEXT"} NOT NULL,
                    PRIMARY KEY (run_id, chunk_id)
                )
            """)
            self._execute(connection, f"""
                CREATE TABLE IF NOT EXISTS selfmemo_replication_bootstrap_chunks (
                    run_id VARCHAR(64) NOT NULL,
                    chunk_id VARCHAR(255) NOT NULL,
                    document_id VARCHAR(255) NOT NULL,
                    text {"TEXT" if self.dialect == "postgresql" else "LONGTEXT"} NOT NULL,
                    ordinal INTEGER NOT NULL,
                    metadata_json {"TEXT" if self.dialect == "postgresql" else "LONGTEXT"} NOT NULL,
                    PRIMARY KEY (run_id, chunk_id)
                )
            """)
            for table, index_name in (
                ("selfmemo_replication_bootstrap_chunks", "selfmemo_bootstrap_chunks_doc_idx"),
                ("selfmemo_replication_bootstrap_target_chunks", "selfmemo_bootstrap_target_chunks_doc_idx"),
            ):
                if self.dialect == "postgresql":
                    self._execute(connection,
                        f"CREATE INDEX IF NOT EXISTS {index_name} ON {table}(run_id, document_id)")
                else:
                    try:
                        self._execute(connection,
                            f"CREATE INDEX {index_name} ON {table}(run_id, document_id)")
                    except Exception as exc:
                        args = getattr(exc, "args", ())
                        if not (args and args[0] == 1061):
                            raise
            if self.enable_native_fts:
                if self.dialect == "postgresql":
                    self._execute(connection, """
                        CREATE INDEX IF NOT EXISTS selfmemo_chunks_fts_idx
                        ON selfmemo_chunks USING GIN (to_tsvector('simple', text))
                    """)
                else:
                    try:
                        self._execute(connection,
                            "CREATE FULLTEXT INDEX selfmemo_chunks_fts_idx ON selfmemo_chunks(text)")
                    except Exception as exc:
                        args = getattr(exc, "args", ())
                        if not (args and args[0] == 1061):
                            raise

    def _upsert_document_sql(self) -> str:
        if self.dialect == "postgresql":
            return ("INSERT INTO selfmemo_documents(id, text, metadata_json) VALUES (%s, %s, %s) "
                    "ON CONFLICT(id) DO UPDATE SET text=EXCLUDED.text, metadata_json=EXCLUDED.metadata_json")
        return ("INSERT INTO selfmemo_documents(id, text, metadata_json) VALUES (%s, %s, %s) "
                "ON DUPLICATE KEY UPDATE text=VALUES(text), metadata_json=VALUES(metadata_json)")

    def _write_document(self, connection: Any, document: Document, chunks: Sequence[Chunk]) -> None:
        self._execute(connection, self._upsert_document_sql(), (
            document.id, document.text, json.dumps(document.metadata, ensure_ascii=False)))
        self._execute(connection, "DELETE FROM selfmemo_chunks WHERE document_id=%s", (document.id,))
        for chunk in chunks:
            self._execute(connection,
                "INSERT INTO selfmemo_chunks(id, document_id, text, ordinal, metadata_json) "
                "VALUES (%s, %s, %s, %s, %s)",
                (chunk.id, chunk.document_id, chunk.text, chunk.ordinal,
                 json.dumps(chunk.metadata, ensure_ascii=False)))

    def _record_replication_change(self, connection: Any, document_id: str,
                                   operation: str, payload: dict[str, object]) -> int:
        """Append an immutable primary mutation with commit-ordered sequence allocation."""
        if operation not in {"upsert", "delete"}:
            raise ValueError("journal operation must be 'upsert' or 'delete'")
        # UPDATE obtains an exclusive row lock held until commit on PostgreSQL,
        # InnoDB/MySQL and MariaDB. The next writer cannot allocate until this
        # transaction commits, so visible sequence order follows commit order.
        self._execute(connection,
            "UPDATE selfmemo_replication_clock SET sequence_value=sequence_value+1 WHERE singleton=1")
        rows, _ = self._execute(connection,
            "SELECT sequence_value FROM selfmemo_replication_clock WHERE singleton=1 FOR UPDATE")
        if not rows:
            raise RuntimeError("replication journal clock row is missing")
        sequence = int(rows[0]["sequence_value"])
        header = {"document": payload.get("document")} if operation == "upsert" else {}
        self._execute(connection,
            "INSERT INTO selfmemo_replication_journal(sequence_value, document_id, operation, payload_json) "
            "VALUES (%s, %s, %s, %s)",
            (sequence, document_id, operation, json.dumps(header, ensure_ascii=False)))
        chunks = payload.get("chunks", []) if operation == "upsert" else []
        if not isinstance(chunks, list):
            raise ValueError("journal upsert chunks must be a list")
        for raw in chunks:
            self._execute(connection,
                "INSERT INTO selfmemo_replication_journal_chunks "
                "(sequence_value, chunk_id, document_id, text, ordinal, metadata_json) "
                "VALUES (%s, %s, %s, %s, %s, %s)",
                (sequence, raw["id"], raw["document_id"], raw["text"], raw["ordinal"],
                 json.dumps(raw.get("metadata", {}), ensure_ascii=False)))
        return sequence

    def replication_journal_high_watermark(self) -> int:
        """Return the committed primary journal high-watermark."""
        def query(connection: Any) -> int:
            rows, _ = self._execute(connection,
                "SELECT sequence_value FROM selfmemo_replication_clock WHERE singleton=1")
            if not rows:
                raise RuntimeError("replication journal clock row is missing")
            return int(rows[0]["sequence_value"])
        return self._read(query)

    def read_replication_journal(self, *, after_sequence: int = 0,
                                 limit: int = 100) -> list[dict[str, object]]:
        """Read a bounded journal page using an ascending sequence keyset."""
        if isinstance(after_sequence, bool) or not isinstance(after_sequence, int) or after_sequence < 0:
            raise ValueError("after_sequence must be a non-negative integer")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10000:
            raise ValueError("limit must be an integer from 1 to 10000")
        def query(connection: Any) -> list[dict[str, object]]:
            rows, _ = self._execute(connection,
                "SELECT sequence_value, document_id, operation, payload_json "
                "FROM selfmemo_replication_journal WHERE sequence_value>%s "
                "ORDER BY sequence_value LIMIT %s", (after_sequence, limit))
            events = []
            for row in rows:
                payload = json.loads(row["payload_json"])
                if row["operation"] == "upsert":
                    chunks, _ = self._execute(connection,
                        "SELECT chunk_id, document_id, text, ordinal, metadata_json "
                        "FROM selfmemo_replication_journal_chunks WHERE sequence_value=%s "
                        "ORDER BY chunk_id", (int(row["sequence_value"]),))
                    payload["chunks"] = [{
                        "id": chunk["chunk_id"], "document_id": chunk["document_id"],
                        "text": chunk["text"], "ordinal": int(chunk["ordinal"]),
                        "metadata": json.loads(chunk["metadata_json"]),
                    } for chunk in chunks]
                events.append({"sequence": int(row["sequence_value"]),
                               "document_id": row["document_id"],
                               "operation": row["operation"], "payload": payload})
            return events
        return self._read(query)

    def read_replication_journal_headers(
        self, *, after_sequence: int = 0, limit: int = 100,
        through_sequence: int | None = None,
    ) -> list[dict[str, object]]:
        """Read bounded journal headers without materializing their chunk payloads."""
        if isinstance(after_sequence, bool) or not isinstance(after_sequence, int) or after_sequence < 0:
            raise ValueError("after_sequence must be a non-negative integer")
        if through_sequence is not None and (
            isinstance(through_sequence, bool) or not isinstance(through_sequence, int)
            or through_sequence < after_sequence
        ):
            raise ValueError("through_sequence must be an integer at least after_sequence")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10000:
            raise ValueError("limit must be an integer from 1 to 10000")
        def query(connection: Any) -> list[dict[str, object]]:
            sql = ("SELECT sequence_value, document_id, operation, payload_json "
                   "FROM selfmemo_replication_journal WHERE sequence_value>%s")
            params: tuple[Any, ...] = (after_sequence,)
            if through_sequence is not None:
                sql += " AND sequence_value<=%s"
                params += (through_sequence,)
            sql += " ORDER BY sequence_value LIMIT %s"
            rows, _ = self._execute(connection, sql, (*params, limit))
            return [{"sequence": int(row["sequence_value"]), "document_id": row["document_id"],
                     "operation": row["operation"], "payload": json.loads(row["payload_json"])}
                    for row in rows]
        return self._read(query)

    def read_replication_journal_chunks_page(
        self, sequence: int, *, after_chunk_id: str | None = None, limit: int = 100,
    ) -> list[Chunk]:
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence <= 0:
            raise ValueError("sequence must be a positive integer")
        if after_chunk_id is not None and (
            not isinstance(after_chunk_id, str) or not after_chunk_id
        ):
            raise ValueError("after_chunk_id must be a non-empty string or None")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10000:
            raise ValueError("limit must be an integer from 1 to 10000")
        def query(connection: Any) -> list[Chunk]:
            if after_chunk_id is None:
                rows, _ = self._execute(connection,
                    f"SELECT chunk_id, document_id, text, ordinal, metadata_json "
                    f"FROM selfmemo_replication_journal_chunks WHERE sequence_value=%s "
                    f"ORDER BY {self._keyset_column('chunk_id')} LIMIT %s", (sequence, limit))
            else:
                rows, _ = self._execute(connection,
                    f"SELECT chunk_id, document_id, text, ordinal, metadata_json "
                    f"FROM selfmemo_replication_journal_chunks WHERE sequence_value=%s "
                    f"AND {self._keyset_column('chunk_id')}>{self._keyset_parameter()} "
                    f"ORDER BY {self._keyset_column('chunk_id')} LIMIT %s", (sequence, after_chunk_id, limit))
            return [Chunk(row["chunk_id"], row["document_id"], row["text"], int(row["ordinal"]),
                          json.loads(row["metadata_json"])) for row in rows]
        return self._read(query)

    @staticmethod
    def _bootstrap_run_value(row: dict[str, Any]) -> dict[str, object]:
        return {
            "run_id": row["run_id"], "target_backend_id": row["target_backend_id"],
            "start_sequence": int(row["start_sequence"]), "phase": row["phase"],
            "status": row["status"], "document_cursor": row["document_cursor"],
            "chunk_cursor": row["chunk_cursor"], "journal_cursor": int(row["journal_cursor"]),
            "replica_cursor": row["replica_cursor"],
            "verify_document_cursor": row["verify_document_cursor"],
            "verification_watermark": (
                int(row["verification_watermark"]) if row["verification_watermark"] is not None else None
            ),
            "documents_complete": bool(row["documents_complete"]),
            "chunks_complete": bool(row["chunks_complete"]),
            "fencing_token": int(row["fencing_token"]),
        }

    def prune_replication_journal(self, *, through_sequence: int | None = None) -> int:
        """Prune only journal rows no active bootstrap can still need."""
        if through_sequence is not None and (
            isinstance(through_sequence, bool) or not isinstance(through_sequence, int)
            or through_sequence < 0
        ):
            raise ValueError("through_sequence must be a non-negative integer or None")
        with self._transaction() as connection:
            rows, _ = self._execute(connection,
                "SELECT sequence_value FROM selfmemo_replication_clock WHERE singleton=1 FOR UPDATE")
            if not rows:
                raise RuntimeError("replication journal clock row is missing")
            requested = int(rows[0]["sequence_value"]) if through_sequence is None else through_sequence
            active, _ = self._execute(connection,
                "SELECT MIN(journal_cursor) AS safe_sequence "
                "FROM selfmemo_replication_bootstrap_runs WHERE status='active'")
            safe = active[0]["safe_sequence"]
            if safe is not None:
                requested = min(requested, int(safe))
            self._execute(connection,
                "DELETE FROM selfmemo_replication_journal_chunks WHERE sequence_value<=%s",
                (requested,))
            _, deleted = self._execute(connection,
                "DELETE FROM selfmemo_replication_journal WHERE sequence_value<=%s", (requested,))
            return max(0, deleted)

    def create_replication_bootstrap_run(self, run_id: str,
                                         target_backend_id: str) -> dict[str, object]:
        """Create one durable bootstrap run and atomically capture its journal watermark."""
        if not isinstance(run_id, str) or not run_id.strip() or len(run_id) > 64:
            raise ValueError("run_id must be a non-empty string of at most 64 characters")
        if (not isinstance(target_backend_id, str) or not target_backend_id.strip()
                or len(target_backend_id) > 255):
            raise ValueError("target_backend_id must be a non-empty string of at most 255 characters")
        run_id, target_backend_id = run_id.strip(), target_backend_id.strip()
        with self._transaction() as connection:
            rows, _ = self._execute(connection,
                "SELECT sequence_value FROM selfmemo_replication_clock WHERE singleton=1 FOR UPDATE")
            if not rows:
                raise RuntimeError("replication journal clock row is missing")
            watermark = int(rows[0]["sequence_value"])
            claimed, _ = self._execute(connection,
                "SELECT run_id FROM selfmemo_replication_bootstrap_claims WHERE target_backend_id=%s",
                (target_backend_id,))
            failed_claim_run = None
            if claimed:
                previous_run_id = claimed[0]["run_id"]
                previous, _ = self._execute(connection,
                    "SELECT status FROM selfmemo_replication_bootstrap_runs WHERE run_id=%s",
                    (previous_run_id,))
                if not previous or previous[0]["status"] != "failed":
                    raise RuntimeError("a bootstrap run is already active for this target")
                failed_claim_run = previous_run_id
            self._execute(connection,
                "INSERT INTO selfmemo_replication_bootstrap_runs "
                "(run_id, target_backend_id, start_sequence, phase, status, journal_cursor) "
                "VALUES (%s, %s, %s, 'baseline', 'active', %s)",
                (run_id, target_backend_id, watermark, watermark))
            if failed_claim_run is None:
                self._execute(connection,
                    "INSERT INTO selfmemo_replication_bootstrap_claims(target_backend_id, run_id) "
                    "VALUES (%s, %s)", (target_backend_id, run_id))
            else:
                self._execute(connection,
                    "UPDATE selfmemo_replication_bootstrap_claims SET run_id=%s "
                    "WHERE target_backend_id=%s AND run_id=%s",
                    (run_id, target_backend_id, failed_claim_run))
            return {
                "run_id": run_id, "target_backend_id": target_backend_id,
                "start_sequence": watermark, "phase": "baseline", "status": "active",
                "document_cursor": None, "chunk_cursor": None, "journal_cursor": watermark,
                "replica_cursor": None, "verify_document_cursor": None,
                "verification_watermark": None,
                "documents_complete": False, "chunks_complete": False, "fencing_token": 0,
            }

    def claimed_replication_bootstrap_run(self, target_backend_id: str) -> str | None:
        if not isinstance(target_backend_id, str) or not target_backend_id.strip():
            raise ValueError("target_backend_id must be a non-empty string")
        def query(connection: Any) -> str | None:
            rows, _ = self._execute(connection,
                "SELECT run_id FROM selfmemo_replication_bootstrap_claims "
                "WHERE target_backend_id=%s", (target_backend_id.strip(),))
            return str(rows[0]["run_id"]) if rows else None
        return self._read(query)

    def get_replication_bootstrap_run(self, run_id: str) -> dict[str, object] | None:
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        def query(connection: Any) -> dict[str, object] | None:
            rows, _ = self._execute(connection,
                "SELECT run_id, target_backend_id, start_sequence, phase, status, document_cursor, "
                "chunk_cursor, journal_cursor, replica_cursor, verify_document_cursor, "
                "verification_watermark, documents_complete, chunks_complete, fencing_token "
                "FROM selfmemo_replication_bootstrap_runs WHERE run_id=%s", (run_id.strip(),))
            return self._bootstrap_run_value(rows[0]) if rows else None
        return self._read(query)

    def record_bootstrap_fencing_token(self, run_id: str, fencing_token: int) -> bool:
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        if isinstance(fencing_token, bool) or not isinstance(fencing_token, int) or fencing_token <= 0:
            raise ValueError("fencing_token must be a positive integer")
        with self._transaction() as connection:
            rows, _ = self._execute(connection,
                "SELECT fencing_token, status FROM selfmemo_replication_bootstrap_runs "
                "WHERE run_id=%s FOR UPDATE", (run_id.strip(),))
            if not rows or rows[0]["status"] != "active":
                raise RuntimeError("bootstrap run is missing or inactive")
            current = int(rows[0]["fencing_token"])
            if fencing_token < current:
                return False
            self._execute(connection,
                "UPDATE selfmemo_replication_bootstrap_runs SET fencing_token=%s, "
                "updated_at=CURRENT_TIMESTAMP WHERE run_id=%s",
                (fencing_token, run_id.strip()))
            return True

    def stage_bootstrap_document_page(self, run_id: str, documents: Sequence[Document],
                                      next_cursor: str | None, *, complete: bool = False) -> None:
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        if type(complete) is not bool:
            raise TypeError("complete must be a boolean")
        page = list(documents)
        if any(not isinstance(item, Document) for item in page):
            raise TypeError("documents must contain only Document instances")
        ids = [item.id for item in page]
        if len(ids) != len(set(ids)):
            raise ValueError("document page IDs must be unique")
        if page and next_cursor != page[-1].id:
            raise ValueError("next_cursor must equal the final document ID in the page")
        if not page and next_cursor is not None and (
            not isinstance(next_cursor, str) or not next_cursor
        ):
            raise ValueError("next_cursor must be a non-empty string or None")
        with self._transaction() as connection:
            rows, _ = self._execute(connection,
                "SELECT status, document_cursor, documents_complete "
                "FROM selfmemo_replication_bootstrap_runs WHERE run_id=%s FOR UPDATE",
                (run_id.strip(),))
            if not rows or rows[0]["status"] != "active":
                raise RuntimeError("bootstrap run is missing or inactive")
            if bool(rows[0]["documents_complete"]):
                raise RuntimeError("document baseline staging is already complete")
            current_cursor = rows[0]["document_cursor"]
            page_ids = [item.id.encode("utf-8") for item in page]
            if any(left >= right for left, right in zip(page_ids, page_ids[1:])):
                raise ValueError("document page IDs must be strictly increasing in database bytewise order")
            if page_ids and current_cursor is not None and page_ids[0] <= current_cursor.encode("utf-8"):
                raise ValueError("document page must start after the durable keyset cursor")
            if page and current_cursor is not None:
                advances, _ = self._execute(connection,
                    f"SELECT CASE WHEN {self._keyset_parameter()}>{self._keyset_parameter()} "
                    "THEN 1 ELSE 0 END AS advances", (next_cursor, current_cursor))
                if not advances or int(advances[0]["advances"]) != 1:
                    raise ValueError("document page does not advance the durable keyset cursor")
            if not page and next_cursor != current_cursor:
                raise ValueError("an empty document page must preserve its current cursor")
            if not page and not complete:
                raise ValueError("an empty document page must mark baseline staging complete")
            for document in page:
                if self.dialect == "postgresql":
                    sql = ("INSERT INTO selfmemo_replication_bootstrap_documents "
                           "(run_id, document_id, text, metadata_json) VALUES (%s, %s, %s, %s) "
                           "ON CONFLICT(run_id, document_id) DO UPDATE SET "
                           "text=EXCLUDED.text, metadata_json=EXCLUDED.metadata_json")
                else:
                    sql = ("INSERT INTO selfmemo_replication_bootstrap_documents "
                           "(run_id, document_id, text, metadata_json) VALUES (%s, %s, %s, %s) "
                           "ON DUPLICATE KEY UPDATE text=VALUES(text), metadata_json=VALUES(metadata_json)")
                self._execute(connection, sql, (run_id.strip(), document.id, document.text,
                    json.dumps(document.metadata, ensure_ascii=False)))
            self._execute(connection,
                "UPDATE selfmemo_replication_bootstrap_runs SET document_cursor=%s, "
                "documents_complete=%s, updated_at=CURRENT_TIMESTAMP WHERE run_id=%s",
                (next_cursor, int(complete), run_id.strip()))

    def stage_bootstrap_chunk_page(self, run_id: str, chunks: Sequence[Chunk],
                                   next_cursor: str | None, *, complete: bool = False) -> None:
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        if type(complete) is not bool:
            raise TypeError("complete must be a boolean")
        page = list(chunks)
        if any(not isinstance(item, Chunk) for item in page):
            raise TypeError("chunks must contain only Chunk instances")
        ids = [item.id for item in page]
        if len(ids) != len(set(ids)):
            raise ValueError("chunk page IDs must be unique")
        if page and next_cursor != page[-1].id:
            raise ValueError("next_cursor must equal the final chunk ID in the page")
        if not page and next_cursor is not None and (
            not isinstance(next_cursor, str) or not next_cursor
        ):
            raise ValueError("next_cursor must be a non-empty string or None")
        with self._transaction() as connection:
            rows, _ = self._execute(connection,
                "SELECT status, chunk_cursor, chunks_complete "
                "FROM selfmemo_replication_bootstrap_runs WHERE run_id=%s FOR UPDATE",
                (run_id.strip(),))
            if not rows or rows[0]["status"] != "active":
                raise RuntimeError("bootstrap run is missing or inactive")
            if bool(rows[0]["chunks_complete"]):
                raise RuntimeError("chunk baseline staging is already complete")
            current_cursor = rows[0]["chunk_cursor"]
            page_ids = [item.id.encode("utf-8") for item in page]
            if any(left >= right for left, right in zip(page_ids, page_ids[1:])):
                raise ValueError("chunk page IDs must be strictly increasing in database bytewise order")
            if page_ids and current_cursor is not None and page_ids[0] <= current_cursor.encode("utf-8"):
                raise ValueError("chunk page must start after the durable keyset cursor")
            if page and current_cursor is not None:
                advances, _ = self._execute(connection,
                    f"SELECT CASE WHEN {self._keyset_parameter()}>{self._keyset_parameter()} "
                    "THEN 1 ELSE 0 END AS advances", (next_cursor, current_cursor))
                if not advances or int(advances[0]["advances"]) != 1:
                    raise ValueError("chunk page does not advance the durable keyset cursor")
            if not page and next_cursor != current_cursor:
                raise ValueError("an empty chunk page must preserve its current cursor")
            if not page and not complete:
                raise ValueError("an empty chunk page must mark baseline staging complete")
            for chunk in page:
                if self.dialect == "postgresql":
                    sql = ("INSERT INTO selfmemo_replication_bootstrap_chunks "
                           "(run_id, chunk_id, document_id, text, ordinal, metadata_json) "
                           "VALUES (%s, %s, %s, %s, %s, %s) "
                           "ON CONFLICT(run_id, chunk_id) DO UPDATE SET "
                           "document_id=EXCLUDED.document_id, text=EXCLUDED.text, "
                           "ordinal=EXCLUDED.ordinal, metadata_json=EXCLUDED.metadata_json")
                else:
                    sql = ("INSERT INTO selfmemo_replication_bootstrap_chunks "
                           "(run_id, chunk_id, document_id, text, ordinal, metadata_json) "
                           "VALUES (%s, %s, %s, %s, %s, %s) "
                           "ON DUPLICATE KEY UPDATE document_id=VALUES(document_id), "
                           "text=VALUES(text), ordinal=VALUES(ordinal), metadata_json=VALUES(metadata_json)")
                self._execute(connection, sql, (run_id.strip(), chunk.id, chunk.document_id,
                    chunk.text, chunk.ordinal, json.dumps(chunk.metadata, ensure_ascii=False)))
            self._execute(connection,
                "UPDATE selfmemo_replication_bootstrap_runs SET chunk_cursor=%s, "
                "chunks_complete=%s, updated_at=CURRENT_TIMESTAMP WHERE run_id=%s",
                (next_cursor, int(complete), run_id.strip()))

    def list_bootstrap_documents_page(self, run_id: str, *, after_document_id: str | None = None,
                                      limit: int = 100) -> list[Document]:
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10000:
            raise ValueError("limit must be an integer from 1 to 10000")
        def query(connection: Any) -> list[Document]:
            if after_document_id is None:
                rows, _ = self._execute(connection,
                    f"SELECT document_id, text, metadata_json FROM selfmemo_replication_bootstrap_documents "
                    f"WHERE run_id=%s ORDER BY {self._keyset_column('document_id')} LIMIT %s", (run_id.strip(), limit))
            else:
                rows, _ = self._execute(connection,
                    f"SELECT document_id, text, metadata_json FROM selfmemo_replication_bootstrap_documents "
                    f"WHERE run_id=%s AND {self._keyset_column('document_id')}>{self._keyset_parameter()} "
                    f"ORDER BY {self._keyset_column('document_id')} LIMIT %s",
                    (run_id.strip(), after_document_id, limit))
            return [Document(row["document_id"], row["text"], json.loads(row["metadata_json"]))
                    for row in rows]
        return self._read(query)

    def list_bootstrap_chunks_page(self, run_id: str, *, after_chunk_id: str | None = None,
                                   limit: int = 100) -> list[Chunk]:
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10000:
            raise ValueError("limit must be an integer from 1 to 10000")
        def query(connection: Any) -> list[Chunk]:
            if after_chunk_id is None:
                rows, _ = self._execute(connection,
                    f"SELECT chunk_id, document_id, text, ordinal, metadata_json "
                    f"FROM selfmemo_replication_bootstrap_chunks WHERE run_id=%s "
                    f"ORDER BY {self._keyset_column('chunk_id')} LIMIT %s", (run_id.strip(), limit))
            else:
                rows, _ = self._execute(connection,
                    f"SELECT chunk_id, document_id, text, ordinal, metadata_json "
                    f"FROM selfmemo_replication_bootstrap_chunks WHERE run_id=%s "
                    f"AND {self._keyset_column('chunk_id')}>{self._keyset_parameter()} "
                    f"ORDER BY {self._keyset_column('chunk_id')} LIMIT %s",
                    (run_id.strip(), after_chunk_id, limit))
            return [Chunk(row["chunk_id"], row["document_id"], row["text"], int(row["ordinal"]),
                          json.loads(row["metadata_json"])) for row in rows]
        return self._read(query)

    def apply_bootstrap_journal_event(self, run_id: str,
                                      event: dict[str, object]) -> bool:
        """Atomically advance expected staging state and its replay checkpoint."""
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        if not isinstance(event, dict):
            raise TypeError("event must be a dictionary")
        sequence = event.get("sequence")
        document_id = event.get("document_id")
        operation = event.get("operation")
        payload = event.get("payload")
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence <= 0:
            raise ValueError("event sequence must be a positive integer")
        if not isinstance(document_id, str) or not document_id:
            raise ValueError("event document_id must be a non-empty string")
        if operation not in {"upsert", "delete"} or not isinstance(payload, dict):
            raise ValueError("event operation or payload is invalid")
        with self._transaction() as connection:
            rows, _ = self._execute(connection,
                "SELECT journal_cursor, status FROM selfmemo_replication_bootstrap_runs "
                "WHERE run_id=%s FOR UPDATE", (run_id.strip(),))
            if not rows or rows[0]["status"] != "active":
                raise RuntimeError("bootstrap run is missing or inactive")
            cursor = int(rows[0]["journal_cursor"])
            if sequence <= cursor:
                return False
            if sequence != cursor + 1:
                raise ValueError("journal event sequence is not contiguous with the bootstrap checkpoint")
            journal_rows, _ = self._execute(connection,
                "SELECT document_id, operation, payload_json FROM selfmemo_replication_journal "
                "WHERE sequence_value=%s", (sequence,))
            if not journal_rows:
                raise ValueError("journal event does not exist at the requested sequence")
            journal = journal_rows[0]
            persisted_payload = json.loads(journal["payload_json"])
            if journal["document_id"] != document_id or journal["operation"] != operation:
                raise ValueError("journal event identity does not match the persisted record")
            if operation == "upsert":
                if payload.get("document") != persisted_payload.get("document"):
                    raise ValueError("journal event document does not match the persisted record")
                # Chunk rows are read from the immutable journal table below;
                # never trust caller-supplied chunk payloads for staging.
                payload = persisted_payload
            elif payload:
                raise ValueError("journal delete payload does not match the persisted record")
            if operation == "delete":
                self._execute(connection,
                    "DELETE FROM selfmemo_replication_bootstrap_chunks WHERE run_id=%s AND document_id=%s",
                    (run_id.strip(), document_id))
                self._execute(connection,
                    "DELETE FROM selfmemo_replication_bootstrap_documents WHERE run_id=%s AND document_id=%s",
                    (run_id.strip(), document_id))
            else:
                raw_document, raw_chunks = payload.get("document"), payload.get("chunks")
                if not isinstance(raw_document, dict) or raw_document.get("id") != document_id:
                    raise ValueError("journal upsert document ID does not match event")
                document = Document(raw_document["id"], raw_document["text"],
                                    raw_document.get("metadata", {}))
                prepared = None
                if raw_chunks is not None:
                    if not isinstance(raw_chunks, list):
                        raise ValueError("journal upsert chunks must be a list")
                    chunks = [Chunk(raw["id"], raw["document_id"], raw["text"], raw["ordinal"],
                                    raw.get("metadata", {})) for raw in raw_chunks]
                    prepared = self._validate_chunks(document, chunks)
                if self.dialect == "postgresql":
                    doc_sql = ("INSERT INTO selfmemo_replication_bootstrap_documents "
                               "(run_id, document_id, text, metadata_json) VALUES (%s, %s, %s, %s) "
                               "ON CONFLICT(run_id, document_id) DO UPDATE SET "
                               "text=EXCLUDED.text, metadata_json=EXCLUDED.metadata_json")
                else:
                    doc_sql = ("INSERT INTO selfmemo_replication_bootstrap_documents "
                               "(run_id, document_id, text, metadata_json) VALUES (%s, %s, %s, %s) "
                               "ON DUPLICATE KEY UPDATE text=VALUES(text), metadata_json=VALUES(metadata_json)")
                self._execute(connection, doc_sql, (run_id.strip(), document.id, document.text,
                    json.dumps(document.metadata, ensure_ascii=False)))
                self._execute(connection,
                    "DELETE FROM selfmemo_replication_bootstrap_chunks WHERE run_id=%s AND document_id=%s",
                    (run_id.strip(), document_id))
                if prepared is None:
                    self._execute(connection,
                        "INSERT INTO selfmemo_replication_bootstrap_chunks "
                        "(run_id, chunk_id, document_id, text, ordinal, metadata_json) "
                        "SELECT %s, chunk_id, document_id, text, ordinal, metadata_json "
                        "FROM selfmemo_replication_journal_chunks WHERE sequence_value=%s",
                        (run_id.strip(), sequence))
                else:
                    for chunk in prepared:
                        if self.dialect == "postgresql":
                            chunk_sql = ("INSERT INTO selfmemo_replication_bootstrap_chunks "
                                         "(run_id, chunk_id, document_id, text, ordinal, metadata_json) "
                                         "VALUES (%s, %s, %s, %s, %s, %s) "
                                         "ON CONFLICT(run_id, chunk_id) DO UPDATE SET "
                                         "document_id=EXCLUDED.document_id, text=EXCLUDED.text, "
                                         "ordinal=EXCLUDED.ordinal, metadata_json=EXCLUDED.metadata_json")
                        else:
                            chunk_sql = ("INSERT INTO selfmemo_replication_bootstrap_chunks "
                                         "(run_id, chunk_id, document_id, text, ordinal, metadata_json) "
                                         "VALUES (%s, %s, %s, %s, %s, %s) "
                                         "ON DUPLICATE KEY UPDATE document_id=VALUES(document_id), "
                                         "text=VALUES(text), ordinal=VALUES(ordinal), metadata_json=VALUES(metadata_json)")
                        self._execute(connection, chunk_sql, (run_id.strip(), chunk.id, chunk.document_id,
                            chunk.text, chunk.ordinal, json.dumps(chunk.metadata, ensure_ascii=False)))
            self._execute(connection,
                "UPDATE selfmemo_replication_bootstrap_runs SET journal_cursor=%s, "
                "updated_at=CURRENT_TIMESTAMP WHERE run_id=%s", (sequence, run_id.strip()))
            return True

    def fail_replication_bootstrap_run(self, run_id: str) -> bool:
        """Mark a run failed but retain its target claim until a replacement run takes over."""
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        with self._transaction() as connection:
            rows, _ = self._execute(connection,
                "SELECT target_backend_id, status FROM selfmemo_replication_bootstrap_runs "
                "WHERE run_id=%s FOR UPDATE", (run_id.strip(),))
            if not rows:
                return False
            if rows[0]["status"] != "active":
                return False
            self._execute(connection,
                "UPDATE selfmemo_replication_bootstrap_runs SET phase='failed', status='failed', "
                "updated_at=CURRENT_TIMESTAMP WHERE run_id=%s", (run_id.strip(),))
            # Keep the target claim until a replacement bootstrap run takes it over;
            # ordinary outbox workers must not mutate a partially bootstrapped replica.
            return True

    def transition_replication_bootstrap_phase(
        self, run_id: str, expected_phase: str, next_phase: str,
    ) -> bool:
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        phases = ("baseline", "target-documents", "target-chunks", "target-finalize",
                  "target-orphans", "journal-replay", "verify")
        if expected_phase not in phases or next_phase not in phases:
            raise ValueError("bootstrap phase is invalid")
        if phases.index(next_phase) != phases.index(expected_phase) + 1:
            raise ValueError("bootstrap phase transition must advance exactly one phase")
        with self._transaction() as connection:
            rows, _ = self._execute(connection,
                "SELECT phase, status, documents_complete, chunks_complete, "
                "journal_cursor, verification_watermark "
                "FROM selfmemo_replication_bootstrap_runs WHERE run_id=%s FOR UPDATE",
                (run_id.strip(),))
            if not rows or rows[0]["status"] != "active":
                raise RuntimeError("bootstrap run is missing or inactive")
            row = rows[0]
            if row["phase"] != expected_phase:
                return False
            if expected_phase == "baseline" and (
                not bool(row["documents_complete"]) or not bool(row["chunks_complete"])
            ):
                raise RuntimeError("baseline staging is incomplete")
            if expected_phase == "journal-replay":
                watermark = row["verification_watermark"]
                if watermark is None or int(row["journal_cursor"]) < int(watermark):
                    raise RuntimeError("journal replay has not reached the verification watermark")
            self._execute(connection,
                "UPDATE selfmemo_replication_bootstrap_runs SET phase=%s, replica_cursor=NULL, "
                "updated_at=CURRENT_TIMESTAMP WHERE run_id=%s",
                (next_phase, run_id.strip()))
            return True

    def advance_replication_bootstrap_replica_cursor(
        self, run_id: str, phase: str, expected_cursor: str | None, next_cursor: str,
    ) -> bool:
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        if not isinstance(next_cursor, str) or not next_cursor:
            raise ValueError("next_cursor must be a non-empty string")
        if expected_cursor is not None and (
            not isinstance(expected_cursor, str) or not expected_cursor
        ):
            raise ValueError("expected_cursor must be a non-empty string or None")
        with self._transaction() as connection:
            rows, _ = self._execute(connection,
                "SELECT phase, status, replica_cursor FROM selfmemo_replication_bootstrap_runs "
                "WHERE run_id=%s FOR UPDATE", (run_id.strip(),))
            if not rows or rows[0]["status"] != "active":
                raise RuntimeError("bootstrap run is missing or inactive")
            row = rows[0]
            if row["phase"] != phase or row["replica_cursor"] != expected_cursor:
                return False
            if expected_cursor is not None:
                advances, _ = self._execute(connection,
                    f"SELECT CASE WHEN {self._keyset_parameter()}>{self._keyset_parameter()} "
                    "THEN 1 ELSE 0 END AS advances", (next_cursor, expected_cursor))
                if not advances or int(advances[0]["advances"]) != 1:
                    raise ValueError("next_cursor must advance the expected cursor")
            self._execute(connection,
                "UPDATE selfmemo_replication_bootstrap_runs SET replica_cursor=%s, "
                "updated_at=CURRENT_TIMESTAMP WHERE run_id=%s",
                (next_cursor, run_id.strip()))
            return True

    def set_replication_bootstrap_verification_watermark(
        self, run_id: str, watermark: int,
    ) -> bool:
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        if isinstance(watermark, bool) or not isinstance(watermark, int) or watermark < 0:
            raise ValueError("watermark must be a non-negative integer")
        with self._transaction() as connection:
            clock, _ = self._execute(connection,
                "SELECT sequence_value FROM selfmemo_replication_clock WHERE singleton=1 FOR UPDATE")
            if not clock:
                raise RuntimeError("replication journal clock row is missing")
            rows, _ = self._execute(connection,
                "SELECT phase, status, start_sequence, journal_cursor "
                "FROM selfmemo_replication_bootstrap_runs WHERE run_id=%s FOR UPDATE",
                (run_id.strip(),))
            if not rows or rows[0]["status"] != "active":
                raise RuntimeError("bootstrap run is missing or inactive")
            row = rows[0]
            if row["phase"] != "target-orphans":
                raise RuntimeError("bootstrap is not ready to capture its verification watermark")
            if watermark < int(row["start_sequence"]) or watermark > int(clock[0]["sequence_value"]):
                raise ValueError("verification watermark is outside the committed journal range")
            if watermark < int(row["journal_cursor"]):
                raise ValueError("verification watermark precedes the journal checkpoint")
            self._execute(connection,
                "UPDATE selfmemo_replication_bootstrap_runs SET verification_watermark=%s, "
                "phase='journal-replay', updated_at=CURRENT_TIMESTAMP WHERE run_id=%s",
                (watermark, run_id.strip()))
            return True

    def finish_replication_bootstrap_run(self, run_id: str, verified_watermark: int,
                                         *, consistent: bool, fencing_token: int) -> bool:
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        if isinstance(verified_watermark, bool) or not isinstance(verified_watermark, int) or verified_watermark < 0:
            raise ValueError("verified_watermark must be a non-negative integer")
        if type(consistent) is not bool:
            raise TypeError("consistent must be a boolean")
        if isinstance(fencing_token, bool) or not isinstance(fencing_token, int) or fencing_token <= 0:
            raise ValueError("fencing_token must be a positive integer")
        if not consistent:
            raise ValueError("cannot finish an inconsistent bootstrap run")
        with self._transaction() as connection:
            clock, _ = self._execute(connection,
                "SELECT sequence_value FROM selfmemo_replication_clock WHERE singleton=1 FOR UPDATE")
            if not clock:
                raise RuntimeError("replication journal clock row is missing")
            rows, _ = self._execute(connection,
                "SELECT target_backend_id, start_sequence, journal_cursor, verification_watermark, "
                "phase, documents_complete, chunks_complete, status, fencing_token "
                "FROM selfmemo_replication_bootstrap_runs WHERE run_id=%s FOR UPDATE",
                (run_id.strip(),))
            if not rows or rows[0]["status"] != "active":
                raise RuntimeError("bootstrap run is missing or inactive")
            row = rows[0]
            if int(row["fencing_token"]) != fencing_token:
                raise StaleReplicationTokenError("bootstrap worker no longer owns the persisted fencing token")
            if verified_watermark < int(row["start_sequence"]):
                raise ValueError("verification watermark precedes the bootstrap baseline")
            if verified_watermark > int(clock[0]["sequence_value"]):
                raise ValueError("verification watermark exceeds the committed journal high-watermark")
            if not bool(row["documents_complete"]) or not bool(row["chunks_complete"]):
                raise RuntimeError("bootstrap baseline staging is incomplete")
            if int(row["journal_cursor"]) < verified_watermark:
                raise RuntimeError("bootstrap journal has not reached the verification watermark")
            if row["phase"] != "verify" or row["verification_watermark"] is None:
                raise RuntimeError("bootstrap verification phase has not been reached")
            if int(row["verification_watermark"]) != verified_watermark:
                raise ValueError("verified watermark does not match the persisted run watermark")
            self._execute(connection,
                "UPDATE selfmemo_replication_bootstrap_runs SET phase='complete', status='complete', "
                "updated_at=CURRENT_TIMESTAMP WHERE run_id=%s", (run_id.strip(),))
            self._execute(connection,
                "DELETE FROM selfmemo_replication_bootstrap_claims WHERE target_backend_id=%s AND run_id=%s",
                (row["target_backend_id"], run_id.strip()))
            return True

    def upsert_document(self, document: Document, chunks: Sequence[Chunk]) -> None:
        prepared = self._validate_chunks(document, chunks)
        payload = {"document": {"id": document.id, "text": document.text,
                                "metadata": document.metadata},
                   "chunks": [{"id": item.id, "document_id": item.document_id,
                               "text": item.text, "ordinal": item.ordinal,
                               "metadata": item.metadata} for item in prepared]}
        with self._transaction() as connection:
            self._write_document(connection, document, prepared)
            self._record_replication_change(connection, document.id, "upsert", payload)

    @staticmethod
    def _validate_chunks(document: Document, chunks: Sequence[Chunk]) -> list[Chunk]:
        if not isinstance(document, Document):
            raise TypeError("document must be a Document")
        prepared = list(chunks)
        if any(not isinstance(chunk, Chunk) or chunk.document_id != document.id for chunk in prepared):
            raise ValueError("all chunks must be Chunk instances belonging to the document")
        chunk_ids = [chunk.id for chunk in prepared]
        if len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError("chunk IDs must be unique within a document")
        return prepared

    def _sync_key(self, document_id: str, space: EmbeddingSpace) -> str:
        raw = "\0".join((document_id, space.provider, space.model, space.version, str(space.dimensions)))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _enqueue_vector_sync(
        self, connection: Any, operation: str, document_id: str,
        space: EmbeddingSpace, payload: dict[str, object],
    ) -> tuple[int, int]:
        if operation not in {"upsert", "delete"}:
            raise ValueError("outbox operation must be 'upsert' or 'delete'")
        if not isinstance(space, EmbeddingSpace):
            raise TypeError("space must be an EmbeddingSpace")
        encoded = json.dumps(payload, ensure_ascii=False)
        key = self._sync_key(document_id, space)
        values = (key, document_id, space.provider, space.model, space.version,
                  space.dimensions, operation, encoded)
        if self.dialect == "postgresql":
            sql = ("INSERT INTO selfmemo_vector_sync_outbox(sync_key, document_id, provider, model, version, "
                   "dimensions, operation, payload_json) VALUES (%s, %s, %s, %s, %s, %s, %s, %s) "
                   "ON CONFLICT(sync_key) DO UPDATE SET operation=EXCLUDED.operation, "
                   "payload_json=EXCLUDED.payload_json, revision=selfmemo_vector_sync_outbox.revision+1, "
                   "attempts=0, last_error=NULL, claim_owner=NULL, claim_until=NULL, updated_at=CURRENT_TIMESTAMP")
        else:
            sql = ("INSERT INTO selfmemo_vector_sync_outbox(sync_key, document_id, provider, model, version, "
                   "dimensions, operation, payload_json) VALUES (%s, %s, %s, %s, %s, %s, %s, %s) "
                   "ON DUPLICATE KEY UPDATE operation=VALUES(operation), payload_json=VALUES(payload_json), "
                   "revision=revision+1, attempts=0, last_error=NULL, claim_owner=NULL, claim_until=NULL, "
                   "updated_at=CURRENT_TIMESTAMP")
        self._execute(connection, sql, values)
        rows, _ = self._execute(connection,
            "SELECT id, revision FROM selfmemo_vector_sync_outbox WHERE sync_key=%s", (key,))
        return int(rows[0]["id"]), int(rows[0]["revision"])

    def upsert_document_with_outbox(
        self, document: Document, chunks: Sequence[Chunk], space: EmbeddingSpace,
    ) -> tuple[int, int]:
        prepared = self._validate_chunks(document, chunks)
        payload = {"chunks": [
            {"id": chunk.id, "document_id": chunk.document_id, "text": chunk.text,
             "ordinal": chunk.ordinal, "metadata": chunk.metadata}
            for chunk in prepared
        ]}
        replication_payload = {"document": {"id": document.id, "text": document.text,
                                             "metadata": document.metadata},
                               "chunks": payload["chunks"]}
        with self._transaction() as connection:
            self._write_document(connection, document, prepared)
            self._record_replication_change(connection, document.id, "upsert", replication_payload)
            return self._enqueue_vector_sync(connection, "upsert", document.id, space, payload)

    def delete_document_with_outbox(
        self, document_id: str, space: EmbeddingSpace,
    ) -> tuple[bool, int, int]:
        with self._transaction() as connection:
            self._execute(connection, "DELETE FROM selfmemo_chunks WHERE document_id=%s", (document_id,))
            _, count = self._execute(connection, "DELETE FROM selfmemo_documents WHERE id=%s", (document_id,))
            self._record_replication_change(connection, document_id, "delete", {})
            item_id, revision = self._enqueue_vector_sync(connection, "delete", document_id, space, {})
            return count > 0, item_id, revision

    def pending_vector_sync(
        self, *, limit: int = 100, space: EmbeddingSpace | None = None,
    ) -> list[dict[str, object]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")

        def query(connection: Any) -> list[dict[str, object]]:
            sql = ("SELECT id, document_id, provider, model, version, dimensions, operation, "
                   "payload_json, revision, attempts, last_error FROM selfmemo_vector_sync_outbox")
            params: tuple[Any, ...] = ()
            if space is not None:
                sql += " WHERE provider=%s AND model=%s AND version=%s AND dimensions=%s"
                params = (space.provider, space.model, space.version, space.dimensions)
            sql += " ORDER BY updated_at, id LIMIT %s"
            rows, _ = self._execute(connection, sql, (*params, limit))
            return [{
                "id": int(row["id"]), "document_id": row["document_id"],
                "space": EmbeddingSpace(row["provider"], row["model"], row["version"], int(row["dimensions"])),
                "operation": row["operation"], "payload": json.loads(row["payload_json"]),
                "revision": int(row["revision"]), "attempts": int(row["attempts"]),
                "last_error": row["last_error"],
            } for row in rows]
        return self._read(query)

    def claim_vector_sync(
        self, *, worker_id: str, limit: int = 100, lease_seconds: float = 300.0,
        space: EmbeddingSpace | None = None,
    ) -> list[dict[str, object]]:
        if not isinstance(worker_id, str) or not worker_id.strip() or len(worker_id) > 255:
            raise ValueError("worker_id must be a non-empty string of at most 255 characters")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        self._validate_timeout(lease_seconds)
        # Distinguish claim batches from a stable worker identity. This prevents
        # repeated claims by one worker from returning its earlier active rows.
        claim_owner = f"{worker_id[:220]}:{uuid4().hex}"
        database_now = "clock_timestamp()" if self.dialect == "postgresql" else "CURRENT_TIMESTAMP(6)"
        with self._transaction() as connection:
            sql = ("SELECT id FROM selfmemo_vector_sync_outbox "
                   "WHERE (claim_owner IS NULL OR claim_until<=" + database_now + ")")
            params: list[Any] = []
            if space is not None:
                sql += " AND provider=%s AND model=%s AND version=%s AND dimensions=%s"
                params.extend((space.provider, space.model, space.version, space.dimensions))
            sql += " ORDER BY updated_at, id LIMIT %s FOR UPDATE"
            params.append(limit)
            selected, _ = self._execute(connection, sql, tuple(params))
            claimed_ids = [int(row["id"]) for row in selected]
            if self.dialect == "postgresql":
                lease_expr = "clock_timestamp() + (%s * INTERVAL '1 second')"
                lease_value: Any = float(lease_seconds)
            else:
                lease_expr = "DATE_ADD(CURRENT_TIMESTAMP(6), INTERVAL %s MICROSECOND)"
                lease_value = max(1, int(float(lease_seconds) * 1_000_000))
            for item_id in claimed_ids:
                self._execute(connection,
                    "UPDATE selfmemo_vector_sync_outbox SET claim_owner=%s, "
                    f"claim_until={lease_expr}, claim_token=claim_token+1 WHERE id=%s",
                    (claim_owner, lease_value, item_id))
            if not claimed_ids:
                return []
            placeholders = ",".join(["%s"] * len(claimed_ids))
            rows, _ = self._execute(connection,
                "SELECT id, document_id, provider, model, version, dimensions, operation, "
                "payload_json, revision, attempts, last_error, claim_token "
                f"FROM selfmemo_vector_sync_outbox WHERE id IN ({placeholders}) AND claim_owner=%s "
                + "AND claim_until>" + database_now + " ORDER BY updated_at, id",
                (*claimed_ids, claim_owner))
            return [{
                "id": int(row["id"]), "document_id": row["document_id"],
                "space": EmbeddingSpace(row["provider"], row["model"], row["version"], int(row["dimensions"])),
                "operation": row["operation"], "payload": json.loads(row["payload_json"]),
                "revision": int(row["revision"]), "attempts": int(row["attempts"]),
                "last_error": row["last_error"], "claim_token": int(row["claim_token"]),
                "claim_owner": claim_owner,
            } for row in rows]

    def renew_vector_sync_claim(
        self, item_id: int, revision: int, *, worker_id: str,
        fencing_token: int, lease_seconds: float = 300.0,
    ) -> bool:
        if not isinstance(worker_id, str) or not worker_id.strip():
            raise ValueError("worker_id must be a non-empty string")
        self._validate_timeout(lease_seconds)
        database_now = "clock_timestamp()" if self.dialect == "postgresql" else "CURRENT_TIMESTAMP(6)"
        if self.dialect == "postgresql":
            lease_expr = "clock_timestamp() + (%s * INTERVAL '1 second')"
            lease_value: Any = float(lease_seconds)
        else:
            lease_expr = "DATE_ADD(CURRENT_TIMESTAMP(6), INTERVAL %s MICROSECOND)"
            lease_value = int(float(lease_seconds) * 1_000_000)
        with self._transaction() as connection:
            _, count = self._execute(connection,
                "UPDATE selfmemo_vector_sync_outbox SET claim_until=" + lease_expr +
                " WHERE id=%s AND revision=%s AND claim_owner=%s AND claim_token=%s "
                + "AND claim_until>" + database_now,
                (lease_value, item_id, revision, worker_id, fencing_token))
            return count == 1

    def release_claimed_vector_sync(
        self, item_id: int, revision: int, *, worker_id: str, fencing_token: int,
    ) -> bool:
        database_now = "clock_timestamp()" if self.dialect == "postgresql" else "CURRENT_TIMESTAMP(6)"
        with self._transaction() as connection:
            _, count = self._execute(connection,
                "UPDATE selfmemo_vector_sync_outbox SET claim_owner=NULL, claim_until=NULL "
                "WHERE id=%s AND revision=%s AND claim_owner=%s AND claim_token=%s "
                + "AND claim_until>" + database_now,
                (item_id, revision, worker_id, fencing_token))
            return count == 1

    def complete_claimed_vector_sync(
        self, item_id: int, revision: int, *, worker_id: str, fencing_token: int,
    ) -> bool:
        database_now = "clock_timestamp()" if self.dialect == "postgresql" else "CURRENT_TIMESTAMP(6)"
        with self._transaction() as connection:
            _, count = self._execute(connection,
                "DELETE FROM selfmemo_vector_sync_outbox WHERE id=%s AND revision=%s "
                "AND claim_owner=%s AND claim_token=%s " + "AND claim_until>" + database_now,
                (item_id, revision, worker_id, fencing_token))
            return count == 1

    def fail_claimed_vector_sync(
        self, item_id: int, revision: int, error: str, *,
        worker_id: str, fencing_token: int,
    ) -> bool:
        database_now = "clock_timestamp()" if self.dialect == "postgresql" else "CURRENT_TIMESTAMP(6)"
        with self._transaction() as connection:
            _, count = self._execute(connection,
                "UPDATE selfmemo_vector_sync_outbox SET attempts=attempts+1, last_error=%s, "
                "updated_at=CURRENT_TIMESTAMP, claim_owner=NULL, claim_until=NULL "
                "WHERE id=%s AND revision=%s AND claim_owner=%s AND claim_token=%s "
                + "AND claim_until>" + database_now,
                (str(error), item_id, revision, worker_id, fencing_token))
            return count == 1

    def complete_vector_sync(self, item_id: int, revision: int) -> bool:
        with self._transaction() as connection:
            _, count = self._execute(connection,
                "DELETE FROM selfmemo_vector_sync_outbox WHERE id=%s AND revision=%s",
                (item_id, revision))
            return count == 1

    def fail_vector_sync(self, item_id: int, revision: int, error: str) -> bool:
        with self._transaction() as connection:
            _, count = self._execute(connection,
                "UPDATE selfmemo_vector_sync_outbox SET attempts=attempts+1, last_error=%s, "
                "updated_at=CURRENT_TIMESTAMP WHERE id=%s AND revision=%s",
                (str(error), item_id, revision))
            return count == 1

    def vector_sync_status(self) -> dict[str, int]:
        def query(connection: Any) -> dict[str, int]:
            rows, _ = self._execute(connection,
                "SELECT COUNT(*) AS pending, COALESCE(SUM(attempts), 0) AS attempts "
                "FROM selfmemo_vector_sync_outbox")
            return {"pending": int(rows[0]["pending"]), "attempts": int(rows[0]["attempts"])}
        return self._read(query)

    def list_document_chunks(self) -> list[Chunk]:
        def query(connection: Any) -> list[Chunk]:
            rows, _ = self._execute(connection,
                "SELECT id, document_id, text, ordinal, metadata_json FROM selfmemo_chunks "
                "ORDER BY document_id, ordinal, id")
            return [Chunk(row["id"], row["document_id"], row["text"], int(row["ordinal"]),
                          json.loads(row["metadata_json"])) for row in rows]
        return self._read(query)

    def get_active_embedding_space(self) -> EmbeddingSpace | None:
        def query(connection: Any) -> EmbeddingSpace | None:
            rows, _ = self._execute(connection,
                "SELECT provider, model, version, dimensions FROM selfmemo_active_embedding_space "
                "WHERE singleton=1")
            if not rows:
                return None
            row = rows[0]
            return EmbeddingSpace(row["provider"], row["model"], row["version"], int(row["dimensions"]))
        return self._read(query)

    def set_active_embedding_space(self, space: EmbeddingSpace) -> None:
        if not isinstance(space, EmbeddingSpace):
            raise TypeError("space must be an EmbeddingSpace")
        values = (1, space.provider, space.model, space.version, space.dimensions)
        if self.dialect == "postgresql":
            sql = ("INSERT INTO selfmemo_active_embedding_space(singleton, provider, model, version, dimensions) "
                   "VALUES (%s, %s, %s, %s, %s) ON CONFLICT(singleton) DO UPDATE SET "
                   "provider=EXCLUDED.provider, model=EXCLUDED.model, version=EXCLUDED.version, "
                   "dimensions=EXCLUDED.dimensions")
        else:
            sql = ("INSERT INTO selfmemo_active_embedding_space(singleton, provider, model, version, dimensions) "
                   "VALUES (%s, %s, %s, %s, %s) ON DUPLICATE KEY UPDATE provider=VALUES(provider), "
                   "model=VALUES(model), version=VALUES(version), dimensions=VALUES(dimensions)")
        with self._transaction() as connection:
            self._execute(connection, sql, values)

    def list_documents(self) -> list[Document]:
        """Return the complete document inventory in deterministic ID order."""
        def query(connection: Any) -> list[Document]:
            rows, _ = self._execute(connection,
                "SELECT id, text, metadata_json FROM selfmemo_documents ORDER BY id")
            return [Document(row["id"], row["text"], json.loads(row["metadata_json"]))
                    for row in rows]
        return self._read(query)

    def list_documents_page(self, *, after_document_id: str | None = None,
                            limit: int = 100) -> list[Document]:
        """Return a bounded document page using the primary-key keyset."""
        if after_document_id is not None and (
            not isinstance(after_document_id, str) or not after_document_id
        ):
            raise ValueError("after_document_id must be a non-empty string or None")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10000:
            raise ValueError("limit must be an integer from 1 to 10000")
        def query(connection: Any) -> list[Document]:
            if after_document_id is None:
                rows, _ = self._execute(connection,
                    f"SELECT id, text, metadata_json FROM selfmemo_documents "
                    f"ORDER BY {self._keyset_column('id')} LIMIT %s", (limit,))
            else:
                rows, _ = self._execute(connection,
                    f"SELECT id, text, metadata_json FROM selfmemo_documents "
                    f"WHERE {self._keyset_column('id')}>{self._keyset_parameter()} "
                    f"ORDER BY {self._keyset_column('id')} LIMIT %s", (after_document_id, limit))
            return [Document(row["id"], row["text"], json.loads(row["metadata_json"]))
                    for row in rows]
        return self._read(query)

    def list_document_chunks_page(self, *, after_chunk_id: str | None = None,
                                  limit: int = 100) -> list[Chunk]:
        """Return a bounded chunk page using the chunk primary-key keyset."""
        if after_chunk_id is not None and (
            not isinstance(after_chunk_id, str) or not after_chunk_id
        ):
            raise ValueError("after_chunk_id must be a non-empty string or None")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10000:
            raise ValueError("limit must be an integer from 1 to 10000")
        def query(connection: Any) -> list[Chunk]:
            if after_chunk_id is None:
                rows, _ = self._execute(connection,
                    f"SELECT id, document_id, text, ordinal, metadata_json FROM selfmemo_chunks "
                    f"ORDER BY {self._keyset_column('id')} LIMIT %s", (limit,))
            else:
                rows, _ = self._execute(connection,
                    f"SELECT id, document_id, text, ordinal, metadata_json FROM selfmemo_chunks "
                    f"WHERE {self._keyset_column('id')}>{self._keyset_parameter()} "
                    f"ORDER BY {self._keyset_column('id')} LIMIT %s", (after_chunk_id, limit))
            return [Chunk(row["id"], row["document_id"], row["text"], int(row["ordinal"]),
                          json.loads(row["metadata_json"])) for row in rows]
        return self._read(query)

    def get_document(self, document_id: str) -> Document | None:
        def query(connection: Any) -> Document | None:
            rows, _ = self._execute(connection,
                "SELECT id, text, metadata_json FROM selfmemo_documents WHERE id=%s", (document_id,))
            if not rows:
                return None
            row = rows[0]
            return Document(row["id"], row["text"], json.loads(row["metadata_json"]))
        return self._read(query)

    def delete_document(self, document_id: str) -> bool:
        with self._transaction() as connection:
            self._execute(connection, "DELETE FROM selfmemo_chunks WHERE document_id=%s", (document_id,))
            _, count = self._execute(connection,
                "DELETE FROM selfmemo_documents WHERE id=%s", (document_id,))
            self._record_replication_change(connection, document_id, "delete", {})
            return count > 0

    def search(self, query: str, *, limit: int = 5) -> list[SearchResult]:
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        terms = [term for term in query.split() if term]
        if not terms:
            return []
        clauses = " AND ".join("LOWER(text) LIKE LOWER(%s) ESCAPE '!'" for _ in terms)
        patterns = tuple("%" + term.replace("!", "!!").replace("%", "!%").replace("_", "!_") + "%"
                         for term in terms)
        score_terms = " + ".join(
            "CASE WHEN LOWER(text) LIKE LOWER(%s) ESCAPE '!' THEN 1 ELSE 0 END"
            for _ in terms)
        sql = ("SELECT id AS chunk_id, document_id, text, metadata_json, "
               f"({score_terms}) AS match_score FROM selfmemo_chunks "
               f"WHERE {clauses} ORDER BY match_score DESC, document_id, ordinal, id LIMIT %s")

        def query_rows(connection: Any) -> list[SearchResult]:
            rows, _ = self._execute(connection, sql, (*patterns, *patterns, limit))
            return [SearchResult(
                document_id=row["document_id"], chunk_id=row["chunk_id"], text=row["text"],
                score=float(row["match_score"]) / len(terms),
                metadata=json.loads(row["metadata_json"]), source=f"{self.dialect}-like")
                for row in rows]
        return self._read(query_rows)

    def _replication_sync_key(self, target_backend_id: str, document_id: str) -> str:
        return hashlib.sha256((target_backend_id + "\\0" + document_id).encode("utf-8")).hexdigest()

    def _enqueue_replication(self, connection: Any, target_backend_id: str,
                             document_id: str, operation: str,
                             payload: dict[str, object]) -> tuple[int, int]:
        key = self._replication_sync_key(target_backend_id, document_id)
        encoded = json.dumps(payload, ensure_ascii=False)
        values = (key, target_backend_id, document_id, operation, encoded)
        if self.dialect == "postgresql":
            sql = ("INSERT INTO selfmemo_replication_outbox(sync_key, target_backend_id, document_id, operation, payload_json) "
                   "VALUES (%s, %s, %s, %s, %s) ON CONFLICT(sync_key) DO UPDATE SET "
                   "operation=EXCLUDED.operation, payload_json=EXCLUDED.payload_json, "
                   "revision=selfmemo_replication_outbox.revision+1, attempts=0, last_error=NULL, updated_at=CURRENT_TIMESTAMP")
        else:
            sql = ("INSERT INTO selfmemo_replication_outbox(sync_key, target_backend_id, document_id, operation, payload_json) "
                   "VALUES (%s, %s, %s, %s, %s) ON DUPLICATE KEY UPDATE operation=VALUES(operation), "
                   "payload_json=VALUES(payload_json), revision=revision+1, attempts=0, last_error=NULL, updated_at=CURRENT_TIMESTAMP")
        self._execute(connection, sql, values)
        rows, _ = self._execute(connection,
            "SELECT id, revision FROM selfmemo_replication_outbox WHERE sync_key=%s", (key,))
        return int(rows[0]["id"]), int(rows[0]["revision"])

    def upsert_document_with_replication_outbox(
        self, document: Document, chunks: Sequence[Chunk], target_backend_ids: Sequence[str],
    ) -> list[tuple[str, int, int]]:
        prepared = self._validate_chunks(document, chunks)
        if isinstance(target_backend_ids, (str, bytes)) or not isinstance(target_backend_ids, Sequence):
            raise TypeError("target_backend_ids must be a sequence of backend IDs")
        if any(not isinstance(item, str) or not item.strip() for item in target_backend_ids):
            raise ValueError("target_backend_ids must contain non-empty backend IDs")
        targets = list(dict.fromkeys(target_backend_ids))
        if not targets:
            raise ValueError("target_backend_ids must contain non-empty backend IDs")
        payload = {
            "document": {"id": document.id, "text": document.text, "metadata": document.metadata},
            "chunks": [{"id": item.id, "document_id": item.document_id, "text": item.text,
                        "ordinal": item.ordinal, "metadata": item.metadata} for item in prepared],
        }
        with self._transaction() as connection:
            self._write_document(connection, document, prepared)
            self._record_replication_change(connection, document.id, "upsert", payload)
            return [(target, *self._enqueue_replication(connection, target, document.id, "upsert", payload))
                    for target in targets]

    def delete_document_with_replication_outbox(
        self, document_id: str, target_backend_ids: Sequence[str],
    ) -> tuple[bool, list[tuple[str, int, int]]]:
        if not isinstance(document_id, str) or not document_id:
            raise ValueError("document_id must be a non-empty string")
        if isinstance(target_backend_ids, (str, bytes)) or not isinstance(target_backend_ids, Sequence):
            raise TypeError("target_backend_ids must be a sequence of backend IDs")
        if any(not isinstance(item, str) or not item.strip() for item in target_backend_ids):
            raise ValueError("target_backend_ids must contain non-empty backend IDs")
        targets = list(dict.fromkeys(target_backend_ids))
        if not targets:
            raise ValueError("target_backend_ids must contain non-empty backend IDs")
        with self._transaction() as connection:
            self._execute(connection, "DELETE FROM selfmemo_chunks WHERE document_id=%s", (document_id,))
            _, count = self._execute(connection, "DELETE FROM selfmemo_documents WHERE id=%s", (document_id,))
            self._record_replication_change(connection, document_id, "delete", {})
            pending = [(target, *self._enqueue_replication(connection, target, document_id, "delete", {}))
                       for target in targets]
            return count > 0, pending

    def pending_replication(self, *, limit: int = 100,
                            target_backend_id: str | None = None) -> list[dict[str, object]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        def query(connection: Any) -> list[dict[str, object]]:
            sql = ("SELECT id, target_backend_id, document_id, operation, payload_json, "
                   "revision, attempts, last_error FROM selfmemo_replication_outbox")
            params: tuple[Any, ...] = ()
            if target_backend_id is not None:
                sql += " WHERE target_backend_id=%s"
                params = (target_backend_id,)
            sql += " ORDER BY updated_at, id LIMIT %s"
            rows, _ = self._execute(connection, sql, (*params, limit))
            return [{"id": int(row["id"]), "target_backend_id": row["target_backend_id"],
                     "document_id": row["document_id"], "operation": row["operation"],
                     "payload": json.loads(row["payload_json"]), "revision": int(row["revision"]),
                     "attempts": int(row["attempts"]), "last_error": row["last_error"]}
                    for row in rows]
        return self._read(query)

    def complete_replication(self, item_id: int, revision: int) -> bool:
        with self._transaction() as connection:
            _, count = self._execute(connection,
                "DELETE FROM selfmemo_replication_outbox WHERE id=%s AND revision=%s", (item_id, revision))
            return count == 1

    def complete_replication_batch(
        self, items: Sequence[tuple[int, int]],
    ) -> int:
        """Acknowledge a bounded set of matching outbox revisions in one transaction."""
        if isinstance(items, (str, bytes)) or not isinstance(items, Sequence):
            raise TypeError("items must be a sequence of (item_id, revision) pairs")
        if not 1 <= len(items) <= 256:
            raise ValueError("items must contain between 1 and 256 entries")
        normalized = []
        for item in items:
            if (not isinstance(item, (tuple, list)) or len(item) != 2
                    or any(isinstance(value, bool) or not isinstance(value, int) or value <= 0
                           for value in item)):
                raise ValueError("each item must contain positive integer item_id and revision values")
            normalized.append((item[0], item[1]))
        if len({item_id for item_id, _ in normalized}) != len(normalized):
            raise ValueError("items must not contain duplicate item IDs")
        values = ", ".join(["(%s, %s)"] * len(normalized))
        params = tuple(value for item in normalized for value in item)
        with self._transaction() as connection:
            _, count = self._execute(
                connection,
                f"DELETE FROM selfmemo_replication_outbox WHERE (id, revision) IN ({values})",
                params,
            )
            return count

    def fail_replication(self, item_id: int, revision: int, error: str) -> bool:
        with self._transaction() as connection:
            _, count = self._execute(connection,
                "UPDATE selfmemo_replication_outbox SET attempts=attempts+1, last_error=%s, "
                "updated_at=CURRENT_TIMESTAMP WHERE id=%s AND revision=%s", (str(error), item_id, revision))
            return count == 1

    def _lock_replication_fence(self, connection: Any, replication_group: str) -> int:
        if self.dialect == "postgresql":
            self._execute(connection,
                "INSERT INTO selfmemo_replication_fences(replication_group, fencing_token) "
                "VALUES (%s, 0) ON CONFLICT(replication_group) DO NOTHING", (replication_group,))
        else:
            self._execute(connection,
                "INSERT IGNORE INTO selfmemo_replication_fences(replication_group, fencing_token) "
                "VALUES (%s, 0)", (replication_group,))
        rows, _ = self._execute(connection,
            "SELECT fencing_token FROM selfmemo_replication_fences "
            "WHERE replication_group=%s FOR UPDATE", (replication_group,))
        if not rows:
            raise RuntimeError("replication fence row disappeared while locked")
        return int(rows[0]["fencing_token"])

    def advance_replication_fence(self, replication_group: str, fencing_token: int) -> bool:
        """Persist a newly acquired worker token before it processes any outbox item."""
        if not isinstance(replication_group, str) or not replication_group.strip() or len(replication_group) > 255:
            raise ValueError("replication_group must be a non-empty string of at most 255 characters")
        if isinstance(fencing_token, bool) or not isinstance(fencing_token, int) or fencing_token <= 0:
            raise ValueError("fencing_token must be a positive integer")
        group = replication_group.strip()
        with self._transaction() as connection:
            current = self._lock_replication_fence(connection, group)
            if fencing_token < current:
                return False
            if fencing_token > current:
                self._execute(connection,
                    "UPDATE selfmemo_replication_fences SET fencing_token=%s WHERE replication_group=%s",
                    (fencing_token, group))
            return True

    def _prepare_replication_mutation(
        self, document_id: str, operation: str, payload: dict[str, object],
    ) -> tuple[str, str, Document | None, list[Chunk]]:
        if not isinstance(document_id, str) or not document_id:
            raise ValueError("document_id must be a non-empty string")
        if not isinstance(operation, str) or operation not in {"upsert", "delete"}:
            raise ValueError("operation must be 'upsert' or 'delete'")
        if not isinstance(payload, dict):
            raise TypeError("payload must be a dictionary")
        if operation == "delete":
            if payload:
                raise ValueError("delete payload must be empty")
            return document_id, operation, None, []
        raw_doc = payload.get("document")
        raw_chunks = payload.get("chunks")
        if not isinstance(raw_doc, dict) or raw_doc.get("id") != document_id:
            raise ValueError("upsert payload document ID does not match document_id")
        if not isinstance(raw_chunks, list):
            raise ValueError("upsert payload chunks must be a list")
        document = Document(raw_doc["id"], raw_doc["text"], raw_doc.get("metadata", {}))
        chunks = [Chunk(
            raw["id"], raw["document_id"], raw["text"], raw["ordinal"],
            raw.get("metadata", {}),
        ) for raw in raw_chunks]
        prepared = self._validate_chunks(document, chunks)
        return document_id, operation, document, prepared

    def _apply_prepared_replication_mutation(
        self, connection: Any,
        mutation: tuple[str, str, Document | None, list[Chunk]],
    ) -> None:
        document_id, operation, document, chunks = mutation
        if operation == "delete":
            self._execute(connection, "DELETE FROM selfmemo_chunks WHERE document_id=%s", (document_id,))
            self._execute(connection, "DELETE FROM selfmemo_documents WHERE id=%s", (document_id,))
        else:
            if document is None:
                raise RuntimeError("prepared upsert is missing its document")
            self._write_document(connection, document, chunks)

    def apply_replication_fenced(
        self, replication_group: str, fencing_token: int, document_id: str,
        operation: str, payload: dict[str, object],
    ) -> bool:
        """Atomically validate the fencing token and apply one replica mutation."""
        if not isinstance(replication_group, str) or not replication_group.strip() or len(replication_group) > 255:
            raise ValueError("replication_group must be a non-empty string of at most 255 characters")
        if isinstance(fencing_token, bool) or not isinstance(fencing_token, int) or fencing_token <= 0:
            raise ValueError("fencing_token must be a positive integer")
        mutation = self._prepare_replication_mutation(document_id, operation, payload)
        group = replication_group.strip()
        with self._transaction() as connection:
            current = self._lock_replication_fence(connection, group)
            if fencing_token < current:
                raise StaleReplicationTokenError(
                    f"stale fencing token {fencing_token}; replica has accepted token {current}"
                )
            if fencing_token > current:
                self._execute(connection,
                    "UPDATE selfmemo_replication_fences SET fencing_token=%s WHERE replication_group=%s",
                    (fencing_token, group))
            self._apply_prepared_replication_mutation(connection, mutation)
            return True

    def apply_replication_fenced_batch(
        self, replication_group: str, fencing_token: int,
        mutations: Sequence[tuple[str, str, dict[str, object]]],
    ) -> bool:
        """Atomically apply ordered replica mutations while locking the fence once.

        The batch is all-or-nothing. Callers may safely replay it after an
        ambiguous commit because each document upsert/delete is idempotent.
        """
        if not isinstance(replication_group, str) or not replication_group.strip() or len(replication_group) > 255:
            raise ValueError("replication_group must be a non-empty string of at most 255 characters")
        if isinstance(fencing_token, bool) or not isinstance(fencing_token, int) or fencing_token <= 0:
            raise ValueError("fencing_token must be a positive integer")
        if isinstance(mutations, (str, bytes)) or not isinstance(mutations, Sequence):
            raise TypeError("mutations must be a sequence")
        if not 1 <= len(mutations) <= 256:
            raise ValueError("mutations must contain between 1 and 256 entries")
        prepared = []
        for mutation in mutations:
            if not isinstance(mutation, (tuple, list)) or len(mutation) != 3:
                raise ValueError("each mutation must contain document_id, operation, and payload")
            document_id, operation, payload = mutation
            prepared.append(self._prepare_replication_mutation(document_id, operation, payload))
        group = replication_group.strip()
        with self._transaction() as connection:
            current = self._lock_replication_fence(connection, group)
            if fencing_token < current:
                raise StaleReplicationTokenError(
                    f"stale fencing token {fencing_token}; replica has accepted token {current}"
                )
            if fencing_token > current:
                self._execute(connection,
                    "UPDATE selfmemo_replication_fences SET fencing_token=%s WHERE replication_group=%s",
                    (fencing_token, group))
            for mutation in prepared:
                self._apply_prepared_replication_mutation(connection, mutation)
            return True

    def _accept_bootstrap_fence(self, connection: Any, replication_group: str,
                                 fencing_token: int) -> None:
        if (not isinstance(replication_group, str) or not replication_group.strip()
                or len(replication_group) > 255):
            raise ValueError("replication_group must be a non-empty string of at most 255 characters")
        if isinstance(fencing_token, bool) or not isinstance(fencing_token, int) or fencing_token <= 0:
            raise ValueError("fencing_token must be a positive integer")
        replication_group = replication_group.strip()
        current = self._lock_replication_fence(connection, replication_group)
        if fencing_token < current:
            raise StaleReplicationTokenError(
                f"stale fencing token {fencing_token}; replica has accepted token {current}"
            )
        if fencing_token > current:
            self._execute(connection,
                "UPDATE selfmemo_replication_fences SET fencing_token=%s WHERE replication_group=%s",
                (fencing_token, replication_group))

    def stage_replication_bootstrap_documents_fenced(
        self, replication_group: str, fencing_token: int, run_id: str,
        documents: Sequence[Document],
    ) -> int:
        page = list(documents)
        if not isinstance(run_id, str) or not run_id.strip() or len(run_id) > 64:
            raise ValueError("run_id must be a non-empty string of at most 64 characters")
        if any(not isinstance(item, Document) for item in page):
            raise TypeError("documents must contain only Document instances")
        ids = [item.id for item in page]
        if len(ids) != len(set(ids)):
            raise ValueError("document page IDs must be unique")
        with self._transaction() as connection:
            self._accept_bootstrap_fence(connection, replication_group, fencing_token)
            for document in page:
                if self.dialect == "postgresql":
                    sql = ("INSERT INTO selfmemo_replication_bootstrap_target_documents "
                           "(run_id, document_id, text, metadata_json) VALUES (%s, %s, %s, %s) "
                           "ON CONFLICT(run_id, document_id) DO UPDATE SET "
                           "text=EXCLUDED.text, metadata_json=EXCLUDED.metadata_json")
                else:
                    sql = ("INSERT INTO selfmemo_replication_bootstrap_target_documents "
                           "(run_id, document_id, text, metadata_json) VALUES (%s, %s, %s, %s) "
                           "ON DUPLICATE KEY UPDATE text=VALUES(text), metadata_json=VALUES(metadata_json)")
                self._execute(connection, sql, (run_id.strip(), document.id, document.text,
                    json.dumps(document.metadata, ensure_ascii=False)))
            return len(page)

    def stage_replication_bootstrap_chunks_fenced(
        self, replication_group: str, fencing_token: int, run_id: str,
        chunks: Sequence[Chunk],
    ) -> int:
        page = list(chunks)
        if not isinstance(run_id, str) or not run_id.strip() or len(run_id) > 64:
            raise ValueError("run_id must be a non-empty string of at most 64 characters")
        if any(not isinstance(item, Chunk) for item in page):
            raise TypeError("chunks must contain only Chunk instances")
        ids = [item.id for item in page]
        if len(ids) != len(set(ids)):
            raise ValueError("chunk page IDs must be unique")
        with self._transaction() as connection:
            self._accept_bootstrap_fence(connection, replication_group, fencing_token)
            for chunk in page:
                if self.dialect == "postgresql":
                    sql = ("INSERT INTO selfmemo_replication_bootstrap_target_chunks "
                           "(run_id, chunk_id, document_id, text, ordinal, metadata_json) "
                           "VALUES (%s, %s, %s, %s, %s, %s) "
                           "ON CONFLICT(run_id, chunk_id) DO UPDATE SET "
                           "document_id=EXCLUDED.document_id, text=EXCLUDED.text, "
                           "ordinal=EXCLUDED.ordinal, metadata_json=EXCLUDED.metadata_json")
                else:
                    sql = ("INSERT INTO selfmemo_replication_bootstrap_target_chunks "
                           "(run_id, chunk_id, document_id, text, ordinal, metadata_json) "
                           "VALUES (%s, %s, %s, %s, %s, %s) "
                           "ON DUPLICATE KEY UPDATE document_id=VALUES(document_id), "
                           "text=VALUES(text), ordinal=VALUES(ordinal), metadata_json=VALUES(metadata_json)")
                self._execute(connection, sql, (run_id.strip(), chunk.id, chunk.document_id,
                    chunk.text, chunk.ordinal, json.dumps(chunk.metadata, ensure_ascii=False)))
            return len(page)

    def list_replication_bootstrap_target_documents_page(
        self, run_id: str, *, after_document_id: str | None = None, limit: int = 100,
    ) -> list[Document]:
        if not isinstance(run_id, str) or not run_id.strip() or len(run_id) > 64:
            raise ValueError("run_id must be a non-empty string of at most 64 characters")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10000:
            raise ValueError("limit must be an integer from 1 to 10000")
        def query(connection: Any) -> list[Document]:
            if after_document_id is None:
                rows, _ = self._execute(connection,
                    f"SELECT document_id, text, metadata_json "
                    f"FROM selfmemo_replication_bootstrap_target_documents "
                    f"WHERE run_id=%s ORDER BY {self._keyset_column('document_id')} LIMIT %s", (run_id.strip(), limit))
            else:
                rows, _ = self._execute(connection,
                    f"SELECT document_id, text, metadata_json "
                    f"FROM selfmemo_replication_bootstrap_target_documents "
                    f"WHERE run_id=%s AND {self._keyset_column('document_id')}>{self._keyset_parameter()} "
                    f"ORDER BY {self._keyset_column('document_id')} LIMIT %s",
                    (run_id.strip(), after_document_id, limit))
            return [Document(row["document_id"], row["text"], json.loads(row["metadata_json"]))
                    for row in rows]
        return self._read(query)

    def list_replication_bootstrap_target_chunks_page(
        self, run_id: str, *, after_chunk_id: str | None = None, limit: int = 100,
    ) -> list[Chunk]:
        if not isinstance(run_id, str) or not run_id.strip() or len(run_id) > 64:
            raise ValueError("run_id must be a non-empty string of at most 64 characters")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10000:
            raise ValueError("limit must be an integer from 1 to 10000")
        def query(connection: Any) -> list[Chunk]:
            if after_chunk_id is None:
                rows, _ = self._execute(connection,
                    f"SELECT chunk_id, document_id, text, ordinal, metadata_json "
                    f"FROM selfmemo_replication_bootstrap_target_chunks "
                    f"WHERE run_id=%s ORDER BY {self._keyset_column('chunk_id')} LIMIT %s", (run_id.strip(), limit))
            else:
                rows, _ = self._execute(connection,
                    f"SELECT chunk_id, document_id, text, ordinal, metadata_json "
                    f"FROM selfmemo_replication_bootstrap_target_chunks "
                    f"WHERE run_id=%s AND {self._keyset_column('chunk_id')}>{self._keyset_parameter()} "
                    f"ORDER BY {self._keyset_column('chunk_id')} LIMIT %s",
                    (run_id.strip(), after_chunk_id, limit))
            return [Chunk(row["chunk_id"], row["document_id"], row["text"], int(row["ordinal"]),
                          json.loads(row["metadata_json"])) for row in rows]
        return self._read(query)

    def begin_replication_bootstrap_document_fenced(
        self, replication_group: str, fencing_token: int, run_id: str,
        document_id: str, operation: str, payload: dict[str, object] | None = None,
    ) -> bool:
        if not isinstance(run_id, str) or not run_id.strip() or len(run_id) > 64:
            raise ValueError("run_id must be a non-empty string of at most 64 characters")
        if not isinstance(document_id, str) or not document_id:
            raise ValueError("document_id must be a non-empty string")
        if operation not in {"upsert", "delete"}:
            raise ValueError("operation must be 'upsert' or 'delete'")
        if not isinstance(payload, dict) and payload is not None:
            raise TypeError("payload must be a dictionary or None")
        if operation == "delete" and payload:
            raise ValueError("bootstrap delete payload must be empty")
        with self._transaction() as connection:
            self._accept_bootstrap_fence(connection, replication_group, fencing_token)
            self._execute(connection,
                "DELETE FROM selfmemo_replication_bootstrap_target_chunks "
                "WHERE run_id=%s AND document_id=%s", (run_id.strip(), document_id))
            if operation == "delete":
                self._execute(connection,
                    "DELETE FROM selfmemo_replication_bootstrap_target_documents "
                    "WHERE run_id=%s AND document_id=%s", (run_id.strip(), document_id))
                self._execute(connection, "DELETE FROM selfmemo_chunks WHERE document_id=%s", (document_id,))
                self._execute(connection, "DELETE FROM selfmemo_documents WHERE id=%s", (document_id,))
                return True
            raw_document = (payload or {}).get("document")
            if not isinstance(raw_document, dict) or raw_document.get("id") != document_id:
                raise ValueError("bootstrap upsert payload document ID does not match")
            document = Document(raw_document["id"], raw_document["text"],
                                raw_document.get("metadata", {}))
            if self.dialect == "postgresql":
                sql = ("INSERT INTO selfmemo_replication_bootstrap_target_documents "
                       "(run_id, document_id, text, metadata_json) VALUES (%s, %s, %s, %s) "
                       "ON CONFLICT(run_id, document_id) DO UPDATE SET "
                       "text=EXCLUDED.text, metadata_json=EXCLUDED.metadata_json")
            else:
                sql = ("INSERT INTO selfmemo_replication_bootstrap_target_documents "
                       "(run_id, document_id, text, metadata_json) VALUES (%s, %s, %s, %s) "
                       "ON DUPLICATE KEY UPDATE text=VALUES(text), metadata_json=VALUES(metadata_json)")
            self._execute(connection, sql, (run_id.strip(), document.id, document.text,
                json.dumps(document.metadata, ensure_ascii=False)))
            return True

    def finalize_replication_bootstrap_document_fenced(
        self, replication_group: str, fencing_token: int, run_id: str, document_id: str,
    ) -> bool:
        if not isinstance(run_id, str) or not run_id.strip() or len(run_id) > 64:
            raise ValueError("run_id must be a non-empty string of at most 64 characters")
        if not isinstance(document_id, str) or not document_id:
            raise ValueError("document_id must be a non-empty string")
        with self._transaction() as connection:
            self._accept_bootstrap_fence(connection, replication_group, fencing_token)
            rows, _ = self._execute(connection,
                "SELECT text, metadata_json FROM selfmemo_replication_bootstrap_target_documents "
                "WHERE run_id=%s AND document_id=%s", (run_id.strip(), document_id))
            if not rows:
                raise RuntimeError("bootstrap target document staging row is missing")
            document = Document(document_id, rows[0]["text"], json.loads(rows[0]["metadata_json"]))
            self._execute(connection, self._upsert_document_sql(), (
                document.id, document.text, json.dumps(document.metadata, ensure_ascii=False)))
            # Resolve globally unique chunk-ID conflicts only inside the same
            # transaction that publishes this document. Staging must not mutate
            # the live replica before the replacement is ready to commit.
            self._execute(connection,
                "DELETE FROM selfmemo_chunks WHERE id IN ("
                "SELECT chunk_id FROM selfmemo_replication_bootstrap_target_chunks "
                "WHERE run_id=%s AND document_id=%s) AND document_id<>%s",
                (run_id.strip(), document_id, document_id))
            self._execute(connection, "DELETE FROM selfmemo_chunks WHERE document_id=%s", (document_id,))
            self._execute(connection,
                "INSERT INTO selfmemo_chunks(id, document_id, text, ordinal, metadata_json) "
                "SELECT chunk_id, document_id, text, ordinal, metadata_json "
                "FROM selfmemo_replication_bootstrap_target_chunks "
                "WHERE run_id=%s AND document_id=%s", (run_id.strip(), document_id))
            return True

    def delete_replication_bootstrap_orphan_page_fenced(
        self, replication_group: str, fencing_token: int, run_id: str,
        *, after_document_id: str | None = None, limit: int = 100,
    ) -> dict[str, object]:
        if not isinstance(run_id, str) or not run_id.strip() or len(run_id) > 64:
            raise ValueError("run_id must be a non-empty string of at most 64 characters")
        if after_document_id is not None and (
            not isinstance(after_document_id, str) or not after_document_id
        ):
            raise ValueError("after_document_id must be a non-empty string or None")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10000:
            raise ValueError("limit must be an integer from 1 to 10000")
        with self._transaction() as connection:
            self._accept_bootstrap_fence(connection, replication_group, fencing_token)
            if after_document_id is None:
                rows, _ = self._execute(connection,
                    f"SELECT id FROM selfmemo_documents ORDER BY {self._keyset_column('id')} LIMIT %s", (limit,))
            else:
                rows, _ = self._execute(connection,
                    f"SELECT id FROM selfmemo_documents WHERE {self._keyset_column('id')}>{self._keyset_parameter()} "
                    f"ORDER BY {self._keyset_column('id')} LIMIT %s", (after_document_id, limit))
            deleted = []
            for row in rows:
                document_id = row["id"]
                staged, _ = self._execute(connection,
                    "SELECT 1 AS present FROM selfmemo_replication_bootstrap_target_documents "
                    "WHERE run_id=%s AND document_id=%s", (run_id.strip(), document_id))
                if not staged:
                    self._execute(connection,
                        "DELETE FROM selfmemo_chunks WHERE document_id=%s", (document_id,))
                    self._execute(connection,
                        "DELETE FROM selfmemo_documents WHERE id=%s", (document_id,))
                    deleted.append(document_id)
            return {
                "next_cursor": rows[-1]["id"] if rows else after_document_id,
                "complete": len(rows) < limit,
                "deleted_document_ids": deleted,
                "scanned": len(rows),
            }

    def clear_replication_bootstrap_target_staging_fenced(
        self, replication_group: str, fencing_token: int, run_id: str,
    ) -> None:
        """Clear only this run's replica staging rows before a bounded rebuild."""
        if not isinstance(run_id, str) or not run_id.strip() or len(run_id) > 64:
            raise ValueError("run_id must be a non-empty string of at most 64 characters")
        with self._transaction() as connection:
            self._accept_bootstrap_fence(connection, replication_group, fencing_token)
            self._execute(connection,
                "DELETE FROM selfmemo_replication_bootstrap_target_chunks WHERE run_id=%s",
                (run_id.strip(),))
            self._execute(connection,
                "DELETE FROM selfmemo_replication_bootstrap_target_documents WHERE run_id=%s",
                (run_id.strip(),))

    def repair_replication_bootstrap_chunk_drift_fenced(
        self, replication_group: str, fencing_token: int, run_id: str,
    ) -> int:
        """Remove replica chunks not byte-for-byte represented by expected target staging."""
        if not isinstance(run_id, str) or not run_id.strip() or len(run_id) > 64:
            raise ValueError("run_id must be a non-empty string of at most 64 characters")
        text_equal = (
            "selfmemo_chunks.text=s.text" if self.dialect == "postgresql"
            else "BINARY selfmemo_chunks.text=BINARY s.text"
        )
        metadata_equal = (
            "selfmemo_chunks.metadata_json=s.metadata_json" if self.dialect == "postgresql"
            else "BINARY selfmemo_chunks.metadata_json=BINARY s.metadata_json"
        )
        with self._transaction() as connection:
            self._accept_bootstrap_fence(connection, replication_group, fencing_token)
            _, deleted = self._execute(connection,
                "DELETE FROM selfmemo_chunks WHERE NOT EXISTS ("
                "SELECT 1 FROM selfmemo_replication_bootstrap_target_chunks s "
                "WHERE s.run_id=%s AND s.chunk_id=selfmemo_chunks.id "
                "AND s.document_id=selfmemo_chunks.document_id "
                f"AND {text_equal} AND selfmemo_chunks.ordinal=s.ordinal AND {metadata_equal})",
                (run_id.strip(),))
            return max(0, deleted)

    def audit_replication_bootstrap_staging_fenced(
        self, replication_group: str, fencing_token: int, run_id: str,
    ) -> dict[str, object]:
        """Compare replica corpus to its SQL-staged bootstrap expectation without full scans in memory."""
        if not isinstance(run_id, str) or not run_id.strip() or len(run_id) > 64:
            raise ValueError("run_id must be a non-empty string of at most 64 characters")
        text_difference = "d.text<>s.text" if self.dialect == "postgresql" else "BINARY d.text<>BINARY s.text"
        metadata_difference = (
            "d.metadata_json<>s.metadata_json" if self.dialect == "postgresql"
            else "BINARY d.metadata_json<>BINARY s.metadata_json"
        )
        chunk_document_difference = "c.document_id<>s.document_id"
        chunk_text_difference = (
            "c.text<>s.text" if self.dialect == "postgresql"
            else "BINARY c.text<>BINARY s.text"
        )
        chunk_metadata_difference = (
            "c.metadata_json<>s.metadata_json" if self.dialect == "postgresql"
            else "BINARY c.metadata_json<>BINARY s.metadata_json"
        )
        checks = {
            "missing_documents": (
                "SELECT COUNT(*) AS total FROM selfmemo_replication_bootstrap_target_documents s "
                "LEFT JOIN selfmemo_documents d ON d.id=s.document_id "
                "WHERE s.run_id=%s AND d.id IS NULL"),
            "orphan_documents": (
                "SELECT COUNT(*) AS total FROM selfmemo_documents d "
                "LEFT JOIN selfmemo_replication_bootstrap_target_documents s "
                "ON s.run_id=%s AND s.document_id=d.id WHERE s.document_id IS NULL"),
            "mismatched_documents": (
                "SELECT COUNT(*) AS total FROM selfmemo_replication_bootstrap_target_documents s "
                "JOIN selfmemo_documents d ON d.id=s.document_id WHERE s.run_id=%s "
                f"AND ({text_difference} OR {metadata_difference})"),
            "missing_chunks": (
                "SELECT COUNT(*) AS total FROM selfmemo_replication_bootstrap_target_chunks s "
                "LEFT JOIN selfmemo_chunks c ON c.id=s.chunk_id "
                "WHERE s.run_id=%s AND c.id IS NULL"),
            "orphan_chunks": (
                "SELECT COUNT(*) AS total FROM selfmemo_chunks c "
                "LEFT JOIN selfmemo_replication_bootstrap_target_chunks s "
                "ON s.run_id=%s AND s.chunk_id=c.id WHERE s.chunk_id IS NULL"),
            "mismatched_chunks": (
                "SELECT COUNT(*) AS total FROM selfmemo_replication_bootstrap_target_chunks s "
                "JOIN selfmemo_chunks c ON c.id=s.chunk_id WHERE s.run_id=%s AND "
                f"({chunk_document_difference} OR {chunk_text_difference} "
                f"OR c.ordinal<>s.ordinal OR {chunk_metadata_difference})"),
            "dangling_staged_chunks": (
                "SELECT COUNT(*) AS total FROM selfmemo_replication_bootstrap_target_chunks c "
                "LEFT JOIN selfmemo_replication_bootstrap_target_documents d "
                "ON d.run_id=c.run_id AND d.document_id=c.document_id "
                "WHERE c.run_id=%s AND d.document_id IS NULL"),
            "dangling_replica_chunks": (
                "SELECT COUNT(*) AS total FROM selfmemo_chunks c "
                "LEFT JOIN selfmemo_documents d ON d.id=c.document_id WHERE d.id IS NULL"),
        }
        with self._transaction() as connection:
            self._accept_bootstrap_fence(connection, replication_group, fencing_token)
            counts = {}
            for name, sql in checks.items():
                params = () if name == "dangling_replica_chunks" else (run_id.strip(),)
                rows, _ = self._execute(connection, sql, params)
                counts[name] = int(rows[0]["total"])
            return {"consistent": not any(counts.values()), **counts}

    def replication_status(self, *, target_backend_id: str | None = None) -> list[dict[str, object]]:
        """Return per-target backlog and oldest-pending age from the SQL server clock."""
        age_expr = (
            "EXTRACT(EPOCH FROM (CURRENT_TIMESTAMP - MIN(created_at)))"
            if self.dialect == "postgresql"
            else "TIMESTAMPDIFF(MICROSECOND, MIN(created_at), CURRENT_TIMESTAMP(6)) / 1000000.0"
        )
        def query(connection: Any) -> list[dict[str, object]]:
            sql = (
                "SELECT target_backend_id, COUNT(*) AS pending_count, "
                "SUM(CASE WHEN last_error IS NOT NULL THEN 1 ELSE 0 END) AS failed_count, "
                "MAX(attempts) AS max_attempts, " + age_expr + " AS oldest_pending_age_seconds "
                "FROM selfmemo_replication_outbox"
            )
            params: tuple[Any, ...] = ()
            if target_backend_id is not None:
                sql += " WHERE target_backend_id=%s"
                params = (target_backend_id,)
            sql += " GROUP BY target_backend_id ORDER BY target_backend_id"
            rows, _ = self._execute(connection, sql, params)
            return [{
                "target_backend_id": row["target_backend_id"],
                "pending_count": int(row["pending_count"]),
                "failed_count": int(row["failed_count"] or 0),
                "max_attempts": int(row["max_attempts"] or 0),
                "oldest_pending_age_seconds": max(0.0, float(row["oldest_pending_age_seconds"] or 0.0)),
            } for row in rows]
        return self._read(query)

    def search_native(self, query: str, *, limit: int = 5) -> list[SearchResult]:
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        if not query.strip():
            return []
        if not self.enable_native_fts:
            raise RuntimeError("native full-text search is disabled for this SQL provider")
        if self.dialect == "postgresql":
            sql = ("SELECT id AS chunk_id, document_id, text, metadata_json, "
                   "ts_rank(to_tsvector('simple', text), plainto_tsquery('simple', %s)) AS match_score "
                   "FROM selfmemo_chunks WHERE to_tsvector('simple', text) @@ "
                   "plainto_tsquery('simple', %s) ORDER BY match_score DESC, document_id, ordinal, id LIMIT %s")
        else:
            sql = ("SELECT id AS chunk_id, document_id, text, metadata_json, "
                   "MATCH(text) AGAINST (%s IN NATURAL LANGUAGE MODE) AS match_score "
                   "FROM selfmemo_chunks WHERE MATCH(text) AGAINST (%s IN NATURAL LANGUAGE MODE) "
                   "ORDER BY match_score DESC, document_id, ordinal, id LIMIT %s")
        def query_rows(connection: Any) -> list[SearchResult]:
            rows, _ = self._execute(connection, sql, (query, query, limit))
            return [SearchResult(document_id=row["document_id"], chunk_id=row["chunk_id"], text=row["text"],
                score=float(row["match_score"]), metadata=json.loads(row["metadata_json"]),
                source=f"{self.dialect}-fulltext") for row in rows]
        return self._read(query_rows)

    def acquire_coordination_lease(
        self, lease_name: str, owner_id: str, *, ttl_seconds: float,
    ) -> dict[str, object] | None:
        """Acquire/renew a lease atomically using the database server clock.

        The fencing token increases whenever an expired lease changes owner.
        Callers must persist/check that token at the protected resource; a
        lease alone cannot fence systems that ignore it.
        """
        if not isinstance(lease_name, str) or not lease_name.strip() or len(lease_name) > 255:
            raise ValueError("lease_name must be a non-empty string of at most 255 characters")
        if not isinstance(owner_id, str) or not owner_id.strip() or len(owner_id) > 255:
            raise ValueError("owner_id must be a non-empty string of at most 255 characters")
        self._validate_timeout(ttl_seconds)
        lease_name, owner_id = lease_name.strip(), owner_id.strip()
        if self.dialect == "postgresql":
            insert = (
                "INSERT INTO selfmemo_coordination_leases(lease_name, owner_id, lease_until, fencing_token) "
                "VALUES (%s, '', clock_timestamp(), 0) ON CONFLICT(lease_name) DO NOTHING"
            )
            expiry = "clock_timestamp() + (%s * INTERVAL '1 second')"
        else:
            insert = (
                "INSERT IGNORE INTO selfmemo_coordination_leases(lease_name, owner_id, lease_until, fencing_token) "
                "VALUES (%s, '', CURRENT_TIMESTAMP(6), 0)"
            )
            expiry = "DATE_ADD(CURRENT_TIMESTAMP(6), INTERVAL %s SECOND)"
        def acquire_once() -> dict[str, object] | None:
            with self._transaction() as connection:
                self._execute(connection, insert, (lease_name,))
                rows, _ = self._execute(connection,
                    "SELECT owner_id, fencing_token, "
                    "CASE WHEN lease_until <= " + ("clock_timestamp()" if self.dialect == "postgresql" else "CURRENT_TIMESTAMP(6)") + " THEN 1 ELSE 0 END AS expired "
                    "FROM selfmemo_coordination_leases WHERE lease_name=%s FOR UPDATE",
                    (lease_name,))
                if not rows:
                    raise RuntimeError("coordination lease row disappeared during acquisition")
                row = rows[0]
                current_owner = str(row["owner_id"])
                token = int(row["fencing_token"])
                expired = bool(row["expired"])
                if not expired and current_owner != owner_id:
                    return None
                if expired:
                    token += 1
                sql = (
                    "UPDATE selfmemo_coordination_leases SET owner_id=%s, lease_until=" + expiry
                    + ", fencing_token=%s WHERE lease_name=%s"
                )
                self._execute(connection, sql, (owner_id, float(ttl_seconds), token, lease_name))
                return {"lease_name": lease_name, "owner_id": owner_id, "fencing_token": token}

        # InnoDB may choose one concurrent INSERT IGNORE + SELECT FOR UPDATE
        # contender as a deadlock victim. That transaction is rolled back, so
        # retrying the complete, idempotent acquisition is safe.
        for attempt in range(3):
            try:
                return acquire_once()
            except Exception as exc:
                args = getattr(exc, "args", ())
                is_innodb_deadlock = (
                    self.dialect in {"mysql", "mariadb"}
                    and bool(args)
                    and args[0] == 1213
                )
                if not is_innodb_deadlock or attempt == 2:
                    raise
        raise RuntimeError("unreachable coordination lease acquisition retry state")

    def renew_coordination_lease(
        self, lease_name: str, owner_id: str, fencing_token: int, *, ttl_seconds: float,
    ) -> bool:
        if not isinstance(lease_name, str) or not lease_name.strip():
            raise ValueError("lease_name must be a non-empty string")
        if not isinstance(owner_id, str) or not owner_id.strip():
            raise ValueError("owner_id must be a non-empty string")
        if isinstance(fencing_token, bool) or not isinstance(fencing_token, int) or fencing_token <= 0:
            raise ValueError("fencing_token must be a positive integer")
        self._validate_timeout(ttl_seconds)
        expiry = ("clock_timestamp() + (%s * INTERVAL '1 second')" if self.dialect == "postgresql"
                  else "DATE_ADD(CURRENT_TIMESTAMP(6), INTERVAL %s SECOND)")
        with self._transaction() as connection:
            _, count = self._execute(connection,
                "UPDATE selfmemo_coordination_leases SET lease_until=" + expiry
                + " WHERE lease_name=%s AND owner_id=%s AND fencing_token=%s "
                  "AND lease_until > " + ("clock_timestamp()" if self.dialect == "postgresql" else "CURRENT_TIMESTAMP(6)"),
                (float(ttl_seconds), lease_name.strip(), owner_id.strip(), fencing_token))
            if count == 1:
                return True
            # MySQL may report zero changed rows when a second-level TIMESTAMP
            # rounds a same-second renewal to the existing value. Verify ownership
            # and active expiry instead of treating that as a failed renewal.
            rows, _ = self._execute(connection,
                "SELECT 1 AS active FROM selfmemo_coordination_leases "
                "WHERE lease_name=%s AND owner_id=%s AND fencing_token=%s "
                "AND lease_until > " + ("clock_timestamp()" if self.dialect == "postgresql" else "CURRENT_TIMESTAMP(6)"),
                (lease_name.strip(), owner_id.strip(), fencing_token))
            return bool(rows)

    def release_coordination_lease(
        self, lease_name: str, owner_id: str, fencing_token: int,
    ) -> bool:
        if not isinstance(lease_name, str) or not lease_name.strip():
            raise ValueError("lease_name must be a non-empty string")
        if not isinstance(owner_id, str) or not owner_id.strip():
            raise ValueError("owner_id must be a non-empty string")
        if isinstance(fencing_token, bool) or not isinstance(fencing_token, int) or fencing_token <= 0:
            raise ValueError("fencing_token must be a positive integer")
        with self._transaction() as connection:
            _, count = self._execute(connection,
                "UPDATE selfmemo_coordination_leases SET lease_until=" + ("clock_timestamp() " if self.dialect == "postgresql" else "CURRENT_TIMESTAMP(6) ")
                + "WHERE lease_name=%s AND owner_id=%s AND fencing_token=%s",
                (lease_name.strip(), owner_id.strip(), fencing_token))
            return count == 1

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._pool is not None:
            self._pool.close()
        elif self._close_connection:
            self._connection.close()

    @property
    def pool_stats(self) -> dict[str, int | float | bool] | None:
        return None if self._pool is None else self._pool.stats

    def __enter__(self) -> "DBAPIStorageProvider":
        self._ensure_open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class PostgreSQLStore(DBAPIStorageProvider):
    """PostgreSQL StorageProvider using optional pg8000."""

    def __init__(self, connection: Any = None, *, close_connection: bool = True,
                 connection_pool: DBAPIConnectionPool | None = None,
                 enable_native_fts: bool = True) -> None:
        super().__init__(connection, dialect="postgresql", close_connection=close_connection,
                         connection_pool=connection_pool, enable_native_fts=enable_native_fts)


class MySQLStore(DBAPIStorageProvider):
    """MySQL StorageProvider using optional PyMySQL."""

    def __init__(self, connection: Any = None, *, close_connection: bool = True,
                 connection_pool: DBAPIConnectionPool | None = None,
                 enable_native_fts: bool = True) -> None:
        super().__init__(connection, dialect="mysql", close_connection=close_connection,
                         connection_pool=connection_pool, enable_native_fts=enable_native_fts)


class MariaDBStore(DBAPIStorageProvider):
    """MariaDB StorageProvider using PyMySQL and the MySQL-compatible protocol."""

    def __init__(self, connection: Any = None, *, close_connection: bool = True,
                 connection_pool: DBAPIConnectionPool | None = None,
                 enable_native_fts: bool = True) -> None:
        super().__init__(connection, dialect="mariadb", close_connection=close_connection,
                         connection_pool=connection_pool, enable_native_fts=enable_native_fts)
