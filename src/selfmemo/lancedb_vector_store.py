"""Optional LanceDB VectorStore adapter for Embedded and Cloud/Enterprise databases."""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from numbers import Real
from pathlib import Path
from threading import RLock
from typing import Any, Sequence
from urllib.parse import urlparse
from uuid import NAMESPACE_URL, uuid5

from .models import EmbeddingSpace, SearchResult, VectorRecord
from .ranking import order_search_results


class LanceDBVectorStore:
    """LanceDB implementation of VectorStore and VectorStoreInspection.

    Every complete EmbeddingSpace is mapped to a separate LanceDB table.
    Document replacement uses LanceDB merge_insert so upsert and stale-chunk
    removal are committed as one table transaction.
    """

    def __init__(
        self,
        connection: Any,
        *,
        table_prefix: str = "selfmemo",
        close_connection: bool = True,
        retries: int = 2,
    ) -> None:
        if connection is None:
            raise TypeError("connection must be a LanceDB DBConnection")
        if not isinstance(table_prefix, str) or not re.fullmatch(
            r"[a-zA-Z0-9_]{1,40}", table_prefix
        ):
            raise ValueError("table_prefix must contain 1-40 letters, digits, or underscores")
        if type(close_connection) is not bool:
            raise TypeError("close_connection must be a boolean")
        if isinstance(retries, bool) or not isinstance(retries, int) or not 0 <= retries <= 10:
            raise ValueError("retries must be an integer from 0 to 10")
        required = ("table_exists", "create_table", "open_table", "list_tables")
        if any(not callable(getattr(connection, name, None)) for name in required):
            raise TypeError("connection does not implement the LanceDB DBConnection interface")
        self.connection = connection
        self.table_prefix = table_prefix
        self._close_connection = close_connection
        self._retries = retries
        self._lock = RLock()
        self._closed = False

    @classmethod
    def connect_embedded(
        cls,
        uri: str | Path,
        *,
        table_prefix: str = "selfmemo",
        storage_options: dict[str, str] | None = None,
        **options: Any,
    ) -> "LanceDBVectorStore":
        """Connect to LanceDB Embedded on disk or supported object storage."""
        forbidden = {"api_key", "region", "host_override", "sql_host_override"} & options.keys()
        if forbidden:
            raise ValueError(f"embedded options cannot include: {', '.join(sorted(forbidden))}")
        try:
            import lancedb
        except ImportError as exc:
            raise ImportError(
                "LanceDB support requires Python 3.11+ and the optional 'vector-lancedb' extra"
            ) from exc
        location = str(uri)
        parsed = urlparse(location)
        if not parsed.scheme:
            location = str(Path(location).expanduser())
        connection = lancedb.connect(
            location, storage_options=storage_options, **options
        )
        return cls(connection, table_prefix=table_prefix)

    @classmethod
    def connect_cloud(
        cls,
        uri: str,
        *,
        api_key: str,
        region: str = "us-east-1",
        host_override: str | None = None,
        client_config: dict[str, Any] | None = None,
        table_prefix: str = "selfmemo",
        **options: Any,
    ) -> "LanceDBVectorStore":
        """Connect to LanceDB Cloud/Enterprise using its db:// endpoint."""
        if not isinstance(uri, str) or not uri.startswith("db://"):
            raise ValueError("LanceDB Cloud/Enterprise URI must use the db:// scheme")
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("LanceDB api_key must not be empty")
        if not isinstance(region, str) or not region.strip():
            raise ValueError("region must not be empty")
        if host_override is not None:
            parsed = urlparse(host_override)
            if parsed.scheme != "https" or not parsed.hostname:
                raise ValueError("host_override must be an absolute https:// endpoint")
        forbidden = {"uri", "api_key", "region", "host_override", "client_config"} & options.keys()
        if forbidden:
            raise ValueError(f"cloud options cannot override managed settings: {', '.join(sorted(forbidden))}")
        try:
            import lancedb
        except ImportError as exc:
            raise ImportError(
                "LanceDB support requires Python 3.11+ and the optional 'vector-lancedb' extra"
            ) from exc
        config = dict(client_config or {})
        if "retry_config" not in config:
            config["retry_config"] = {"retries": 2}
        connection = lancedb.connect(
            uri, api_key=api_key, region=region,
            host_override=host_override, client_config=config, **options,
        )
        return cls(connection, table_prefix=table_prefix)

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("LanceDB vector store is closed")

    @staticmethod
    def _space_key(space: EmbeddingSpace) -> str:
        if not isinstance(space, EmbeddingSpace):
            raise TypeError("space must be an EmbeddingSpace")
        identity = "\0".join((
            space.provider, space.model, space.version, str(space.dimensions)
        ))
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:20]

    def _table_name(self, space: EmbeddingSpace) -> str:
        return f"{self.table_prefix}_{self._space_key(space)}"

    @staticmethod
    def _point_id(document_id: str, chunk_id: str) -> str:
        return str(uuid5(NAMESPACE_URL, f"selfmemo:{document_id}\0{chunk_id}"))

    @staticmethod
    def _sql_literal(value: str) -> str:
        return "'" + value.replace("'", "''") + "'"

    @staticmethod
    def _validate_vector(values: Sequence[float], dimensions: int) -> tuple[float, ...]:
        if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
            raise TypeError("vector must be a sequence of real numbers")
        if len(values) != dimensions:
            raise ValueError("vector length does not match embedding space dimensions")
        converted = []
        for value in values:
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError("vector values must be real numbers")
            number = float(value)
            if not math.isfinite(number):
                raise ValueError("vector values must be finite")
            converted.append(number)
        if not any(value != 0.0 for value in converted):
            raise ValueError("zero vectors cannot be searched or indexed")
        return tuple(converted)

    @staticmethod
    def _row(record: VectorRecord) -> dict[str, Any]:
        return {
            "point_id": LanceDBVectorStore._point_id(record.document_id, record.chunk_id),
            "document_id": record.document_id,
            "chunk_id": record.chunk_id,
            "text": record.text,
            "metadata_json": json.dumps(record.metadata, ensure_ascii=False),
            "vector": list(record.values),
        }

    def _open_table(self, space: EmbeddingSpace):
        self._ensure_open()
        name = self._table_name(space)
        if not self.connection.table_exists([name]):
            return None
        return self.connection.open_table(name)

    def upsert_vectors(self, records: Sequence[VectorRecord]) -> None:
        self._ensure_open()
        grouped: dict[EmbeddingSpace, list[VectorRecord]] = defaultdict(list)
        for record in records:
            if not isinstance(record, VectorRecord):
                raise TypeError("records must contain VectorRecord instances")
            self._validate_vector(record.values, record.space.dimensions)
            grouped[record.space].append(record)

        with self._lock:
            for space, items in grouped.items():
                rows = [self._row(item) for item in items]
                point_ids = [row["point_id"] for row in rows]
                if len(point_ids) != len(set(point_ids)):
                    raise ValueError("upsert batch contains duplicate document/chunk identities")
                name = self._table_name(space)
                table = self._open_table(space)
                if table is None:
                    try:
                        self.connection.create_table(name, data=rows, mode="create")
                        continue
                    except Exception:
                        # A concurrent writer may have created the deterministic table.
                        if not self.connection.table_exists([name]):
                            raise
                        table = self.connection.open_table(name)

                document_ids = sorted({item.document_id for item in items})
                scope = ", ".join(self._sql_literal(value) for value in document_ids)
                delete_condition = f"document_id IN ({scope})"
                (
                    table.merge_insert("point_id")
                    .when_matched_update_all()
                    .when_not_matched_insert_all()
                    .when_not_matched_by_source_delete(condition=delete_condition)
                    .execute(rows, retries=self._retries)
                )

    def search_vectors(
        self,
        query_vector: Sequence[float],
        *,
        space: EmbeddingSpace,
        limit: int = 5,
    ) -> list[SearchResult]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        if not isinstance(space, EmbeddingSpace):
            raise TypeError("space must be an EmbeddingSpace")
        vector = self._validate_vector(query_vector, space.dimensions)
        with self._lock:
            table = self._open_table(space)
            if table is None:
                return []
            rows = (
                table.search(list(vector), vector_column_name="vector")
                .distance_type("cosine")
                .limit(limit)
                .to_list()
            )
        results = []
        for row in rows:
            distance = float(row["_distance"])
            if not math.isfinite(distance):
                continue
            results.append(SearchResult(
                document_id=str(row["document_id"]),
                chunk_id=str(row["chunk_id"]),
                text=str(row.get("text", "")),
                score=1.0 - distance,
                metadata=json.loads(row.get("metadata_json") or "{}"),
                source="lancedb-vector",
            ))
        return order_search_results(results)

    def search_vectors_batch(
        self,
        query_vectors: Sequence[Sequence[float]],
        *,
        space: EmbeddingSpace,
        limit: int = 5,
    ) -> list[list[SearchResult]]:
        """Search multiple query vectors through LanceDB's native batch API."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        if not isinstance(space, EmbeddingSpace):
            raise TypeError("space must be an EmbeddingSpace")
        if isinstance(query_vectors, (str, bytes)):
            raise TypeError("query_vectors must be a sequence of vectors")
        vectors = [
            self._validate_vector(vector, space.dimensions)
            for vector in query_vectors
        ]
        if not vectors:
            return []
        if len(vectors) == 1:
            return [self.search_vectors(vectors[0], space=space, limit=limit)]

        with self._lock:
            table = self._open_table(space)
            if table is None:
                return [[] for _ in vectors]
            rows = (
                table.search([list(vector) for vector in vectors], vector_column_name="vector")
                .distance_type("cosine")
                .limit(limit)
                .to_list()
            )

        grouped: list[list[dict[str, object]]] = [[] for _ in vectors]
        for row in rows:
            query_index = row.get("query_index")
            if isinstance(query_index, bool) or not isinstance(query_index, int):
                raise RuntimeError("LanceDB batch search returned a missing or invalid query_index")
            if query_index < 0 or query_index >= len(vectors):
                raise RuntimeError("LanceDB batch search returned an out-of-range query_index")
            grouped[query_index].append(row)

        output: list[list[SearchResult]] = []
        for query_rows in grouped:
            query_rows.sort(key=lambda row: float(row["_distance"]))
            results = []
            for row in query_rows:
                distance = float(row["_distance"])
                if not math.isfinite(distance):
                    continue
                results.append(SearchResult(
                    document_id=str(row["document_id"]),
                    chunk_id=str(row["chunk_id"]),
                    text=str(row.get("text", "")),
                    score=1.0 - distance,
                    metadata=json.loads(row.get("metadata_json") or "{}"),
                    source="lancedb-vector",
                ))
            output.append(order_search_results(results))
        return output

    def delete_document(
        self, document_id: str, *, space: EmbeddingSpace | None = None,
    ) -> int:
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("document_id must not be empty")
        self._ensure_open()
        with self._lock:
            if space is not None:
                names = [self._table_name(space)]
            else:
                prefix = f"{self.table_prefix}_"
                names = [
                    name for name in self.connection.list_tables()
                    if name.startswith(prefix)
                ]
            deleted = 0
            condition = f"document_id = {self._sql_literal(document_id)}"
            for name in names:
                if not self.connection.table_exists([name]):
                    continue
                result = self.connection.open_table(name).delete(where=condition)
                deleted += int(getattr(result, "num_deleted_rows", 0))
            return deleted

    def list_vectors(self, *, space: EmbeddingSpace) -> list[dict[str, object]]:
        self._ensure_open()
        with self._lock:
            table = self._open_table(space)
            if table is None:
                return []
            rows = table.to_arrow().to_pylist()
        output = [{
            "document_id": row["document_id"],
            "chunk_id": row["chunk_id"],
            "vector_json": json.dumps(row["vector"]),
            "metadata_json": row.get("metadata_json") or "{}",
            "text": row.get("text") or "",
        } for row in rows]
        output.sort(key=lambda row: (str(row["document_id"]), str(row["chunk_id"])))
        return output

    def close(self) -> None:
        if self._closed:
            return
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._close_connection:
                close = getattr(self.connection, "close", None)
                if callable(close):
                    close()

    def __enter__(self) -> "LanceDBVectorStore":
        self._ensure_open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
