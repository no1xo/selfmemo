"""Optional Milvus / Milvus Lite / Zilliz Cloud VectorStore adapter."""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections import defaultdict
from numbers import Real
from pathlib import Path
from threading import RLock
from typing import Any, Sequence
from urllib.parse import urlparse
from uuid import NAMESPACE_URL, uuid5

from .models import EmbeddingSpace, SearchResult, VectorRecord
from .ranking import order_search_results


class MilvusVectorStore:
    """MilvusClient adapter with one collection per complete EmbeddingSpace.

    Local paths use Milvus Lite. HTTP(S) endpoints can target self-hosted
    Milvus or Zilliz Cloud. Document replacement uses idempotent upserts
    followed by a scoped stale-point delete; the SQL outbox provides replay
    after an interrupted multi-request operation.
    """

    def __init__(
        self,
        client: Any,
        *,
        collection_prefix: str = "selfmemo",
        close_client: bool = True,
        retries: int = 2,
        retry_backoff_seconds: float = 0.1,
    ) -> None:
        if client is None:
            raise TypeError("client must be a configured pymilvus.MilvusClient")
        if not isinstance(collection_prefix, str) or not re.fullmatch(
            r"[a-zA-Z][a-zA-Z0-9_]{0,39}", collection_prefix
        ):
            raise ValueError("collection_prefix must start with a letter and contain at most 40 alphanumeric characters or underscores")
        if type(close_client) is not bool:
            raise TypeError("close_client must be a boolean")
        if isinstance(retries, bool) or not isinstance(retries, int) or not 0 <= retries <= 5:
            raise ValueError("retries must be an integer from 0 to 5")
        if (isinstance(retry_backoff_seconds, bool)
                or not isinstance(retry_backoff_seconds, (int, float))
                or not math.isfinite(retry_backoff_seconds)
                or retry_backoff_seconds < 0):
            raise ValueError("retry_backoff_seconds must be finite and non-negative")
        self.client = client
        self.collection_prefix = collection_prefix
        self._close_client = close_client
        self._retries = retries
        self._retry_backoff_seconds = float(retry_backoff_seconds)
        self._lock = RLock()
        self._closed = False

    @classmethod
    def connect_local(
        cls,
        path: str | Path,
        *,
        collection_prefix: str = "selfmemo",
        timeout_seconds: float = 10.0,
        client_options: dict[str, Any] | None = None,
    ) -> "MilvusVectorStore":
        """Open a persistent Milvus Lite database at the supplied directory."""
        cls._validate_timeout(timeout_seconds)
        options = dict(client_options or {})
        forbidden = {"uri", "token", "user", "password", "db_name", "timeout"} & options.keys()
        if forbidden:
            raise ValueError(f"client_options cannot override managed options: {', '.join(sorted(forbidden))}")
        try:
            from pymilvus import MilvusClient
        except ImportError as exc:
            raise ImportError(
                "Milvus local support requires the optional 'vector-milvus' extra"
            ) from exc
        local_path = str(Path(path).expanduser())
        client = MilvusClient(uri=local_path, timeout=float(timeout_seconds), **options)
        return cls(client, collection_prefix=collection_prefix)

    @classmethod
    def connect_server(
        cls,
        uri: str,
        *,
        token: str | None = None,
        timeout_seconds: float = 10.0,
        collection_prefix: str = "selfmemo",
        client_options: dict[str, Any] | None = None,
    ) -> "MilvusVectorStore":
        """Connect to a self-hosted Milvus endpoint using HTTP(S) and optional token."""
        cls._validate_remote_uri(uri)
        cls._validate_timeout(timeout_seconds)
        options = dict(client_options or {})
        forbidden = {"uri", "token", "user", "password", "db_name", "timeout"} & options.keys()
        if forbidden:
            raise ValueError(f"client_options cannot override managed options: {', '.join(sorted(forbidden))}")
        try:
            from pymilvus import MilvusClient
        except ImportError as exc:
            raise ImportError(
                "Milvus support requires the optional 'vector-milvus' extra"
            ) from exc
        client = MilvusClient(
            uri=uri, token=token, timeout=float(timeout_seconds), **options
        )
        return cls(client, collection_prefix=collection_prefix)

    @classmethod
    def connect_cloud(
        cls,
        uri: str,
        *,
        token: str,
        timeout_seconds: float = 10.0,
        collection_prefix: str = "selfmemo",
        client_options: dict[str, Any] | None = None,
    ) -> "MilvusVectorStore":
        """Connect to Zilliz Cloud; an HTTPS endpoint and non-empty API token are required."""
        parsed = cls._validate_remote_uri(uri)
        if parsed.scheme != "https":
            raise ValueError("Zilliz Cloud requires an https:// endpoint")
        if not isinstance(token, str) or not token.strip():
            raise ValueError("Zilliz Cloud token must not be empty")
        return cls.connect_server(
            uri, token=token, timeout_seconds=timeout_seconds,
            collection_prefix=collection_prefix, client_options=client_options,
        )

    @staticmethod
    def _validate_remote_uri(uri: str):
        if not isinstance(uri, str):
            raise TypeError("uri must be a string")
        parsed = urlparse(uri)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("uri must be an absolute http:// or https:// endpoint")
        if parsed.username or parsed.password:
            raise ValueError("credentials must not be embedded in the Milvus URI")
        return parsed

    @staticmethod
    def _validate_timeout(value: float) -> None:
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value <= 0):
            raise ValueError("timeout_seconds must be finite and positive")

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("Milvus vector store is closed")

    @staticmethod
    def _transient(exc: Exception) -> bool:
        name = type(exc).__name__.lower()
        if any(token in name for token in (
            "timeout", "connectionerror", "connecterror", "unavailable",
            "deadlineexceeded", "rpcerror",
        )):
            return True
        code = getattr(exc, "code", None)
        if callable(code):
            try:
                code = code()
            except Exception:
                code = None
        status = str(code).lower()
        return any(token in status for token in ("unavailable", "deadline_exceeded", "resource_exhausted"))

    def _call(self, operation: Any) -> Any:
        self._ensure_open()
        for attempt in range(self._retries + 1):
            try:
                return operation()
            except Exception as exc:
                if attempt >= self._retries or not self._transient(exc):
                    raise
                delay = self._retry_backoff_seconds * (2 ** attempt)
                if delay:
                    time.sleep(delay)
        raise RuntimeError("unreachable Milvus retry state")

    @staticmethod
    def _space_key(space: EmbeddingSpace) -> str:
        if not isinstance(space, EmbeddingSpace):
            raise TypeError("space must be an EmbeddingSpace")
        identity = "\0".join((
            space.provider, space.model, space.version, str(space.dimensions)
        ))
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:20]

    def _collection_name(self, space: EmbeddingSpace) -> str:
        return f"{self.collection_prefix}_{self._space_key(space)}"

    @staticmethod
    def _point_id(document_id: str, chunk_id: str) -> str:
        return str(uuid5(NAMESPACE_URL, f"selfmemo:{document_id}\0{chunk_id}"))

    @staticmethod
    def _filter_string(value: str) -> str:
        return json.dumps(value, ensure_ascii=False)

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

    def _ensure_collection(self, space: EmbeddingSpace) -> str:
        self._ensure_open()
        name = self._collection_name(space)
        with self._lock:
            if self._call(lambda: self.client.has_collection(collection_name=name)):
                return name
            try:
                self._call(lambda: self.client.create_collection(
                    collection_name=name,
                    dimension=space.dimensions,
                    primary_field_name="id",
                    id_type="string",
                    vector_field_name="vector",
                    metric_type="COSINE",
                    auto_id=False,
                    consistency_level="Strong",
                ))
            except Exception:
                if not self._call(lambda: self.client.has_collection(collection_name=name)):
                    raise
        return name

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
                collection = self._ensure_collection(space)
                rows = [{
                    "id": self._point_id(item.document_id, item.chunk_id),
                    "vector": list(item.values),
                    "document_id": item.document_id,
                    "chunk_id": item.chunk_id,
                    "text": item.text,
                    "metadata_json": json.dumps(item.metadata, ensure_ascii=False),
                } for item in items]
                ids = [row["id"] for row in rows]
                if len(ids) != len(set(ids)):
                    raise ValueError("upsert batch contains duplicate document/chunk identities")
                self._call(lambda: self.client.upsert(
                    collection_name=collection, data=rows
                ))

                # Upsert first. Only remove obsolete chunks after the new points
                # have been accepted; replay after an interrupted call is safe.
                by_document: dict[str, set[str]] = defaultdict(set)
                for row in rows:
                    by_document[row["document_id"]].add(row["id"])
                for document_id, keep_ids in by_document.items():
                    ids_expr = ", ".join(self._filter_string(point_id) for point_id in sorted(keep_ids))
                    expression = (
                        f"document_id == {self._filter_string(document_id)} "
                        f"and id not in [{ids_expr}]"
                    )
                    self._call(lambda expr=expression: self.client.delete(
                        collection_name=collection, filter=expr
                    ))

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
        collection = self._collection_name(space)
        with self._lock:
            if not self._call(lambda: self.client.has_collection(collection_name=collection)):
                return []
            response = self._call(lambda: self.client.search(
                collection_name=collection,
                data=[list(vector)],
                limit=limit,
                output_fields=["document_id", "chunk_id", "text", "metadata_json"],
                consistency_level="Strong",
            ))
        results = []
        for hit in (response[0] if response else []):
            entity = hit.get("entity") or {}
            results.append(SearchResult(
                document_id=str(entity["document_id"]),
                chunk_id=str(entity["chunk_id"]),
                text=str(entity.get("text", "")),
                score=float(hit["distance"]),
                metadata=json.loads(entity.get("metadata_json") or "{}"),
                source="milvus-vector",
            ))
        return order_search_results(results)

    def search_vectors_batch(
        self,
        query_vectors: Sequence[Sequence[float]],
        *,
        space: EmbeddingSpace,
        limit: int = 5,
    ) -> list[list[SearchResult]]:
        """Search multiple vectors in one Milvus request."""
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

        collection = self._collection_name(space)
        with self._lock:
            if not self._call(lambda: self.client.has_collection(collection_name=collection)):
                return [[] for _ in vectors]
            response = self._call(lambda: self.client.search(
                collection_name=collection,
                data=[list(vector) for vector in vectors],
                limit=limit,
                output_fields=["document_id", "chunk_id", "text", "metadata_json"],
                consistency_level="Strong",
            ))
        if len(response) != len(vectors):
            raise RuntimeError("Milvus batch search returned an unexpected result count")

        output: list[list[SearchResult]] = []
        for hits in response:
            results = []
            for hit in hits:
                entity = hit.get("entity") or {}
                results.append(SearchResult(
                    document_id=str(entity["document_id"]),
                    chunk_id=str(entity["chunk_id"]),
                    text=str(entity.get("text", "")),
                    score=float(hit["distance"]),
                    metadata=json.loads(entity.get("metadata_json") or "{}"),
                    source="milvus-vector",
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
                names = [self._collection_name(space)]
            else:
                prefix = f"{self.collection_prefix}_"
                names = [
                    name for name in self._call(self.client.list_collections)
                    if name.startswith(prefix)
                ]
            deleted = 0
            expression = f"document_id == {self._filter_string(document_id)}"
            for name in names:
                if not self._call(lambda: self.client.has_collection(collection_name=name)):
                    continue
                response = self._call(lambda: self.client.delete(
                    collection_name=name, filter=expression, timeout=None
                ))
                if isinstance(response, list):
                    deleted += len(response)
                elif isinstance(response, dict):
                    deleted += int(response.get("delete_count", 0))
                else:
                    deleted += int(getattr(response, "delete_count", 0))
            return deleted

    def list_vectors(self, *, space: EmbeddingSpace) -> list[dict[str, object]]:
        self._ensure_open()
        collection = self._collection_name(space)
        with self._lock:
            if not self._call(lambda: self.client.has_collection(collection_name=collection)):
                return []
            iterator = self._call(lambda: self.client.query_iterator(
                collection_name=collection,
                filter="",
                batch_size=1000,
                output_fields=["id", "document_id", "chunk_id", "text", "metadata_json", "vector"],
            ))
            output: list[dict[str, object]] = []
            try:
                while True:
                    batch = iterator.next()
                    if not batch:
                        break
                    for row in batch:
                        vector = row.get("vector", [])
                        if callable(getattr(vector, "tolist", None)):
                            vector = vector.tolist()
                        output.append({
                            "document_id": row.get("document_id", ""),
                            "chunk_id": row.get("chunk_id", ""),
                            "vector_json": json.dumps(vector),
                            "metadata_json": row.get("metadata_json") or "{}",
                            "text": row.get("text") or "",
                        })
            finally:
                self._call(iterator.close)
        output.sort(key=lambda row: (str(row["document_id"]), str(row["chunk_id"])))
        return output

    def close(self) -> None:
        if self._closed:
            return
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._close_client:
                close = getattr(self.client, "close", None)
                if callable(close):
                    close()

    def __enter__(self) -> "MilvusVectorStore":
        self._ensure_open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
