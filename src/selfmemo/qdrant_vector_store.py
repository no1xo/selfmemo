"""Optional Qdrant VectorStore adapter for local, self-hosted, and cloud deployments.

The core package does not import qdrant-client unless a QdrantVectorStore is
constructed. Each EmbeddingSpace maps to a separate deterministic collection.
"""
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


class QdrantVectorStore:
    """Qdrant implementation of VectorStore and VectorStoreInspection.

    Qdrant point IDs are deterministic UUIDs derived from document/chunk IDs.
    A separate collection per complete EmbeddingSpace prevents vectors from
    different models or dimensions from ever sharing a search namespace.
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
            raise TypeError("client must be a configured QdrantClient")
        if not isinstance(collection_prefix, str) or not re.fullmatch(
            r"[a-zA-Z0-9_-]{1,48}", collection_prefix
        ):
            raise ValueError("collection_prefix must contain 1-48 letters, digits, '_' or '-'")
        if type(close_client) is not bool:
            raise TypeError("close_client must be a boolean")
        if isinstance(retries, bool) or not isinstance(retries, int) or not 0 <= retries <= 5:
            raise ValueError("retries must be an integer from 0 to 5")
        if (isinstance(retry_backoff_seconds, bool)
                or not isinstance(retry_backoff_seconds, (int, float))
                or not math.isfinite(retry_backoff_seconds)
                or retry_backoff_seconds < 0):
            raise ValueError("retry_backoff_seconds must be finite and non-negative")
        try:
            from qdrant_client.http import models
        except ImportError as exc:
            raise ImportError(
                "Qdrant support requires the optional 'vector-qdrant' extra (qdrant-client)"
            ) from exc
        self._models = models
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
        path: str | Path = ":memory:",
        *,
        collection_prefix: str = "selfmemo",
        **options: Any,
    ) -> "QdrantVectorStore":
        """Open Qdrant's embedded local mode; a filesystem path is persistent."""
        forbidden = {"url", "host", "port", "api_key", "location"} & options.keys()
        if forbidden:
            raise ValueError(f"local options cannot include: {', '.join(sorted(forbidden))}")
        try:
            from qdrant_client import QdrantClient
        except ImportError as exc:
            raise ImportError(
                "Qdrant support requires the optional 'vector-qdrant' extra (qdrant-client)"
            ) from exc
        local_path = str(path)
        if local_path != ":memory:":
            local_path = str(Path(local_path).expanduser())
        client = QdrantClient(path=local_path, **options)
        return cls(client, collection_prefix=collection_prefix)

    @classmethod
    def connect_server(
        cls,
        url: str,
        *,
        api_key: str | None = None,
        timeout_seconds: float = 10.0,
        collection_prefix: str = "selfmemo",
        client_options: dict[str, Any] | None = None,
        **options: Any,
    ) -> "QdrantVectorStore":
        """Connect to self-hosted Qdrant; TLS verification follows SDK defaults."""
        parsed = cls._validate_remote_url(url)
        cls._validate_timeout(timeout_seconds)
        kwargs = dict(client_options or {})
        kwargs.update(options)
        forbidden = {"url", "host", "port", "path", "location", "api_key", "timeout"} & kwargs.keys()
        if forbidden:
            raise ValueError(f"client_options cannot override managed options: {', '.join(sorted(forbidden))}")
        try:
            from qdrant_client import QdrantClient
        except ImportError as exc:
            raise ImportError(
                "Qdrant support requires the optional 'vector-qdrant' extra (qdrant-client)"
            ) from exc
        client = QdrantClient(
            url=url, api_key=api_key, timeout=float(timeout_seconds), **kwargs
        )
        return cls(client, collection_prefix=collection_prefix)

    @classmethod
    def connect_cloud(
        cls,
        url: str,
        *,
        api_key: str,
        timeout_seconds: float = 10.0,
        collection_prefix: str = "selfmemo",
        client_options: dict[str, Any] | None = None,
        **options: Any,
    ) -> "QdrantVectorStore":
        """Connect to Qdrant Cloud; HTTPS and an explicit API key are mandatory."""
        parsed = cls._validate_remote_url(url)
        if parsed.scheme != "https":
            raise ValueError("Qdrant Cloud requires an https:// endpoint")
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("Qdrant Cloud api_key must not be empty")
        return cls.connect_server(
            url, api_key=api_key, timeout_seconds=timeout_seconds,
            collection_prefix=collection_prefix, client_options=client_options,
            **options,
        )

    @staticmethod
    def _validate_remote_url(url: str):
        if not isinstance(url, str):
            raise TypeError("url must be a string")
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("url must be an absolute http:// or https:// endpoint")
        if parsed.username or parsed.password:
            raise ValueError("credentials must not be embedded in the Qdrant URL")
        return parsed

    @staticmethod
    def _validate_timeout(value: float) -> None:
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value <= 0):
            raise ValueError("timeout_seconds must be finite and positive")

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("Qdrant vector store is closed")

    @staticmethod
    def _transient(exc: Exception) -> bool:
        name = type(exc).__name__.lower()
        if any(token in name for token in (
            "timeout", "connecterror", "connectionerror", "readerror",
            "writeerror", "remoteprotocolerror", "responsehandling",
        )):
            return True
        status = getattr(exc, "status_code", None)
        if status is None:
            response = getattr(exc, "response", None)
            status = getattr(response, "status_code", None)
        return isinstance(status, int) and (status == 429 or 500 <= status <= 599)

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
        raise RuntimeError("unreachable Qdrant retry state")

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

    def _point_id(self, document_id: str, chunk_id: str) -> str:
        return str(uuid5(NAMESPACE_URL, f"selfmemo:{document_id}\0{chunk_id}"))

    def _document_filter(self, document_id: str):
        return self._models.Filter(
            must=[self._models.FieldCondition(
                key="document_id",
                match=self._models.MatchValue(value=document_id),
            )]
        )

    def _ensure_collection(self, space: EmbeddingSpace) -> str:
        self._ensure_open()
        name = self._collection_name(space)
        with self._lock:
            exists = self._call(lambda: self.client.collection_exists(collection_name=name))
            if exists:
                return name
            try:
                self._call(lambda: self.client.create_collection(
                    collection_name=name,
                    vectors_config=self._models.VectorParams(
                        size=space.dimensions, distance=self._models.Distance.COSINE
                    ),
                ))
            except Exception:
                # Another process may have created the deterministic collection.
                if not self._call(lambda: self.client.collection_exists(collection_name=name)):
                    raise
        return name

    @staticmethod
    def _validate_vector(values: Sequence[float], dimensions: int) -> tuple[float, ...]:
        if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
            raise TypeError("query vector must be a sequence of real numbers")
        if len(values) != dimensions:
            raise ValueError("query vector length does not match embedding space dimensions")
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
                points = [
                    self._models.PointStruct(
                        id=self._point_id(item.document_id, item.chunk_id),
                        vector=list(item.values),
                        payload={
                            "document_id": item.document_id,
                            "chunk_id": item.chunk_id,
                            "text": item.text,
                            "metadata_json": json.dumps(item.metadata, ensure_ascii=False),
                        },
                    )
                    for item in items
                ]
                self._call(lambda: self.client.upsert(
                    collection_name=collection, points=points, wait=True
                ))

                # Replace semantics: remove obsolete chunks only after all new
                # points were accepted. A failed upsert leaves old points intact;
                # retrying this operation is idempotent.
                by_document: dict[str, set[str]] = defaultdict(set)
                for item in items:
                    by_document[item.document_id].add(
                        self._point_id(item.document_id, item.chunk_id)
                    )
                for document_id, keep_ids in by_document.items():
                    stale_filter = self._models.Filter(
                        must=[self._models.FieldCondition(
                            key="document_id",
                            match=self._models.MatchValue(value=document_id),
                        )],
                        must_not=[self._models.HasIdCondition(has_id=list(keep_ids))],
                    )
                    self._call(lambda f=stale_filter: self.client.delete(
                        collection_name=collection,
                        points_selector=self._models.FilterSelector(filter=f),
                        wait=True,
                    ))

    def search_vectors(
        self, query_vector: Sequence[float], *, space: EmbeddingSpace, limit: int = 5,
    ) -> list[SearchResult]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        if not isinstance(space, EmbeddingSpace):
            raise TypeError("space must be an EmbeddingSpace")
        vector = self._validate_vector(query_vector, space.dimensions)
        self._ensure_open()
        collection = self._collection_name(space)
        with self._lock:
            if not self._call(lambda: self.client.collection_exists(collection_name=collection)):
                return []
            response = self._call(lambda: self.client.query_points(
                collection_name=collection, query=list(vector), limit=limit,
                with_payload=True, with_vectors=False,
            ))
        results = []
        for point in response.points:
            payload = point.payload or {}
            results.append(SearchResult(
                document_id=str(payload["document_id"]),
                chunk_id=str(payload["chunk_id"]),
                text=str(payload.get("text", "")),
                score=float(point.score),
                metadata=json.loads(payload.get("metadata_json", "{}")),
                source="qdrant-vector",
            ))
        return order_search_results(results)

    def search_vectors_batch(
        self, query_vectors: Sequence[Sequence[float]], *,
        space: EmbeddingSpace, limit: int = 5,
    ) -> list[list[SearchResult]]:
        """Search multiple vectors through Qdrant's batch query endpoint."""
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

        self._ensure_open()
        collection = self._collection_name(space)
        with self._lock:
            if not self._call(lambda: self.client.collection_exists(collection_name=collection)):
                return [[] for _ in vectors]
            requests = [
                self._models.QueryRequest(
                    query=list(vector), limit=limit,
                    with_payload=True, with_vector=False,
                )
                for vector in vectors
            ]
            responses = self._call(lambda: self.client.query_batch_points(
                collection_name=collection, requests=requests,
            ))
        if len(responses) != len(vectors):
            raise RuntimeError("Qdrant batch query returned an unexpected result count")

        output: list[list[SearchResult]] = []
        for response in responses:
            results = []
            for point in response.points:
                payload = point.payload or {}
                results.append(SearchResult(
                    document_id=str(payload["document_id"]),
                    chunk_id=str(payload["chunk_id"]),
                    text=str(payload.get("text", "")),
                    score=float(point.score),
                    metadata=json.loads(payload.get("metadata_json", "{}")),
                    source="qdrant-vector",
                ))
            output.append(order_search_results(results))
        return output

    def delete_document(self, document_id: str, *, space: EmbeddingSpace | None = None) -> int:
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("document_id must not be empty")
        self._ensure_open()
        spaces = [space] if space is not None else []
        if space is None:
            # Without a full space identity, enumerate only collections owned by
            # this adapter prefix and delete this document from each one.
            collections = self._call(lambda: self.client.get_collections().collections)
            prefix = f"{self.collection_prefix}_"
            spaces = [
                name.name for name in collections
                if name.name.startswith(prefix)
            ]
        deleted = 0
        with self._lock:
            for selected in spaces:
                collection = (
                    self._collection_name(selected)
                    if isinstance(selected, EmbeddingSpace) else str(selected)
                )
                if not self._call(lambda: self.client.collection_exists(collection_name=collection)):
                    continue
                count = self._call(lambda: self.client.count(
                    collection_name=collection,
                    count_filter=self._document_filter(document_id),
                    exact=True,
                )).count
                if count:
                    self._call(lambda: self.client.delete(
                        collection_name=collection,
                        points_selector=self._models.FilterSelector(
                            filter=self._document_filter(document_id)
                        ),
                        wait=True,
                    ))
                    deleted += int(count)
        return deleted

    def list_vectors(self, *, space: EmbeddingSpace) -> list[dict[str, object]]:
        self._ensure_open()
        collection = self._collection_name(space)
        with self._lock:
            if not self._call(lambda: self.client.collection_exists(collection_name=collection)):
                return []
            output: list[dict[str, object]] = []
            offset = None
            while True:
                points, next_offset = self._call(lambda: self.client.scroll(
                    collection_name=collection, limit=256, offset=offset,
                    with_payload=True, with_vectors=True,
                ))
                for point in points:
                    payload = point.payload or {}
                    vector = point.vector
                    if isinstance(vector, dict):
                        vector = next(iter(vector.values()), [])
                    output.append({
                        "document_id": payload.get("document_id", ""),
                        "chunk_id": payload.get("chunk_id", ""),
                        "vector_json": json.dumps(vector),
                        "metadata_json": payload.get("metadata_json", "{}"),
                        "text": payload.get("text", ""),
                    })
                if next_offset is None:
                    break
                offset = next_offset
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

    def __enter__(self) -> "QdrantVectorStore":
        self._ensure_open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
