"""Optional Weaviate VectorStore adapter (BSD-3-Clause Python client)."""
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


class WeaviateVectorStore:
    """Weaviate v4 adapter using self-provided vectors and cosine distance.

    A deterministic collection is created for each complete EmbeddingSpace.
    Object UUIDs are stable across retries. Document replacement upserts all
    current chunks, then removes stale UUIDs; the SQL outbox makes this
    multi-request sequence replayable after partial failure.
    """

    def __init__(
        self,
        client: Any,
        *,
        collection_prefix: str = "default",
        close_client: bool = True,
        retries: int = 2,
        retry_backoff_seconds: float = 0.1,
    ) -> None:
        if client is None:
            raise TypeError("client must be a connected WeaviateClient")
        if not isinstance(collection_prefix, str) or not re.fullmatch(
            r"[A-Za-z][A-Za-z0-9_]{0,23}", collection_prefix
        ):
            raise ValueError("collection_prefix must start with a letter and contain at most 24 alphanumeric characters or underscores")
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

    @staticmethod
    def _sdk():
        try:
            import weaviate
            from weaviate.classes.config import Configure, DataType, Property, Tokenization, VectorDistances
            from weaviate.classes.init import AdditionalConfig, Auth, Timeout
            from weaviate.classes.query import Filter, MetadataQuery
        except ImportError as exc:
            raise ImportError(
                "Weaviate support requires the optional 'vector-weaviate' extra"
            ) from exc
        return {
            "weaviate": weaviate,
            "Configure": Configure,
            "DataType": DataType,
            "Property": Property,
            "Tokenization": Tokenization,
            "VectorDistances": VectorDistances,
            "AdditionalConfig": AdditionalConfig,
            "Auth": Auth,
            "Timeout": Timeout,
            "Filter": Filter,
            "MetadataQuery": MetadataQuery,
        }

    @staticmethod
    def _validate_timeout(value: float) -> None:
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value <= 0):
            raise ValueError("timeout_seconds must be finite and positive")

    @classmethod
    def connect_embedded(
        cls,
        path: str | Path,
        *,
        version: str = "1.41.3",
        collection_prefix: str = "default",
        environment_variables: dict[str, str] | None = None,
    ) -> "WeaviateVectorStore":
        """Start Embedded Weaviate with a persistent local data directory."""
        sdk = cls._sdk()
        if not isinstance(version, str) or not re.fullmatch(r"\d+\.\d+\.\d+", version):
            raise ValueError("version must be a stable semantic version such as 1.41.3")
        location = str(Path(path).expanduser())
        environment = dict(environment_variables or {})
        environment.setdefault("LOG_LEVEL", "error")
        client = sdk["weaviate"].connect_to_embedded(
            version=version,
            persistence_data_path=location,
            environment_variables=environment,
        )
        return cls(client, collection_prefix=collection_prefix)

    @classmethod
    def connect_local(
        cls,
        *,
        host: str = "127.0.0.1",
        port: int = 8080,
        grpc_port: int = 50051,
        api_key: str | None = None,
        timeout_seconds: float = 10.0,
        collection_prefix: str = "default",
    ) -> "WeaviateVectorStore":
        """Connect to a locally hosted Weaviate server."""
        if not isinstance(host, str) or not host.strip():
            raise ValueError("host must not be empty")
        if any(isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 65535
               for value in (port, grpc_port)):
            raise ValueError("port and grpc_port must be valid TCP ports")
        return cls.connect_server(
            f"http://{host}:{port}", grpc_port=grpc_port, api_key=api_key,
            timeout_seconds=timeout_seconds, collection_prefix=collection_prefix,
        )

    @classmethod
    def connect_server(
        cls,
        url: str,
        *,
        grpc_port: int | None = None,
        api_key: str | None = None,
        timeout_seconds: float = 10.0,
        collection_prefix: str = "default",
        headers: dict[str, str] | None = None,
    ) -> "WeaviateVectorStore":
        """Connect to a self-hosted Weaviate HTTP(S)+gRPC endpoint."""
        parsed = cls._validate_url(url)
        cls._validate_timeout(timeout_seconds)
        if grpc_port is not None and (
            isinstance(grpc_port, bool) or not isinstance(grpc_port, int)
            or not 1 <= grpc_port <= 65535
        ):
            raise ValueError("grpc_port must be a valid TCP port")
        sdk = cls._sdk()
        timeout = sdk["AdditionalConfig"](
            timeout=sdk["Timeout"](
                init=float(timeout_seconds), query=float(timeout_seconds),
                insert=float(timeout_seconds),
            )
        )
        auth = sdk["Auth"].api_key(api_key) if api_key else None
        client = sdk["weaviate"].connect_to_custom(
            http_host=parsed.hostname,
            http_port=parsed.port or (443 if parsed.scheme == "https" else 8080),
            http_secure=parsed.scheme == "https",
            grpc_host=parsed.hostname,
            grpc_port=grpc_port or (443 if parsed.scheme == "https" else 50051),
            grpc_secure=parsed.scheme == "https",
            auth_credentials=auth,
            headers=headers,
            additional_config=timeout,
        )
        return cls(client, collection_prefix=collection_prefix)

    @classmethod
    def connect_cloud(
        cls,
        cluster_url: str,
        *,
        api_key: str,
        timeout_seconds: float = 10.0,
        collection_prefix: str = "default",
        headers: dict[str, str] | None = None,
    ) -> "WeaviateVectorStore":
        """Connect to Weaviate Cloud with API-key authentication."""
        if not isinstance(cluster_url, str):
            raise TypeError("cluster_url must be a string")
        parsed = urlparse(cluster_url if "://" in cluster_url else f"https://{cluster_url}")
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError("cluster_url must be a valid HTTPS host without embedded credentials")
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("Weaviate Cloud api_key must not be empty")
        cls._validate_timeout(timeout_seconds)
        sdk = cls._sdk()
        timeout = sdk["AdditionalConfig"](
            timeout=sdk["Timeout"](
                init=float(timeout_seconds), query=float(timeout_seconds),
                insert=float(timeout_seconds),
            )
        )
        client = sdk["weaviate"].connect_to_weaviate_cloud(
            cluster_url=cluster_url.removeprefix("https://").rstrip("/"),
            auth_credentials=sdk["Auth"].api_key(api_key),
            headers=headers,
            additional_config=timeout,
        )
        return cls(client, collection_prefix=collection_prefix)

    @staticmethod
    def _validate_url(url: str):
        if not isinstance(url, str):
            raise TypeError("url must be a string")
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("url must be an absolute http:// or https:// endpoint")
        if parsed.username or parsed.password:
            raise ValueError("credentials must not be embedded in the Weaviate URL")
        return parsed

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("Weaviate vector store is closed")

    @staticmethod
    def _transient(exc: Exception) -> bool:
        name = type(exc).__name__.lower()
        if any(token in name for token in (
            "timeout", "connection", "unavailable", "transport",
        )):
            return True
        status = getattr(exc, "status_code", None)
        response = getattr(exc, "response", None)
        if status is None:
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
        raise RuntimeError("unreachable Weaviate retry state")

    @staticmethod
    def _space_key(space: EmbeddingSpace) -> str:
        if not isinstance(space, EmbeddingSpace):
            raise TypeError("space must be an EmbeddingSpace")
        identity = "\0".join((
            space.provider, space.model, space.version, str(space.dimensions)
        ))
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:20]

    def _collection_name(self, space: EmbeddingSpace) -> str:
        return f"Selfmemo_{self.collection_prefix}_{self._space_key(space)}"

    @staticmethod
    def _point_id(document_id: str, chunk_id: str) -> str:
        return str(uuid5(NAMESPACE_URL, f"selfmemo:{document_id}\0{chunk_id}"))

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

    def _ensure_collection(self, space: EmbeddingSpace):
        self._ensure_open()
        sdk = self._sdk()
        name = self._collection_name(space)
        with self._lock:
            if self._call(lambda: self.client.collections.exists(name)):
                return self.client.collections.use(name)
            try:
                self._call(lambda: self.client.collections.create(
                    name=name,
                    properties=[
                        sdk["Property"](
                            name="document_id", data_type=sdk["DataType"].TEXT,
                            tokenization=sdk["Tokenization"].FIELD,
                        ),
                        sdk["Property"](
                            name="chunk_id", data_type=sdk["DataType"].TEXT,
                            tokenization=sdk["Tokenization"].FIELD,
                        ),
                        sdk["Property"](name="text", data_type=sdk["DataType"].TEXT),
                        sdk["Property"](
                            name="metadata_json", data_type=sdk["DataType"].TEXT,
                            tokenization=sdk["Tokenization"].FIELD,
                        ),
                    ],
                    vector_config=sdk["Configure"].Vectors.self_provided(
                        vector_index_config=sdk["Configure"].VectorIndex.hnsw(
                            distance_metric=sdk["VectorDistances"].COSINE
                        )
                    ),
                ))
            except Exception:
                if not self._call(lambda: self.client.collections.exists(name)):
                    raise
        return self.client.collections.use(name)

    def _upsert_one(self, collection: Any, point_id: str, properties: dict[str, str], vector: list[float]) -> None:
        existing = self._call(lambda: collection.query.fetch_object_by_id(point_id))
        if existing is not None:
            self._call(lambda: collection.data.replace(
                uuid=point_id, properties=properties, vector=vector
            ))
            return
        try:
            self._call(lambda: collection.data.insert(
                properties=properties, uuid=point_id, vector=vector
            ))
        except Exception:
            # If the insert committed but its response was lost, or another
            # writer inserted the same deterministic UUID, convert to replace.
            existing = self._call(lambda: collection.query.fetch_object_by_id(point_id))
            if existing is None:
                raise
            self._call(lambda: collection.data.replace(
                uuid=point_id, properties=properties, vector=vector
            ))

    def _objects_for_document(self, collection: Any, document_id: str):
        sdk = self._sdk()
        response = self._call(lambda: collection.query.fetch_objects(
            filters=sdk["Filter"].by_property("document_id").equal(document_id),
            limit=10000,
            return_properties=["document_id", "chunk_id", "text", "metadata_json"],
        ))
        if len(response.objects) >= 10000:
            raise RuntimeError(
                "document has at least 10,000 Weaviate chunks; refusing incomplete document-scoped cleanup"
            )
        return response.objects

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
                by_document: dict[str, list[VectorRecord]] = defaultdict(list)
                for item in items:
                    by_document[item.document_id].append(item)
                for document_id, doc_items in by_document.items():
                    keep_ids = set()
                    for item in doc_items:
                        point_id = self._point_id(item.document_id, item.chunk_id)
                        if point_id in keep_ids:
                            raise ValueError("upsert batch contains duplicate document/chunk identities")
                        keep_ids.add(point_id)
                        properties = {
                            "document_id": item.document_id,
                            "chunk_id": item.chunk_id,
                            "text": item.text,
                            "metadata_json": json.dumps(item.metadata, ensure_ascii=False),
                        }
                        self._upsert_one(collection, point_id, properties, list(item.values))

                    # Remove stale chunks only after all current objects were
                    # accepted. If this cleanup fails, the SQL outbox can replay.
                    existing = self._objects_for_document(collection, document_id)
                    for obj in existing:
                        if str(obj.uuid) not in keep_ids:
                            self._call(lambda object_id=str(obj.uuid): collection.data.delete_by_id(object_id))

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
        name = self._collection_name(space)
        with self._lock:
            if not self._call(lambda: self.client.collections.exists(name)):
                return []
            collection = self.client.collections.use(name)
            sdk = self._sdk()
            response = self._call(lambda: collection.query.near_vector(
                near_vector=list(vector),
                limit=limit,
                return_properties=["document_id", "chunk_id", "text", "metadata_json"],
                return_metadata=sdk["MetadataQuery"](distance=True),
            ))
        results = []
        for obj in response.objects:
            distance = float(obj.metadata.distance)
            results.append(SearchResult(
                document_id=str(obj.properties["document_id"]),
                chunk_id=str(obj.properties["chunk_id"]),
                text=str(obj.properties.get("text", "")),
                score=1.0 - distance,
                metadata=json.loads(obj.properties.get("metadata_json") or "{}"),
                source="weaviate-vector",
            ))
        return order_search_results(results)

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
                listed = self._call(self.client.collections.list_all)
                if isinstance(listed, dict):
                    all_names = list(listed)
                else:
                    all_names = [
                        item if isinstance(item, str) else getattr(item, "name", str(item))
                        for item in listed
                    ]
                names = [
                    name for name in all_names
                    if name.startswith(f"Selfmemo_{self.collection_prefix}_")
                ]
            deleted = 0
            for name in names:
                if not self._call(lambda: self.client.collections.exists(name)):
                    continue
                collection = self.client.collections.use(name)
                objects = self._objects_for_document(collection, document_id)
                for obj in objects:
                    if self._call(lambda object_id=str(obj.uuid): collection.data.delete_by_id(object_id)):
                        deleted += 1
            return deleted

    def list_vectors(self, *, space: EmbeddingSpace) -> list[dict[str, object]]:
        self._ensure_open()
        name = self._collection_name(space)
        with self._lock:
            if not self._call(lambda: self.client.collections.exists(name)):
                return []
            collection = self.client.collections.use(name)
            output = []
            for obj in collection.iterator(include_vector=True):
                vector = obj.vector
                if isinstance(vector, dict):
                    vector = next(iter(vector.values()), [])
                if callable(getattr(vector, "tolist", None)):
                    vector = vector.tolist()
                output.append({
                    "document_id": obj.properties.get("document_id", ""),
                    "chunk_id": obj.properties.get("chunk_id", ""),
                    "vector_json": json.dumps(vector),
                    "metadata_json": obj.properties.get("metadata_json") or "{}",
                    "text": obj.properties.get("text") or "",
                })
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

    def __enter__(self) -> "WeaviateVectorStore":
        self._ensure_open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
