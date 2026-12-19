"""Federated vector retrieval, replica replication, and health-aware routing.

All coordination is in-process and dependency-free. The registry and adapters
remain caller-owned. Writes never promote a replica implicitly: the configured
primary remains the single write authority until an operator changes topology.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import math
from numbers import Real
from threading import RLock
import time
from typing import Mapping, Sequence

from .backends import BackendRegistry
from .models import EmbeddingSpace, SearchResult, VectorRecord


@dataclass(frozen=True, slots=True)
class BackendQueryFailure:
    backend_id: str
    error: str


@dataclass(frozen=True, slots=True)
class FederatedSearchReport:
    successful_backends: tuple[str, ...]
    failures: tuple[BackendQueryFailure, ...]
    candidate_counts: tuple[tuple[str, int], ...]
    partial: bool


class FederatedSearchError(RuntimeError):
    def __init__(self, report: FederatedSearchReport) -> None:
        self.report = report
        detail = "; ".join(f"{item.backend_id}: {item.error}" for item in report.failures)
        super().__init__(f"all federated vector searches failed: {detail}")


class ReplicaSyncError(RuntimeError):
    def __init__(self, operation: str, failures: Mapping[str, str]) -> None:
        self.operation = operation
        self.failures = dict(failures)
        super().__init__(
            f"{operation} reached the primary but failed on replicas: "
            + "; ".join(f"{key}: {value}" for key, value in self.failures.items())
        )


@dataclass(frozen=True, slots=True)
class BackendHealth:
    backend_id: str
    state: str
    consecutive_failures: int
    retry_in_seconds: float


class VectorBackendRouter:
    """Primary-first reads with replica fallback and per-backend circuit breakers.

    Writes and deletes target only the configured primary. A read fallback does
    not imply write promotion, because that could create split-brain histories.
    """

    def __init__(
        self,
        registry: BackendRegistry,
        *,
        failure_threshold: int = 2,
        recovery_timeout_seconds: float = 30.0,
        clock=time.monotonic,
    ) -> None:
        if not isinstance(registry, BackendRegistry):
            raise TypeError("registry must be a BackendRegistry")
        if isinstance(failure_threshold, bool) or not isinstance(failure_threshold, int) or failure_threshold <= 0:
            raise ValueError("failure_threshold must be a positive integer")
        if (isinstance(recovery_timeout_seconds, bool)
                or not isinstance(recovery_timeout_seconds, Real)
                or not math.isfinite(recovery_timeout_seconds)
                or recovery_timeout_seconds <= 0):
            raise ValueError("recovery_timeout_seconds must be finite and positive")
        if not callable(clock):
            raise TypeError("clock must be callable")
        self.registry = registry
        self.failure_threshold = failure_threshold
        self.recovery_timeout_seconds = float(recovery_timeout_seconds)
        self._clock = clock
        self._lock = RLock()
        self._failures: dict[str, int] = {}
        self._opened_at: dict[str, float] = {}
        self._probes: set[str] = set()

    def _allow(self, backend_id: str) -> bool:
        with self._lock:
            opened = self._opened_at.get(backend_id)
            if opened is None:
                return True
            if self._clock() - opened < self.recovery_timeout_seconds:
                return False
            if backend_id in self._probes:
                return False
            self._probes.add(backend_id)
            return True

    def _success(self, backend_id: str) -> None:
        with self._lock:
            self._failures.pop(backend_id, None)
            self._opened_at.pop(backend_id, None)
            self._probes.discard(backend_id)

    def _failure(self, backend_id: str) -> None:
        with self._lock:
            count = self._failures.get(backend_id, 0) + 1
            self._failures[backend_id] = count
            self._probes.discard(backend_id)
            if count >= self.failure_threshold or backend_id in self._opened_at:
                self._opened_at[backend_id] = self._clock()

    def health(self) -> tuple[BackendHealth, ...]:
        now = self._clock()
        entries = self.registry.list(kind="vector")
        output = []
        for entry in entries:
            backend_id = entry.descriptor.backend_id
            with self._lock:
                failures = self._failures.get(backend_id, 0)
                opened = self._opened_at.get(backend_id)
            if opened is None:
                state, retry = "closed", 0.0
            else:
                retry = max(0.0, self.recovery_timeout_seconds - (now - opened))
                state = "open" if retry > 0 else "half_open"
            output.append(BackendHealth(backend_id, state, failures, retry))
        return tuple(output)

    def _primary_and_replicas(self):
        primary = self.registry.resolve("vector")
        replicas = self.registry.list(kind="vector", role="replica")
        return primary, tuple(item for item in replicas if item.descriptor.backend_id != primary.descriptor.backend_id)

    def upsert_vectors(self, records: Sequence[VectorRecord]) -> None:
        primary, _ = self._primary_and_replicas()
        backend_id = primary.descriptor.backend_id
        try:
            primary.provider.upsert_vectors(records)
        except Exception:
            self._failure(backend_id)
            raise
        self._success(backend_id)

    def delete_document(self, document_id: str, *, space: EmbeddingSpace | None = None) -> int:
        primary, _ = self._primary_and_replicas()
        backend_id = primary.descriptor.backend_id
        try:
            result = primary.provider.delete_document(document_id, space=space)
        except Exception:
            self._failure(backend_id)
            raise
        self._success(backend_id)
        return result

    def search_vectors(
        self, query_vector: Sequence[float], *, space: EmbeddingSpace, limit: int = 5,
    ) -> list[SearchResult]:
        primary, replicas = self._primary_and_replicas()
        candidates = (primary,) + replicas
        failures: list[str] = []
        for entry in candidates:
            backend_id = entry.descriptor.backend_id
            if not self._allow(backend_id):
                failures.append(f"{backend_id}: circuit open")
                continue
            try:
                results = entry.provider.search_vectors(query_vector, space=space, limit=limit)
            except Exception as exc:
                self._failure(backend_id)
                failures.append(f"{backend_id}: {type(exc).__name__}: {exc}")
                continue
            self._success(backend_id)
            return [SearchResult(
                document_id=item.document_id,
                chunk_id=item.chunk_id,
                text=item.text,
                score=item.score,
                metadata=dict(item.metadata),
                source=f"routed:{backend_id}:{item.source}",
            ) for item in results]
        raise RuntimeError("no vector backend available for read: " + "; ".join(failures))

    def __getattr__(self, name: str):
        # Intentionally do not proxy unknown adapter capabilities.
        raise AttributeError(name)


class ReplicatedVectorStore:
    """Idempotent primary-first writes with explicit replica error propagation.

    The caller's durable outbox should retry after ReplicaSyncError. Since
    VectorStore upserts/deletes are expected to be idempotent, replay repairs
    replicas without introducing a distributed transaction.
    """

    def __init__(self, registry: BackendRegistry, *, router: VectorBackendRouter | None = None) -> None:
        if not isinstance(registry, BackendRegistry):
            raise TypeError("registry must be a BackendRegistry")
        if router is not None and router.registry is not registry:
            raise ValueError("router must use the same BackendRegistry")
        self.registry = registry
        self.router = router or VectorBackendRouter(registry)

    def _targets(self):
        primary = self.registry.resolve("vector")
        replicas = self.registry.list(kind="vector", role="replica")
        return primary, tuple(
            item for item in replicas
            if item.descriptor.backend_id != primary.descriptor.backend_id
        )

    def upsert_vectors(self, records: Sequence[VectorRecord]) -> None:
        primary, replicas = self._targets()
        self.router.upsert_vectors(records)
        failures = {}
        for replica in replicas:
            try:
                replica.provider.upsert_vectors(records)
            except Exception as exc:
                failures[replica.descriptor.backend_id] = f"{type(exc).__name__}: {exc}"
        if failures:
            raise ReplicaSyncError("upsert_vectors", failures)

    def delete_document(self, document_id: str, *, space: EmbeddingSpace | None = None) -> int:
        primary, replicas = self._targets()
        deleted = self.router.delete_document(document_id, space=space)
        failures = {}
        for replica in replicas:
            try:
                replica.provider.delete_document(document_id, space=space)
            except Exception as exc:
                failures[replica.descriptor.backend_id] = f"{type(exc).__name__}: {exc}"
        if failures:
            raise ReplicaSyncError("delete_document", failures)
        return deleted

    def search_vectors(
        self, query_vector: Sequence[float], *, space: EmbeddingSpace, limit: int = 5,
    ) -> list[SearchResult]:
        return self.router.search_vectors(query_vector, space=space, limit=limit)

    def list_vectors(self, *, space: EmbeddingSpace) -> list[dict[str, object]]:
        primary, _ = self._targets()
        inspector = getattr(primary.provider, "list_vectors", None)
        if not callable(inspector):
            raise NotImplementedError(
                f"primary backend {primary.descriptor.backend_id} does not support vector inventory"
            )
        return inspector(space=space)

    def close(self) -> None:
        # The registry owns provider lifetimes; this wrapper does not close them.
        pass


class FederatedVectorStore:
    """Parallel search across independent vector backends with N-way weighted RRF.

    Replica-role backends are excluded by default to avoid counting duplicate
    copies as independent relevance signals. Explicit backend_ids may include
    replicas when that is intentionally desired.
    """

    def __init__(
        self,
        registry: BackendRegistry,
        *,
        backend_ids: Sequence[str] | None = None,
        rrf_k: int = 60,
        max_workers: int = 8,
        backend_weights: Mapping[str, float] | None = None,
    ) -> None:
        if not isinstance(registry, BackendRegistry):
            raise TypeError("registry must be a BackendRegistry")
        if isinstance(rrf_k, bool) or not isinstance(rrf_k, int) or rrf_k < 1:
            raise ValueError("rrf_k must be a positive integer")
        if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
            raise ValueError("max_workers must be a positive integer")
        if backend_ids is None:
            ids = [
                item.descriptor.backend_id for item in registry.list(kind="vector")
                if item.descriptor.role != "replica"
            ]
        else:
            if isinstance(backend_ids, (str, bytes)):
                raise TypeError("backend_ids must be a sequence of backend IDs")
            ids = list(backend_ids)
        if not ids:
            raise ValueError("at least one vector backend must be selected")
        if any(not isinstance(item, str) or not item.strip() for item in ids):
            raise ValueError("backend IDs must be non-empty strings")
        if len(set(ids)) != len(ids):
            raise ValueError("backend_ids must not contain duplicates")
        for backend_id in ids:
            registry.require("vector", backend_id)
        weights = dict(backend_weights or {})
        if set(weights) - set(ids):
            raise ValueError("backend_weights contains an unselected backend ID")
        for backend_id, weight in weights.items():
            if isinstance(weight, bool) or not isinstance(weight, Real) or not math.isfinite(weight) or weight <= 0:
                raise ValueError(f"weight for {backend_id} must be finite and positive")
        self.registry = registry
        self.backend_ids = tuple(ids)
        self.rrf_k = rrf_k
        self.max_workers = max_workers
        self.backend_weights = weights
        self._last_report: FederatedSearchReport | None = None
        self._report_lock = RLock()

    @property
    def last_report(self) -> FederatedSearchReport | None:
        with self._report_lock:
            return self._last_report

    def search_with_report(
        self,
        query_vector: Sequence[float],
        *,
        space: EmbeddingSpace,
        limit: int = 5,
        candidate_limit: int | None = None,
    ) -> tuple[list[SearchResult], FederatedSearchReport]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        if candidate_limit is None:
            candidate_limit = max(limit * 4, 20)
        if (isinstance(candidate_limit, bool) or not isinstance(candidate_limit, int)
                or candidate_limit < limit):
            raise ValueError("candidate_limit must be an integer greater than or equal to limit")
        entries = [(backend_id, self.registry.require("vector", backend_id).provider)
                   for backend_id in self.backend_ids]
        results_by_backend: dict[str, list[SearchResult]] = {}
        failures: list[BackendQueryFailure] = []
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(entries))) as executor:
            futures = {
                executor.submit(
                    provider.search_vectors, query_vector, space=space, limit=candidate_limit
                ): backend_id
                for backend_id, provider in entries
            }
            for future in as_completed(futures):
                backend_id = futures[future]
                try:
                    results = list(future.result())
                    if any(not isinstance(item, SearchResult) for item in results):
                        raise TypeError("backend returned a non-SearchResult item")
                    results_by_backend[backend_id] = results
                except Exception as exc:
                    failures.append(BackendQueryFailure(
                        backend_id, f"{type(exc).__name__}: {exc}"
                    ))

        ordered_success = tuple(
            backend_id for backend_id in self.backend_ids if backend_id in results_by_backend
        )
        report = FederatedSearchReport(
            successful_backends=ordered_success,
            failures=tuple(sorted(failures, key=lambda item: self.backend_ids.index(item.backend_id))),
            candidate_counts=tuple(
                (backend_id, len(results_by_backend[backend_id]))
                for backend_id in ordered_success
            ),
            partial=bool(failures) and bool(ordered_success),
        )
        with self._report_lock:
            self._last_report = report
        if not ordered_success:
            raise FederatedSearchError(report)

        fused: dict[tuple[str, str], dict[str, object]] = {}
        for backend_id in self.backend_ids:
            items = results_by_backend.get(backend_id)
            if items is None:
                continue
            weight = float(self.backend_weights.get(backend_id, 1.0))
            seen_from_backend = set()
            for rank, item in enumerate(items, start=1):
                key = (item.document_id, item.chunk_id)
                if key in seen_from_backend:
                    continue
                seen_from_backend.add(key)
                contribution = weight / (self.rrf_k + rank)
                current = fused.get(key)
                if current is None:
                    fused[key] = {
                        "item": item,
                        "score": contribution,
                        "sources": [backend_id],
                        "first_backend": self.backend_ids.index(backend_id),
                        "first_rank": rank,
                    }
                else:
                    current["score"] = float(current["score"]) + contribution
                    current["sources"].append(backend_id)

        ranked = sorted(
            fused.values(),
            key=lambda item: (
                -float(item["score"]),
                int(item["first_backend"]),
                int(item["first_rank"]),
                str(item["item"].document_id),
                str(item["item"].chunk_id),
            ),
        )
        output = []
        for entry in ranked[:limit]:
            item = entry["item"]
            sources = ",".join(entry["sources"])
            output.append(SearchResult(
                document_id=item.document_id,
                chunk_id=item.chunk_id,
                text=item.text,
                score=float(entry["score"]),
                metadata=dict(item.metadata),
                source=f"federated:{sources}",
            ))
        return output, report

    def search_vectors(
        self, query_vector: Sequence[float], *, space: EmbeddingSpace, limit: int = 5,
    ) -> list[SearchResult]:
        results, _ = self.search_with_report(
            query_vector, space=space, limit=limit,
        )
        return results

    def upsert_vectors(self, records: Sequence[VectorRecord]) -> None:
        primary = self.registry.resolve("vector")
        primary.provider.upsert_vectors(records)

    def delete_document(self, document_id: str, *, space: EmbeddingSpace | None = None) -> int:
        primary = self.registry.resolve("vector")
        return primary.provider.delete_document(document_id, space=space)
