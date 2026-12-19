"""Federated SQL lexical retrieval, primary/replica routing, and shared leases.

This module uses only the standard library. SQL ranking scores are not
comparable across engines, so federated retrieval combines ranks with RRF.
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
from .models import Chunk, Document, SearchResult


@dataclass(frozen=True, slots=True)
class SQLQueryFailure:
    backend_id: str
    error: str


@dataclass(frozen=True, slots=True)
class FederatedSQLSearchReport:
    successful_backends: tuple[str, ...]
    failures: tuple[SQLQueryFailure, ...]
    candidate_counts: tuple[tuple[str, int], ...]
    partial: bool


class FederatedSQLSearchError(RuntimeError):
    def __init__(self, report: FederatedSQLSearchReport) -> None:
        self.report = report
        detail = "; ".join(f"{item.backend_id}: {item.error}" for item in report.failures)
        super().__init__(f"all federated SQL searches failed: {detail}")


class SQLBackendRouter:
    """Primary-first SQL reads with replica fallback and a local circuit breaker.

    Mutations always target the configured primary. This router does not
    promote replicas or claim that replicas are current; read fallback may
    therefore return stale data.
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
        if isinstance(failure_threshold, bool) or not isinstance(failure_threshold, int) or failure_threshold < 1:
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
            if self._clock() - opened < self.recovery_timeout_seconds or backend_id in self._probes:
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

    def health(self) -> tuple[dict[str, object], ...]:
        now = self._clock()
        output = []
        for entry in self.registry.list(kind="sql"):
            backend_id = entry.descriptor.backend_id
            with self._lock:
                failures = self._failures.get(backend_id, 0)
                opened = self._opened_at.get(backend_id)
            retry = 0.0 if opened is None else max(
                0.0, self.recovery_timeout_seconds - (now - opened)
            )
            output.append({
                "backend_id": backend_id,
                "state": "closed" if opened is None else ("open" if retry > 0 else "half_open"),
                "consecutive_failures": failures,
                "retry_in_seconds": retry,
            })
        return tuple(output)

    def _candidates(self):
        primary = self.registry.resolve("sql")
        replicas = self.registry.list(kind="sql", role="replica")
        return (primary,) + tuple(
            item for item in replicas if item.descriptor.backend_id != primary.descriptor.backend_id
        )

    def _read(self, operation: str, *args, **kwargs):
        failures = []
        for entry in self._candidates():
            backend_id = entry.descriptor.backend_id
            if not self._allow(backend_id):
                failures.append(f"{backend_id}: circuit open")
                continue
            try:
                result = getattr(entry.provider, operation)(*args, **kwargs)
            except Exception as exc:
                classifier = getattr(entry.provider, "_is_transient_error", None)
                transient = (
                    bool(classifier(exc)) if callable(classifier)
                    else isinstance(exc, (ConnectionError, TimeoutError, OSError))
                )
                if not transient:
                    raise
                self._failure(backend_id)
                failures.append(f"{backend_id}: {type(exc).__name__}: {exc}")
                continue
            self._success(backend_id)
            if operation == "search":
                return [SearchResult(
                    document_id=item.document_id,
                    chunk_id=item.chunk_id,
                    text=item.text,
                    score=item.score,
                    metadata=dict(item.metadata),
                    source=f"routed:{backend_id}:{item.source}",
                ) for item in result]
            return result
        raise RuntimeError(f"no SQL backend available for {operation}: " + "; ".join(failures))

    def search(self, query: str, *, limit: int = 5) -> list[SearchResult]:
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        if not query.split():
            return []
        return self._read("search", query, limit=limit)

    def get_document(self, document_id: str) -> Document | None:
        return self._read("get_document", document_id)

    def upsert_document(self, document: Document, chunks: Sequence[Chunk]) -> None:
        primary = self.registry.resolve("sql")
        primary.provider.upsert_document(document, chunks)

    def delete_document(self, document_id: str) -> bool:
        primary = self.registry.resolve("sql")
        return primary.provider.delete_document(document_id)

    def __getattr__(self, name: str):
        # Preserve optional SQL adapter capabilities such as durable outbox,
        # embedding-space migration, and consistency inspection on the primary.
        if name.startswith("_"):
            raise AttributeError(name)
        registry = self.__dict__.get("registry")
        if registry is None:
            raise AttributeError(name)
        primary = registry.resolve("sql")
        try:
            return getattr(primary.provider, name)
        except AttributeError:
            raise AttributeError(name) from None


class FederatedSQLSearch:
    """Parallel lexical search over independent SQL stores with N-way weighted RRF.

    Replica roles are excluded by default: querying replicated copies as
    independent corpora would overweight duplicated evidence.
    """

    def __init__(
        self,
        registry: BackendRegistry,
        *,
        backend_ids: Sequence[str] | None = None,
        rrf_k: int = 60,
        max_workers: int = 8,
        backend_weights: Mapping[str, float] | None = None,
        search_method: str = "search",
    ) -> None:
        if search_method not in {"search", "search_native"}:
            raise ValueError("search_method must be 'search' or 'search_native'")
        if not isinstance(registry, BackendRegistry):
            raise TypeError("registry must be a BackendRegistry")
        if isinstance(rrf_k, bool) or not isinstance(rrf_k, int) or rrf_k < 1:
            raise ValueError("rrf_k must be a positive integer")
        if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
            raise ValueError("max_workers must be a positive integer")
        if backend_ids is None:
            ids = [
                item.descriptor.backend_id for item in registry.list(kind="sql")
                if item.descriptor.role != "replica"
            ]
        else:
            if isinstance(backend_ids, (str, bytes)):
                raise TypeError("backend_ids must be a sequence of backend IDs")
            ids = list(backend_ids)
        if not ids:
            raise ValueError("at least one SQL backend must be selected")
        if any(not isinstance(item, str) or not item.strip() for item in ids):
            raise ValueError("backend IDs must be non-empty strings")
        if len(set(ids)) != len(ids):
            raise ValueError("backend_ids must not contain duplicates")
        for backend_id in ids:
            registry.require("sql", backend_id)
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
        self.search_method = search_method
        self._last_report: FederatedSQLSearchReport | None = None
        self._report_lock = RLock()

    @property
    def last_report(self) -> FederatedSQLSearchReport | None:
        with self._report_lock:
            return self._last_report

    def search_with_report(
        self, query: str, *, limit: int = 5, candidate_limit: int | None = None,
    ) -> tuple[list[SearchResult], FederatedSQLSearchReport]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        if candidate_limit is None:
            candidate_limit = max(limit * 4, 20)
        if (isinstance(candidate_limit, bool) or not isinstance(candidate_limit, int)
                or candidate_limit < limit):
            raise ValueError("candidate_limit must be an integer greater than or equal to limit")
        entries = [
            (backend_id, self.registry.require("sql", backend_id).provider)
            for backend_id in self.backend_ids
        ]
        results_by_backend: dict[str, list[SearchResult]] = {}
        failures: list[SQLQueryFailure] = []
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(entries))) as executor:
            futures = {
                executor.submit(getattr(provider, self.search_method), query, limit=candidate_limit): backend_id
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
                    failures.append(SQLQueryFailure(backend_id, f"{type(exc).__name__}: {exc}"))

        successful = tuple(item for item in self.backend_ids if item in results_by_backend)
        report = FederatedSQLSearchReport(
            successful_backends=successful,
            failures=tuple(sorted(failures, key=lambda item: self.backend_ids.index(item.backend_id))),
            candidate_counts=tuple((item, len(results_by_backend[item])) for item in successful),
            partial=bool(failures) and bool(successful),
        )
        with self._report_lock:
            self._last_report = report
        if not successful:
            raise FederatedSQLSearchError(report)

        fused: dict[tuple[str, str], dict[str, object]] = {}
        for backend_id in self.backend_ids:
            items = results_by_backend.get(backend_id)
            if items is None:
                continue
            seen: set[tuple[str, str]] = set()
            weight = float(self.backend_weights.get(backend_id, 1.0))
            for rank, item in enumerate(items, start=1):
                key = (item.document_id, item.chunk_id)
                if key in seen:
                    continue
                seen.add(key)
                contribution = weight / (self.rrf_k + rank)
                current = fused.get(key)
                if current is None:
                    fused[key] = {
                        "item": item, "score": contribution, "sources": [backend_id],
                        "first_backend": self.backend_ids.index(backend_id), "first_rank": rank,
                    }
                else:
                    current["score"] = float(current["score"]) + contribution
                    current["sources"].append(backend_id)
        ranked = sorted(
            fused.values(),
            key=lambda item: (
                -float(item["score"]), int(item["first_backend"]), int(item["first_rank"]),
                str(item["item"].document_id), str(item["item"].chunk_id),
            ),
        )
        output = []
        for item in ranked[:limit]:
            result = item["item"]
            output.append(SearchResult(
                document_id=result.document_id,
                chunk_id=result.chunk_id,
                text=result.text,
                score=float(item["score"]),
                metadata=dict(result.metadata),
                source="federated-sql:" + ",".join(item["sources"]),
            ))
        return output, report

    def search(self, query: str, *, limit: int = 5) -> list[SearchResult]:
        results, _ = self.search_with_report(query, limit=limit)
        return results


@dataclass(frozen=True, slots=True)
class SQLLease:
    lease_name: str
    owner_id: str
    fencing_token: int


class SQLLeaseCoordinator:
    """Cross-process lease coordinator backed by one shared SQL database.

    All participants must use the same database and unique owner IDs. Fencing
    tokens are monotonically increased on ownership changes. The protected
    resource must reject stale tokens; otherwise a paused former owner could
    still perform writes after its lease expires.
    """

    def __init__(self, provider, *, owner_id: str) -> None:
        if not isinstance(owner_id, str) or not owner_id.strip() or len(owner_id) > 255:
            raise ValueError("owner_id must be a non-empty string of at most 255 characters")
        for name in ("acquire_coordination_lease", "renew_coordination_lease", "release_coordination_lease"):
            if not callable(getattr(provider, name, None)):
                raise TypeError(f"provider does not support {name}")
        self.provider = provider
        self.owner_id = owner_id.strip()

    def acquire(self, lease_name: str, *, ttl_seconds: float = 30.0) -> SQLLease | None:
        result = self.provider.acquire_coordination_lease(
            lease_name, self.owner_id, ttl_seconds=ttl_seconds
        )
        if result is None:
            return None
        return SQLLease(result["lease_name"], result["owner_id"], int(result["fencing_token"]))

    def renew(self, lease: SQLLease, *, ttl_seconds: float = 30.0) -> bool:
        if not isinstance(lease, SQLLease) or lease.owner_id != self.owner_id:
            raise ValueError("lease must belong to this coordinator")
        return self.provider.renew_coordination_lease(
            lease.lease_name, self.owner_id, lease.fencing_token, ttl_seconds=ttl_seconds
        )

    def release(self, lease: SQLLease) -> bool:
        if not isinstance(lease, SQLLease) or lease.owner_id != self.owner_id:
            raise ValueError("lease must belong to this coordinator")
        return self.provider.release_coordination_lease(
            lease.lease_name, self.owner_id, lease.fencing_token
        )
