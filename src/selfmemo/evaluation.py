"""Offline, provider-neutral retrieval evaluation and benchmarking."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from time import perf_counter
from typing import Callable, Mapping, Sequence

from .models import MemoryRecall, MemoryRecord, SearchResult


@dataclass(frozen=True, slots=True)
class EvaluationQuery:
    id: str
    query: str
    relevant_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.id, str):
            raise TypeError("evaluation query id must be a string")
        if not self.id.strip():
            raise ValueError("evaluation query id must not be empty")
        if not isinstance(self.query, str) or not self.query.strip():
            raise ValueError("evaluation query text must not be empty")
        if isinstance(self.relevant_ids, (str, bytes)):
            raise TypeError("relevant_ids must be a sequence of ids, not a string")
        ids = tuple(self.relevant_ids)
        if any(not isinstance(value, str) or not value.strip() for value in ids):
            raise ValueError("relevant ids must be non-empty strings")
        if len(ids) != len(set(ids)):
            raise ValueError("relevant ids must be unique")
        object.__setattr__(self, "relevant_ids", ids)


@dataclass(frozen=True, slots=True)
class EvaluationDataset:
    queries: tuple[EvaluationQuery, ...]
    name: str = "default"

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("dataset name must not be empty")
        queries = tuple(self.queries)
        if any(not isinstance(item, EvaluationQuery) for item in queries):
            raise TypeError("dataset queries must be EvaluationQuery instances")
        ids = [item.id for item in queries]
        if len(ids) != len(set(ids)):
            raise ValueError("evaluation query ids must be unique")
        object.__setattr__(self, "queries", queries)


@dataclass(frozen=True, slots=True)
class EvaluationMetrics:
    precision_at_k: float
    recall_at_k: float
    mrr: float
    ndcg_at_k: float
    mean_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    query_count: int
    k: int


@dataclass(frozen=True, slots=True)
class QueryEvaluation:
    query_id: str
    retrieved_ids: tuple[str, ...]
    precision_at_k: float
    recall_at_k: float
    reciprocal_rank: float
    ndcg_at_k: float
    latency_ms: float


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    dataset_name: str
    provider_name: str
    metrics: EvaluationMetrics
    query_results: tuple[QueryEvaluation, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        return {
            "dataset_name": self.dataset_name,
            "provider_name": self.provider_name,
            "metrics": asdict(self.metrics),
            "query_results": [asdict(item) for item in self.query_results],
        }

    def to_json(self, *, indent: int = 2) -> str:
        if indent < 0:
            raise ValueError("indent must not be negative")
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, indent=indent, allow_nan=False)


Retriever = Callable[[str, int], Sequence[object]]


def _result_id(result: object) -> str:
    if isinstance(result, SearchResult):
        value = result.document_id
    elif isinstance(result, MemoryRecall):
        value = result.memory.id
    elif isinstance(result, MemoryRecord):
        value = result.id
    elif isinstance(result, Mapping):
        value = result.get("document_id") or result.get("memory_id") or result.get("id")
    else:
        value = getattr(result, "document_id", None)
        if value is None:
            memory = getattr(result, "memory", None)
            value = getattr(memory, "id", None) if memory is not None else getattr(result, "id", None)
    if not isinstance(value, str) or not value.strip():
        raise ValueError("retrieval result must expose a non-empty document_id, memory.id, or id")
    return value


def _percentile(values: Sequence[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


class RetrievalEvaluator:
    """Evaluate a retriever against document- or memory-level relevance judgments."""

    def evaluate(
        self,
        dataset: EvaluationDataset,
        retriever: Retriever,
        *,
        k: int = 5,
        provider_name: str = "provider",
    ) -> EvaluationReport:
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError("k must be an integer")
        if k <= 0:
            raise ValueError("k must be positive")
        if not callable(retriever):
            raise TypeError("retriever must be callable")
        if not provider_name or not provider_name.strip():
            raise ValueError("provider_name must not be empty")

        per_query: list[QueryEvaluation] = []
        for item in dataset.queries:
            started = perf_counter()
            raw_results = retriever(item.query, k)
            latency_ms = (perf_counter() - started) * 1000.0
            if raw_results is None:
                raise TypeError("retriever must return a sequence, not None")
            retrieved: list[str] = []
            seen: set[str] = set()
            for result in raw_results:
                result_id = _result_id(result)
                if result_id not in seen:
                    seen.add(result_id)
                    retrieved.append(result_id)
                if len(retrieved) == k:
                    break

            relevant = set(item.relevant_ids)
            hits = [1 if result_id in relevant else 0 for result_id in retrieved]
            precision = sum(hits) / k
            recall = sum(hits) / len(relevant) if relevant else 0.0
            reciprocal_rank = next((1.0 / rank for rank, hit in enumerate(hits, 1) if hit), 0.0)
            dcg = sum(hit / math.log2(rank + 1) for rank, hit in enumerate(hits, 1))
            ideal_hits = min(len(relevant), k)
            idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
            ndcg = dcg / idcg if idcg else 0.0
            per_query.append(QueryEvaluation(
                query_id=item.id, retrieved_ids=tuple(retrieved),
                precision_at_k=precision, recall_at_k=recall,
                reciprocal_rank=reciprocal_rank, ndcg_at_k=ndcg,
                latency_ms=latency_ms,
            ))

        count = len(per_query)
        latencies = [item.latency_ms for item in per_query]
        def mean(attribute: str) -> float:
            return sum(getattr(item, attribute) for item in per_query) / count if count else 0.0

        metrics = EvaluationMetrics(
            precision_at_k=mean("precision_at_k"),
            recall_at_k=mean("recall_at_k"),
            mrr=mean("reciprocal_rank"),
            ndcg_at_k=mean("ndcg_at_k"),
            mean_latency_ms=sum(latencies) / count if count else 0.0,
            p50_latency_ms=_percentile(latencies, 0.50),
            p95_latency_ms=_percentile(latencies, 0.95),
            query_count=count,
            k=k,
        )
        return EvaluationReport(dataset.name, provider_name, metrics, tuple(per_query))


class BenchmarkRunner:
    """Run the same dataset and evaluator protocol against multiple retrievers."""

    def __init__(self, evaluator: RetrievalEvaluator | None = None) -> None:
        self.evaluator = evaluator or RetrievalEvaluator()

    def run(
        self,
        dataset: EvaluationDataset,
        providers: Mapping[str, Retriever],
        *,
        k: int = 5,
    ) -> dict[str, EvaluationReport]:
        if not providers:
            raise ValueError("at least one provider is required")
        reports: dict[str, EvaluationReport] = {}
        for name in sorted(providers):
            reports[name] = self.evaluator.evaluate(
                dataset, providers[name], k=k, provider_name=name
            )
        return reports
