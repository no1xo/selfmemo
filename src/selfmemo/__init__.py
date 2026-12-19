"""Local-first, provider-independent memory, RAG, and context assembly primitives."""
from .context import ContextAssembler, ContextCandidate, ContextFormatter, ContextPolicy, ContextReport, TokenBudget, TokenCounter, Utf8ByteCounter
from .evaluation import BenchmarkRunner, EvaluationDataset, EvaluationMetrics, EvaluationQuery, EvaluationReport, QueryEvaluation, RetrievalEvaluator
from .memory import MemoryEngine
from .memory_store import SQLiteMemoryStore
from .models import Document, EmbeddingSpace, MemoryRecall, MemoryRecord, SearchResult, VectorRecord
from .rag import RAGEngine
from .sqlite_store import SQLiteStore
from .vector_store import SQLiteVectorStore

__all__ = [
    "BenchmarkRunner", "ContextAssembler", "ContextCandidate", "ContextFormatter",
    "ContextPolicy", "ContextReport", "Document", "EmbeddingSpace", "EvaluationDataset",
    "EvaluationMetrics", "EvaluationQuery", "EvaluationReport", "MemoryEngine",
    "MemoryRecall", "MemoryRecord", "QueryEvaluation", "RAGEngine",
    "RetrievalEvaluator", "SQLiteMemoryStore", "SQLiteStore", "SQLiteVectorStore",
    "SearchResult", "TokenBudget", "TokenCounter", "Utf8ByteCounter", "VectorRecord",
]
__version__ = "0.5.0"
