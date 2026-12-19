"""Local-first, provider-independent memory and RAG primitives."""
from .memory import MemoryEngine
from .memory_store import SQLiteMemoryStore
from .models import (
    Document, EmbeddingSpace, MemoryRecall, MemoryRecord,
    SearchResult, VectorRecord,
)
from .rag import RAGEngine
from .sqlite_store import SQLiteStore
from .vector_store import SQLiteVectorStore

__all__ = [
    "Document", "EmbeddingSpace", "MemoryEngine", "MemoryRecall", "MemoryRecord",
    "RAGEngine", "SQLiteMemoryStore", "SQLiteStore", "SQLiteVectorStore",
    "SearchResult", "VectorRecord",
]
__version__ = "0.3.0"
