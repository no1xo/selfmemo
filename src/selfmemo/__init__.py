"""Local-first, provider-independent memory and RAG primitives."""
from .models import Document, EmbeddingSpace, SearchResult, VectorRecord
from .rag import RAGEngine
from .sqlite_store import SQLiteStore
from .vector_store import SQLiteVectorStore

__all__ = ["Document", "EmbeddingSpace", "RAGEngine", "SQLiteStore",
           "SQLiteVectorStore", "SearchResult", "VectorRecord"]
__version__ = "0.2.0"
