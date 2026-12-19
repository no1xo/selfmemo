"""Local-first, provider-independent memory and RAG primitives."""

from .models import Document, SearchResult
from .rag import RAGEngine
from .sqlite_store import SQLiteStore

__all__ = ["Document", "RAGEngine", "SQLiteStore", "SearchResult"]
__version__ = "0.1.0"
