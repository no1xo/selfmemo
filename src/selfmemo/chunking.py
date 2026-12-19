"""Deterministic text chunking without third-party dependencies."""
from __future__ import annotations

import hashlib
import re

from .models import Chunk, Document


def chunk_document(document: Document, *, chunk_size: int = 800, overlap: int = 120) -> list[Chunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    text = re.sub(r"\s+", " ", document.text).strip()
    chunks: list[Chunk] = []
    start = 0
    ordinal = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start + chunk_size // 2:
                end = boundary
        part = text[start:end].strip()
        if part:
            digest = hashlib.sha256(f"{document.id}:{ordinal}:{part}".encode()).hexdigest()[:20]
            chunks.append(Chunk(
                id=f"{document.id}:{digest}",
                document_id=document.id,
                text=part,
                ordinal=ordinal,
                metadata=dict(document.metadata),
            ))
            ordinal += 1
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks
