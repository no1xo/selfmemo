"""Optional CPU-oriented FastEmbed backend; FastEmbed remains an extra dependency."""
from __future__ import annotations

from collections.abc import Sequence
from os import PathLike
from typing import Any

from .embedding import EmbeddingBackend


class FastEmbedBackend:
    """Adapt Qdrant FastEmbed TextEmbedding to the selfmemo backend contract.

    FastEmbed's synchronous inference API has no cancellation/timeout argument.
    Use ProviderExecutionPolicy(timeout_seconds=None) with this backend.
    The caller owns this backend and its model lifecycle.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        *,
        cache_dir: str | PathLike[str] | None = None,
        local_files_only: bool = False,
        model: Any | None = None,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        if type(local_files_only) is not bool:
            raise TypeError("local_files_only must be a boolean")

        self.model_name = model_name.strip()
        if model is None:
            try:
                from fastembed import TextEmbedding
            except ImportError as exc:
                raise ImportError(
                    "FastEmbed is optional; install selfmemo with the "
                    "'fastembed' extra to use FastEmbedBackend"
                ) from exc
            model = TextEmbedding(
                model_name=self.model_name,
                cache_dir=str(cache_dir) if cache_dir is not None else None,
                local_files_only=local_files_only,
            )

        if not callable(getattr(model, "embed", None)):
            raise TypeError("model must provide a callable embed method")
        self._model = model

    @property
    def embedding_size(self) -> int:
        size = getattr(self._model, "embedding_size", None)
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise ValueError("FastEmbed model must expose a positive embedding_size")
        return size

    def embed(
        self,
        texts: Sequence[str],
        *,
        timeout_seconds: float | None,
    ) -> tuple[tuple[float, ...], ...]:
        if timeout_seconds is not None:
            raise ValueError(
                "FastEmbed does not support cancellable inference timeouts; "
                "configure ProviderExecutionPolicy(timeout_seconds=None)"
            )
        if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
            raise TypeError("texts must be a sequence of strings")
        if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("texts must contain non-empty strings")

        vectors = []
        for vector in self._model.embed(tuple(texts)):
            # FastEmbed yields NumPy arrays. Convert to ordinary Python values
            # without normalization so the core's strict validator can inspect them.
            tolist = getattr(vector, "tolist", None)
            values = tolist() if callable(tolist) else vector
            if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
                raise TypeError("FastEmbed must yield one-dimensional vectors")
            vectors.append(tuple(values))
        return tuple(vectors)
