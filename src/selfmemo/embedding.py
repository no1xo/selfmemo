"""Provider-independent embedding adapter with strict output validation."""
from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Real
from typing import Any, Protocol

from .adapter import ProviderAdapterBase, ProviderExecutionPolicy
from .models import EmbeddingSpace
from .ports import EmbeddingProvider
from .providers import ProviderDescriptor


class EmbeddingBackend(Protocol):
    """Backend contract; implementations must enforce the supplied timeout."""

    def embed(
        self,
        texts: Sequence[str],
        *,
        timeout_seconds: float | None,
    ) -> Sequence[Sequence[float]]:
        ...


class EmbeddingProviderAdapter(ProviderAdapterBase):
    """Adapt an injected embedding backend to the EmbeddingProvider contract.

    The backend is caller-owned. This adapter validates inputs and outputs,
    while ProviderAdapterBase supplies retry and lifecycle coordination.
    """

    required_capability = "embedding.generate"

    def __init__(
        self,
        descriptor: ProviderDescriptor,
        space: EmbeddingSpace,
        backend: EmbeddingBackend,
        *,
        execution_policy: ProviderExecutionPolicy | None = None,
    ) -> None:
        if not isinstance(descriptor, ProviderDescriptor):
            raise TypeError("descriptor must be a ProviderDescriptor")
        if not isinstance(space, EmbeddingSpace):
            raise TypeError("space must be an EmbeddingSpace")
        if not callable(getattr(backend, "embed", None)):
            raise TypeError("backend must provide a callable embed method")

        declared = {item.name for item in descriptor.capabilities}
        if self.required_capability not in declared:
            raise ValueError(
                "provider descriptor must declare capability: "
                f"{self.required_capability}"
            )

        super().__init__(descriptor, execution_policy=execution_policy)
        self._space = space
        self._backend = backend

    @property
    def space(self) -> EmbeddingSpace:
        return self._space

    def embed(self, texts: Sequence[str]) -> tuple[tuple[Real, ...], ...]:
        if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
            raise TypeError("texts must be a sequence of strings")
        if not texts:
            raise ValueError("texts must not be empty")
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("texts must contain non-empty strings")

        result = self.execute(self.required_capability, tuple(texts))

        if isinstance(result, (str, bytes)) or not isinstance(result, Sequence):
            raise TypeError("embedding backend must return a sequence of vectors")
        if len(result) != len(texts):
            raise ValueError(
                "embedding backend returned a different number of vectors "
                "than requested"
            )

        validated: list[tuple[Real, ...]] = []
        for index, vector in enumerate(result):
            if isinstance(vector, (str, bytes)) or not isinstance(vector, Sequence):
                raise TypeError(
                    f"embedding vector at index {index} must be a sequence"
                )
            if len(vector) != self._space.dimensions:
                raise ValueError(
                    f"embedding vector at index {index} has dimension "
                    f"{len(vector)}; expected {self._space.dimensions}"
                )

            values: list[Real] = []
            for value in vector:
                if isinstance(value, bool) or not isinstance(value, Real):
                    raise TypeError("embedding values must be real numbers")
                try:
                    finite = math.isfinite(value)
                except (OverflowError, TypeError, ValueError):
                    finite = False
                if not finite:
                    raise ValueError("embedding values must be finite")
                values.append(value)

            if not any(value != 0 for value in values):
                raise ValueError("zero vectors cannot be returned")
            validated.append(tuple(values))

        return tuple(validated)

    def _invoke(
        self,
        operation: str,
        request: Any,
        *,
        timeout_seconds: float | None,
    ) -> Sequence[Sequence[float]]:
        if operation != self.required_capability:
            raise ValueError(f"unsupported operation: {operation}")
        if (
            isinstance(request, (str, bytes))
            or not isinstance(request, Sequence)
            or not request
            or any(not isinstance(text, str) or not text.strip() for text in request)
        ):
            raise TypeError("embedding request must be a non-empty sequence of strings")
        return self._backend.embed(
            tuple(request),
            timeout_seconds=timeout_seconds,
        )
