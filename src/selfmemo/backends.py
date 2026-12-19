"""Multi-instance registry and deterministic routing for SQL and vector backends.

The registry owns references to caller-created adapters; it does not construct
connections, retain credentials, or silently fail over between data stores.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from threading import RLock
from typing import Any, Mapping


_IDENTIFIER = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_KINDS = frozenset({"sql", "vector"})
_LOCATIONS = frozenset({"local", "remote"})
_ROLES = frozenset({"primary", "replica", "independent"})


def _validate_identifier(value: str, name: str) -> str:
    if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value.strip().lower()):
        raise ValueError(f"{name} must be a lowercase identifier")
    return value.strip().lower()


@dataclass(frozen=True, slots=True)
class BackendDescriptor:
    """Non-secret identity and routing metadata for one backend instance."""

    backend_id: str
    kind: str
    backend_type: str
    location: str
    role: str = "independent"
    priority: int = 100
    namespace: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "backend_id", _validate_identifier(self.backend_id, "backend_id"))
        object.__setattr__(self, "backend_type", _validate_identifier(self.backend_type, "backend_type"))
        if self.kind not in _KINDS:
            raise ValueError("kind must be 'sql' or 'vector'")
        if self.location not in _LOCATIONS:
            raise ValueError("location must be 'local' or 'remote'")
        if self.role not in _ROLES:
            raise ValueError("role must be 'primary', 'replica', or 'independent'")
        if isinstance(self.priority, bool) or not isinstance(self.priority, int) or self.priority < 0:
            raise ValueError("priority must be a non-negative integer")
        if self.namespace is not None and (
            not isinstance(self.namespace, str) or not self.namespace.strip()
        ):
            raise ValueError("namespace must be a non-empty string when supplied")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping")
        object.__setattr__(self, "metadata", dict(self.metadata))


@dataclass(frozen=True, slots=True)
class BackendRegistration:
    """A descriptor paired with a caller-owned SQL or vector adapter."""

    descriptor: BackendDescriptor
    provider: Any

    def __post_init__(self) -> None:
        if not isinstance(self.descriptor, BackendDescriptor):
            raise TypeError("descriptor must be a BackendDescriptor")
        if self.provider is None:
            raise ValueError("provider must not be None")


class BackendRegistry:
    """Thread-safe multi-instance registry with explicit, non-fallback routing.

    SQL providers must implement StorageProvider's document and lexical-search
    methods. Vector providers must implement VectorStore's three core methods.
    Connection creation and secret management remain the adapter/application's
    responsibility.
    """

    _SQL_METHODS = ("upsert_document", "get_document", "delete_document", "search")
    _VECTOR_METHODS = ("upsert_vectors", "search_vectors", "delete_document")

    def __init__(self) -> None:
        self._registrations: dict[tuple[str, str], BackendRegistration] = {}
        self._lock = RLock()

    @staticmethod
    def _validate_provider(descriptor: BackendDescriptor, provider: Any) -> None:
        required = (
            BackendRegistry._SQL_METHODS
            if descriptor.kind == "sql"
            else BackendRegistry._VECTOR_METHODS
        )
        missing = [name for name in required if not callable(getattr(provider, name, None))]
        if missing:
            raise TypeError(
                f"{descriptor.kind} backend is missing required methods: {', '.join(missing)}"
            )

    def register(
        self,
        descriptor: BackendDescriptor,
        provider: Any,
        *,
        replace: bool = False,
    ) -> BackendRegistration:
        if not isinstance(descriptor, BackendDescriptor):
            raise TypeError("descriptor must be a BackendDescriptor")
        if type(replace) is not bool:
            raise TypeError("replace must be a boolean")
        self._validate_provider(descriptor, provider)
        registration = BackendRegistration(descriptor, provider)
        key = (descriptor.kind, descriptor.backend_id)
        with self._lock:
            if key in self._registrations and not replace:
                raise ValueError(f"backend is already registered: {descriptor.kind}/{descriptor.backend_id}")
            self._registrations[key] = registration
        return registration

    def get(self, kind: str, backend_id: str) -> BackendRegistration | None:
        if kind not in _KINDS:
            raise ValueError("kind must be 'sql' or 'vector'")
        identifier = _validate_identifier(backend_id, "backend_id")
        with self._lock:
            return self._registrations.get((kind, identifier))

    def require(self, kind: str, backend_id: str) -> BackendRegistration:
        registration = self.get(kind, backend_id)
        if registration is None:
            raise KeyError(f"backend is not registered: {kind}/{backend_id}")
        return registration

    def unregister(self, kind: str, backend_id: str, *, close: bool = False) -> bool:
        if type(close) is not bool:
            raise TypeError("close must be a boolean")
        if kind not in _KINDS:
            raise ValueError("kind must be 'sql' or 'vector'")
        identifier = _validate_identifier(backend_id, "backend_id")
        with self._lock:
            removed = self._registrations.pop((kind, identifier), None)
        if removed is None:
            return False
        if close:
            closer = getattr(removed.provider, "close", None)
            if callable(closer):
                closer()
        return True

    def list(
        self,
        *,
        kind: str | None = None,
        role: str | None = None,
        location: str | None = None,
    ) -> tuple[BackendRegistration, ...]:
        if kind is not None and kind not in _KINDS:
            raise ValueError("kind must be 'sql', 'vector', or None")
        if role is not None and role not in _ROLES:
            raise ValueError("role must be 'primary', 'replica', 'independent', or None")
        if location is not None and location not in _LOCATIONS:
            raise ValueError("location must be 'local', 'remote', or None")
        with self._lock:
            items = tuple(self._registrations.values())
        selected = [
            item for item in items
            if (kind is None or item.descriptor.kind == kind)
            and (role is None or item.descriptor.role == role)
            and (location is None or item.descriptor.location == location)
        ]
        return tuple(sorted(
            selected,
            key=lambda item: (
                item.descriptor.kind,
                item.descriptor.priority,
                item.descriptor.backend_id,
            ),
        ))

    def resolve(self, kind: str, backend_id: str | None = None) -> BackendRegistration:
        """Resolve an explicit ID, or the unique highest-priority primary.

        Equal-priority primaries are considered ambiguous. Replicas and
        independent stores are never selected implicitly.
        """
        if kind not in _KINDS:
            raise ValueError("kind must be 'sql' or 'vector'")
        if backend_id is not None:
            return self.require(kind, backend_id)
        primaries = self.list(kind=kind, role="primary")
        if not primaries:
            raise LookupError(f"no primary {kind} backend is registered")
        best_priority = primaries[0].descriptor.priority
        best = [item for item in primaries if item.descriptor.priority == best_priority]
        if len(best) != 1:
            ids = ", ".join(item.descriptor.backend_id for item in best)
            raise LookupError(f"ambiguous primary {kind} backends at priority {best_priority}: {ids}")
        return best[0]
