"""Provider registration and deterministic capability discovery."""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from threading import RLock
from typing import Any, Mapping


_IDENTIFIER = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


def _non_empty(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _unique_strings(values: tuple[str, ...], name: str, *, lower: bool = False) -> tuple[str, ...]:
    normalized = []
    seen = set()
    for value in values:
        _non_empty(value, name)
        item = value.strip().lower() if lower else value.strip()
        if item in seen:
            raise ValueError(f"{name} must not contain duplicates")
        seen.add(item)
        normalized.append(item)
    return tuple(normalized)


@dataclass(frozen=True, slots=True)
class ProviderCapability:
    """One explicit operation and the media/model constraints it supports.

    Empty media_types or model_ids mean no restriction is advertised for that
    dimension; they do not guarantee runtime compatibility.
    """

    name: str
    modalities: tuple[str, ...] = ()
    media_types: tuple[str, ...] = ()
    model_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _non_empty(self.name, "name")
        name = self.name.strip().lower()
        if not _IDENTIFIER.fullmatch(name):
            raise ValueError("capability name must be a lowercase identifier")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "modalities", _unique_strings(self.modalities, "modalities", lower=True))
        object.__setattr__(self, "media_types", _unique_strings(self.media_types, "media_types", lower=True))
        object.__setattr__(self, "model_ids", _unique_strings(self.model_ids, "model_ids"))


@dataclass(frozen=True, slots=True)
class ProviderDescriptor:
    """Stable, provider-neutral metadata used for discovery and selection."""

    provider_id: str
    display_name: str
    version: str
    capabilities: tuple[ProviderCapability, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _non_empty(self.provider_id, "provider_id")
        provider_id = self.provider_id.strip().lower()
        if not _IDENTIFIER.fullmatch(provider_id):
            raise ValueError("provider_id must be a lowercase identifier")
        object.__setattr__(self, "provider_id", provider_id)
        _non_empty(self.display_name, "display_name")
        _non_empty(self.version, "version")
        capabilities = tuple(self.capabilities)
        if not capabilities or any(not isinstance(item, ProviderCapability) for item in capabilities):
            raise ValueError("capabilities must contain at least one ProviderCapability")
        names = [item.name for item in capabilities]
        if len(names) != len(set(names)):
            raise ValueError("capability names must be unique within a provider")
        object.__setattr__(self, "capabilities", capabilities)
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping")
        object.__setattr__(self, "metadata", dict(self.metadata))


@dataclass(frozen=True, slots=True)
class ProviderRegistration:
    """A descriptor paired with its concrete, caller-owned adapter instance."""

    descriptor: ProviderDescriptor
    provider: Any

    def __post_init__(self) -> None:
        if not isinstance(self.descriptor, ProviderDescriptor):
            raise TypeError("descriptor must be a ProviderDescriptor")
        if self.provider is None:
            raise ValueError("provider instance must not be None")

    def supports(
        self,
        capability: str,
        *,
        modality: str | None = None,
        media_type: str | None = None,
        model_id: str | None = None,
    ) -> bool:
        _non_empty(capability, "capability")
        if modality is not None:
            _non_empty(modality, "modality")
        if media_type is not None:
            _non_empty(media_type, "media_type")
        if model_id is not None:
            _non_empty(model_id, "model_id")

        capability_name = capability.strip().lower()
        modality_name = modality.strip().lower() if modality is not None else None
        media_type_name = media_type.strip().lower() if media_type is not None else None
        for item in self.descriptor.capabilities:
            if item.name != capability_name:
                continue
            if modality_name is not None and item.modalities and modality_name not in item.modalities:
                continue
            if media_type_name is not None and item.media_types and media_type_name not in item.media_types:
                continue
            if model_id is not None and item.model_ids and model_id.strip() not in item.model_ids:
                continue
            return True
        return False


class ProviderRegistry:
    """Thread-safe registry; it discovers providers but never invokes them."""

    def __init__(self) -> None:
        self._registrations: dict[str, ProviderRegistration] = {}
        self._lock = RLock()

    def register(
        self,
        descriptor: ProviderDescriptor,
        provider: Any,
        *,
        replace: bool = False,
    ) -> ProviderRegistration:
        if not isinstance(descriptor, ProviderDescriptor):
            raise TypeError("descriptor must be a ProviderDescriptor")
        if type(replace) is not bool:
            raise TypeError("replace must be a boolean")
        registration = ProviderRegistration(descriptor, provider)
        with self._lock:
            if descriptor.provider_id in self._registrations and not replace:
                raise ValueError(f"provider is already registered: {descriptor.provider_id}")
            self._registrations[descriptor.provider_id] = registration
        return registration

    def get(self, provider_id: str) -> ProviderRegistration | None:
        _non_empty(provider_id, "provider_id")
        with self._lock:
            return self._registrations.get(provider_id.strip().lower())

    def require(self, provider_id: str) -> ProviderRegistration:
        registration = self.get(provider_id)
        if registration is None:
            raise KeyError(f"provider is not registered: {provider_id}")
        return registration

    def unregister(self, provider_id: str) -> bool:
        _non_empty(provider_id, "provider_id")
        with self._lock:
            return self._registrations.pop(provider_id.strip().lower(), None) is not None

    def list(self) -> tuple[ProviderRegistration, ...]:
        with self._lock:
            return tuple(self._registrations[key] for key in sorted(self._registrations))

    def find(
        self,
        capability: str,
        *,
        modality: str | None = None,
        media_type: str | None = None,
        model_id: str | None = None,
    ) -> tuple[ProviderRegistration, ...]:
        _non_empty(capability, "capability")
        with self._lock:
            matches = [
                self._registrations[key]
                for key in sorted(self._registrations)
                if self._registrations[key].supports(
                    capability, modality=modality, media_type=media_type, model_id=model_id
                )
            ]
        return tuple(matches)
