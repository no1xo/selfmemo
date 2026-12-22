"""Model runtime contracts. The core defines interfaces, not model implementations."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Protocol, Sequence

from .media import ExtractedArtifact, MediaReference


def _is_finite_number(value: int | float) -> bool:
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


@dataclass(frozen=True, slots=True)
class GenerationConfig:
    temperature: float = 0.2
    top_p: float = 1.0
    max_tokens: int = 512
    stop: tuple[str, ...] = ()
    seed: int | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name, value in (("temperature", self.temperature), ("top_p", self.top_p)):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric")
            if not _is_finite_number(value):
                raise ValueError(f"{name} must be finite")
        if self.temperature < 0:
            raise ValueError("temperature must be non-negative")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if isinstance(self.max_tokens, bool) or not isinstance(self.max_tokens, int) or self.max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")
        if isinstance(self.stop, (str, bytes)) or not isinstance(self.stop, Sequence):
            raise TypeError("stop must be a sequence of strings")
        if any(not isinstance(item, str) or not item for item in self.stop):
            raise ValueError("stop entries must be non-empty strings")
        if not isinstance(self.extra, Mapping):
            raise TypeError("extra must be a mapping")
        if self.seed is not None and (isinstance(self.seed, bool) or not isinstance(self.seed, int)):
            raise ValueError("seed must be an integer when supplied")
        object.__setattr__(self, "stop", tuple(self.stop))
        object.__setattr__(self, "extra", dict(self.extra))


@dataclass(frozen=True, slots=True)
class GenerationRequest:
    prompt: str
    config: GenerationConfig = field(default_factory=GenerationConfig)
    system_prompt: str | None = None
    context: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    messages: tuple[Mapping[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if self.system_prompt is not None and not isinstance(self.system_prompt, str):
            raise ValueError("system_prompt must be a string when supplied")
        if not isinstance(self.config, GenerationConfig):
            raise TypeError("config must be a GenerationConfig")
        if isinstance(self.context, (str, bytes)) or not isinstance(self.context, Sequence):
            raise TypeError("context must be a sequence of strings")
        if any(not isinstance(item, str) for item in self.context):
            raise ValueError("context entries must be strings")
        if isinstance(self.messages, (str, bytes)) or not isinstance(self.messages, Sequence):
            raise TypeError("messages must be a sequence of role/content mappings")
        messages: list[dict[str, str]] = []
        for item in self.messages:
            if not isinstance(item, Mapping):
                raise TypeError("each message must be a mapping")
            role, content = item.get("role"), item.get("content")
            if role not in ("system", "user", "assistant"):
                raise ValueError("message role must be system, user, or assistant")
            if not isinstance(content, str) or not content.strip():
                raise ValueError("message content must be a non-empty string")
            messages.append({"role": role, "content": content})
        if messages and not any(item["role"] == "user" for item in messages):
            raise ValueError("messages must contain at least one user message")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping")
        object.__setattr__(self, "context", tuple(self.context))
        object.__setattr__(self, "messages", tuple(messages))
        object.__setattr__(self, "metadata", dict(self.metadata))


@dataclass(frozen=True, slots=True)
class GenerationResponse:
    text: str
    provider: str
    model: str
    finish_reason: str | None = None
    usage: Mapping[str, int] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("provider", "model"):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise TypeError(f"{name} must be a string")
            if not value.strip():
                raise ValueError(f"{name} must be non-empty")
        if not isinstance(self.text, str):
            raise TypeError("text must be a string")
        if self.finish_reason is not None and not isinstance(self.finish_reason, str):
            raise TypeError("finish_reason must be a string when supplied")
        if not isinstance(self.usage, Mapping):
            raise TypeError("usage must be a mapping")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping")
        for key, value in self.usage.items():
            if not isinstance(key, str) or not key.strip() or isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("usage keys must be non-empty strings and values non-negative integers")
        object.__setattr__(self, "usage", dict(self.usage))
        object.__setattr__(self, "metadata", dict(self.metadata))


class GenerationError(RuntimeError):
    """Normalized model invocation failure; retry policy remains with the caller."""

    def __init__(self, message: str, *, provider: str, code: str | None = None,
                 retryable: bool = False) -> None:
        if not isinstance(message, str):
            raise TypeError("message must be a string")
        super().__init__(message)
        if not isinstance(provider, str):
            raise TypeError("provider must be a string")
        if not provider.strip():
            raise ValueError("provider must be non-empty")
        if code is not None and not isinstance(code, str):
            raise TypeError("code must be a string when supplied")
        if not isinstance(retryable, bool):
            raise TypeError("retryable must be a boolean")
        self.provider = provider
        self.code = code
        self.retryable = retryable


class GenerationProvider(Protocol):
    def generate(self, request: GenerationRequest) -> GenerationResponse: ...


@dataclass(frozen=True, slots=True)
class MultimodalRequest:
    media: tuple[MediaReference, ...]
    prompt: str = ""
    tasks: tuple[str, ...] = ()
    options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.media, (str, bytes)) or not isinstance(self.media, Sequence):
            raise TypeError("media must be a sequence of MediaReference instances")
        if not self.media or any(not isinstance(item, MediaReference) for item in self.media):
            raise ValueError("media must contain at least one MediaReference")
        if not isinstance(self.prompt, str):
            raise TypeError("prompt must be a string")
        if isinstance(self.tasks, (str, bytes)) or not isinstance(self.tasks, Sequence):
            raise TypeError("tasks must be a sequence of strings")
        if any(not isinstance(item, str) or not item.strip() for item in self.tasks):
            raise ValueError("tasks must contain non-empty strings")
        if not isinstance(self.options, Mapping):
            raise TypeError("options must be a mapping")
        object.__setattr__(self, "media", tuple(self.media))
        object.__setattr__(self, "tasks", tuple(self.tasks))
        object.__setattr__(self, "options", dict(self.options))


@dataclass(frozen=True, slots=True)
class MultimodalResponse:
    artifacts: tuple[ExtractedArtifact, ...]
    provider: str
    model: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("provider", "model"):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise TypeError(f"{name} must be a string")
            if not value.strip():
                raise ValueError(f"{name} must be non-empty")
        if isinstance(self.artifacts, (str, bytes)) or not isinstance(self.artifacts, Sequence):
            raise TypeError("artifacts must be a sequence of ExtractedArtifact instances")
        if any(not isinstance(item, ExtractedArtifact) for item in self.artifacts):
            raise TypeError("artifacts must contain ExtractedArtifact instances")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping")
        object.__setattr__(self, "artifacts", tuple(self.artifacts))
        object.__setattr__(self, "metadata", dict(self.metadata))


class MultimodalProvider(Protocol):
    def analyze(self, request: MultimodalRequest) -> MultimodalResponse: ...
