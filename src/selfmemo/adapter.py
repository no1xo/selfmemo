"""Lifecycle, execution policy, retry, and error normalization for adapters."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
import re
import threading
import time
from typing import Any

from .providers import ProviderDescriptor


_OPERATION = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


@dataclass(frozen=True, slots=True)
class ProviderExecutionPolicy:
    """Bounded retry policy and cooperative timeout passed to the adapter.

    The core cannot forcibly interrupt arbitrary synchronous Python code.
    Concrete adapters must enforce timeout_seconds in their transport or
    runtime. A timeout raised by that adapter is normalized and can be retried.
    """

    timeout_seconds: float | None = 30.0
    max_attempts: int = 1
    retry_backoff_seconds: float = 0.0
    backoff_multiplier: float = 2.0
    max_backoff_seconds: float = 30.0

    def __post_init__(self) -> None:
        if self.timeout_seconds is not None and (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be positive and finite or None")
        if isinstance(self.max_attempts, bool) or not isinstance(self.max_attempts, int) or self.max_attempts < 1:
            raise ValueError("max_attempts must be a positive integer")
        for name in ("retry_backoff_seconds", "max_backoff_seconds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        multiplier = self.backoff_multiplier
        if isinstance(multiplier, bool) or not isinstance(multiplier, (int, float)) or not math.isfinite(multiplier) or multiplier < 1:
            raise ValueError("backoff_multiplier must be finite and at least 1")


class ProviderExecutionError(RuntimeError):
    """Stable failure shape emitted by provider adapters."""

    def __init__(
        self,
        message: str,
        *,
        provider_id: str,
        operation: str,
        code: str,
        retryable: bool,
        attempts: int,
    ) -> None:
        super().__init__(message)
        self.provider_id = provider_id
        self.operation = operation
        self.code = code
        self.retryable = retryable
        self.attempts = attempts


class ProviderAdapterBase(ABC):
    """Synchronous adapter base with explicit lifecycle and bounded retries.

    Subclasses implement _invoke and may implement _close. The base class
    passes the configured timeout to _invoke but does not pretend it can
    terminate a blocked Python thread. Adapter implementations must enforce
    that timeout using their own HTTP client, subprocess, or model runtime.
    """

    def __init__(
        self,
        descriptor: ProviderDescriptor,
        *,
        execution_policy: ProviderExecutionPolicy | None = None,
    ) -> None:
        if not isinstance(descriptor, ProviderDescriptor):
            raise TypeError("descriptor must be a ProviderDescriptor")
        if execution_policy is not None and not isinstance(execution_policy, ProviderExecutionPolicy):
            raise TypeError("execution_policy must be a ProviderExecutionPolicy")
        self.descriptor = descriptor
        self.execution_policy = execution_policy or ProviderExecutionPolicy()
        self._condition = threading.Condition()
        self._active_calls = 0
        self._closing = False
        self._closed = False

    @property
    def closed(self) -> bool:
        with self._condition:
            return self._closed

    def execute(self, operation: str, request: Any) -> Any:
        if not isinstance(operation, str) or not _OPERATION.fullmatch(operation.strip().lower()):
            raise ValueError("operation must be a non-empty lowercase identifier")
        operation = operation.strip().lower()
        with self._condition:
            if self._closed or self._closing:
                raise ProviderExecutionError(
                    "provider adapter is closed",
                    provider_id=self.descriptor.provider_id,
                    operation=operation,
                    code="adapter_closed",
                    retryable=False,
                    attempts=0,
                )
            self._active_calls += 1

        try:
            return self._execute_with_retry(operation, request)
        finally:
            with self._condition:
                self._active_calls -= 1
                if self._active_calls == 0:
                    self._condition.notify_all()

    def _execute_with_retry(self, operation: str, request: Any) -> Any:
        policy = self.execution_policy
        for attempt in range(1, policy.max_attempts + 1):
            try:
                return self._invoke(
                    operation,
                    request,
                    timeout_seconds=policy.timeout_seconds,
                )
            except Exception as exc:
                normalized = self._normalize_error(exc, operation, attempt)
                if not normalized.retryable or attempt >= policy.max_attempts:
                    raise normalized from exc
                delay = min(
                    policy.retry_backoff_seconds * (policy.backoff_multiplier ** (attempt - 1)),
                    policy.max_backoff_seconds,
                )
                if delay:
                    time.sleep(delay)
        raise AssertionError("retry loop exited without a result or exception")

    def _normalize_error(
        self, exc: Exception, operation: str, attempts: int
    ) -> ProviderExecutionError:
        if isinstance(exc, ProviderExecutionError):
            code = exc.code
            retryable = exc.retryable
            message = str(exc)
        elif isinstance(exc, TimeoutError):
            code, retryable, message = "timeout", True, str(exc) or "provider operation timed out"
        elif isinstance(exc, ConnectionError):
            code, retryable, message = "connection_error", True, str(exc) or "provider connection failed"
        else:
            code, retryable, message = "provider_error", False, str(exc) or type(exc).__name__
        return ProviderExecutionError(
            message,
            provider_id=self.descriptor.provider_id,
            operation=operation,
            code=code,
            retryable=retryable,
            attempts=attempts,
        )

    def close(self) -> None:
        with self._condition:
            if self._closed:
                return
            if self._closing:
                while self._closing:
                    self._condition.wait()
                return
            self._closing = True
            while self._active_calls:
                self._condition.wait()

        close_error: Exception | None = None
        try:
            self._close()
        except Exception as exc:
            close_error = exc
        finally:
            with self._condition:
                self._closed = True
                self._closing = False
                self._condition.notify_all()

        if close_error is not None:
            raise ProviderExecutionError(
                str(close_error) or type(close_error).__name__,
                provider_id=self.descriptor.provider_id,
                operation="close",
                code="close_failed",
                retryable=False,
                attempts=1,
            ) from close_error

    def __enter__(self) -> "ProviderAdapterBase":
        with self._condition:
            if self._closed or self._closing:
                raise ProviderExecutionError(
                    "provider adapter is closed",
                    provider_id=self.descriptor.provider_id,
                    operation="open",
                    code="adapter_closed",
                    retryable=False,
                    attempts=0,
                )
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    @abstractmethod
    def _invoke(self, operation: str, request: Any, *, timeout_seconds: float | None) -> Any:
        """Execute one operation and enforce timeout_seconds in the backend."""

    def _close(self) -> None:
        """Release adapter-owned resources. Called once after active calls finish."""
