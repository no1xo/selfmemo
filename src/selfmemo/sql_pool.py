"""Bounded, thread-safe DB-API connection pool with explicit lease ownership."""
from __future__ import annotations

from contextlib import contextmanager
import math
from threading import Condition
from time import monotonic
from typing import Any, Callable, Iterator


class DBAPIConnectionPool:
    """Small bounded pool for synchronous DB-API connections.

    The pool never retries SQL statements. A connection is discarded when a
    leased operation raises, because transaction/connection state may be
    uncertain. Credentials and driver-specific TLS settings stay in the
    caller-supplied connection factory.

    The stats property exposes instantaneous pool gauges plus cumulative
    acquisition contention counters. Wait time measures time blocked because
    all pool capacity is leased or reserved for connection creation. It is
    separate from SQL execution time; waiters can include another thread's
    connection-factory duration while that reservation is in progress.
    """

    def __init__(
        self,
        connection_factory: Callable[[], Any],
        *,
        max_size: int = 5,
        acquire_timeout: float = 10.0,
    ) -> None:
        if not callable(connection_factory):
            raise TypeError("connection_factory must be callable")
        if isinstance(max_size, bool) or not isinstance(max_size, int) or max_size <= 0:
            raise ValueError("max_size must be a positive integer")
        if (isinstance(acquire_timeout, bool) or not isinstance(acquire_timeout, (int, float))
                or not math.isfinite(acquire_timeout) or acquire_timeout <= 0):
            raise ValueError("acquire_timeout must be positive")
        self._factory = connection_factory
        self.max_size = max_size
        self.acquire_timeout = float(acquire_timeout)
        self._condition = Condition()
        self._idle: list[Any] = []
        self._created = 0
        self._leased: set[int] = set()
        self._closed = False
        self._acquire_wait_count = 0
        self._acquire_wait_seconds_total = 0.0
        self._acquire_wait_seconds_max = 0.0
        self._acquire_timeouts = 0

    def _record_acquire_wait(self, started: float | None, *, timed_out: bool = False) -> None:
        if started is None:
            return
        waited = max(0.0, monotonic() - started)
        self._acquire_wait_count += 1
        self._acquire_wait_seconds_total += waited
        self._acquire_wait_seconds_max = max(self._acquire_wait_seconds_max, waited)
        if timed_out:
            self._acquire_timeouts += 1

    def _acquire(self) -> Any:
        deadline = monotonic() + self.acquire_timeout
        blocked_since: float | None = None
        while True:
            create = False
            with self._condition:
                if self._closed:
                    self._record_acquire_wait(blocked_since)
                    raise RuntimeError("connection pool is closed")
                if self._idle:
                    self._record_acquire_wait(blocked_since)
                    connection = self._idle.pop()
                    self._leased.add(id(connection))
                    return connection
                if self._created < self.max_size:
                    self._record_acquire_wait(blocked_since)
                    self._created += 1
                    create = True
                else:
                    if blocked_since is None:
                        blocked_since = monotonic()
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        self._record_acquire_wait(blocked_since, timed_out=True)
                        raise TimeoutError("timed out waiting for a SQL connection")
                    self._condition.wait(remaining)
            if create:
                try:
                    connection = self._factory()
                    if connection is None or not callable(getattr(connection, "cursor", None)):
                        raise TypeError("connection factory returned an invalid DB-API connection")
                except BaseException:
                    with self._condition:
                        self._created -= 1
                        self._condition.notify()
                    raise
                with self._condition:
                    if self._closed:
                        try:
                            connection.close()
                        finally:
                            self._created -= 1
                            self._condition.notify_all()
                        raise RuntimeError("connection pool is closed")
                    self._leased.add(id(connection))
                    return connection

    def _release(self, connection: Any, *, discard: bool) -> None:
        close_connection = False
        with self._condition:
            self._leased.discard(id(connection))
            if discard or self._closed:
                self._created -= 1
                close_connection = True
            else:
                self._idle.append(connection)
            self._condition.notify()
        if close_connection:
            try:
                connection.close()
            except Exception:
                pass

    @contextmanager
    def connection(self) -> Iterator[Any]:
        connection = self._acquire()
        discard = False
        try:
            yield connection
        except BaseException:
            discard = True
            raise
        finally:
            self._release(connection, discard=discard)

    def close(self) -> None:
        with self._condition:
            if self._closed:
                return
            self._closed = True
            idle, self._idle = self._idle, []
            self._created -= len(idle)
            self._condition.notify_all()
        for connection in idle:
            try:
                connection.close()
            except Exception:
                pass

    @property
    def stats(self) -> dict[str, int | float | bool]:
        with self._condition:
            return {
                "max_size": self.max_size,
                "created": self._created,
                "idle": len(self._idle),
                "leased": len(self._leased),
                "closed": self._closed,
                "acquire_wait_count": self._acquire_wait_count,
                "acquire_wait_seconds_total": self._acquire_wait_seconds_total,
                "acquire_wait_seconds_max": self._acquire_wait_seconds_max,
                "acquire_timeouts": self._acquire_timeouts,
            }

    def __enter__(self) -> "DBAPIConnectionPool":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
