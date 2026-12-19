"""Deterministic concurrency and shutdown regression tests for provider adapters."""

from concurrent.futures import ThreadPoolExecutor
import threading
import unittest

from selfmemo import (
    ProviderAdapterBase,
    ProviderCapability,
    ProviderDescriptor,
    ProviderExecutionError,
)


def descriptor():
    return ProviderDescriptor(
        "test.concurrent", "Concurrent Test Adapter", "1",
        (ProviderCapability("test.run"),),
    )


class BlockingConcurrentAdapter(ProviderAdapterBase):
    def __init__(self, expected_calls):
        super().__init__(descriptor())
        self.expected_calls = expected_calls
        self.state_lock = threading.Lock()
        self.all_entered = threading.Event()
        self.release_requests = threading.Event()
        self.close_started = threading.Event()
        self.release_close = threading.Event()
        self.active = 0
        self.max_active = 0
        self.total_calls = 0
        self.close_calls = 0

    def _invoke(self, operation, request, *, timeout_seconds):
        with self.state_lock:
            self.active += 1
            self.total_calls += 1
            self.max_active = max(self.max_active, self.active)
            if self.active == self.expected_calls:
                self.all_entered.set()

        try:
            if not self.release_requests.wait(5):
                raise TimeoutError("test did not release blocked requests")
            return {"request": request, "operation": operation}
        finally:
            with self.state_lock:
                self.active -= 1

    def _close(self):
        with self.state_lock:
            self.close_calls += 1
        self.close_started.set()
        if not self.release_close.wait(5):
            raise TimeoutError("test did not release blocked close")


class ProviderAdapterConcurrencyTests(unittest.TestCase):
    def test_twenty_concurrent_calls_complete_independently(self):
        call_count = 20
        adapter = BlockingConcurrentAdapter(expected_calls=call_count)

        try:
            with ThreadPoolExecutor(max_workers=call_count) as executor:
                futures = [
                    executor.submit(adapter.execute, "test.run", f"request-{i}")
                    for i in range(call_count)
                ]

                self.assertTrue(
                    adapter.all_entered.wait(3),
                    "not all concurrent calls entered the adapter",
                )
                with adapter.state_lock:
                    self.assertEqual(adapter.max_active, call_count)
                    self.assertEqual(adapter.total_calls, call_count)

                self.assertFalse(
                    adapter.close_started.is_set(),
                    "adapter cleanup started while calls were still active",
                )
                adapter.release_requests.set()
                results = [future.result(timeout=3) for future in futures]

            self.assertEqual(
                results,
                [
                    {"request": f"request-{i}", "operation": "test.run"}
                    for i in range(call_count)
                ],
            )
            self.assertEqual(adapter.active, 0)
            self.assertFalse(adapter.closed)
        finally:
            adapter.release_requests.set()
            adapter.release_close.set()
            adapter.close()

    def test_concurrent_close_waits_for_calls_and_rejects_new_work(self):
        call_count = 20
        adapter = BlockingConcurrentAdapter(expected_calls=call_count)
        close_errors = []
        second_close_started = threading.Event()

        def close_adapter():
            try:
                adapter.close()
            except Exception as exc:  # surfaced in the main test thread
                close_errors.append(exc)

        def second_close():
            second_close_started.set()
            close_adapter()

        try:
            with ThreadPoolExecutor(max_workers=call_count) as executor:
                futures = [
                    executor.submit(adapter.execute, "test.run", f"request-{i}")
                    for i in range(call_count)
                ]
                self.assertTrue(
                    adapter.all_entered.wait(3),
                    "not all concurrent calls entered the adapter",
                )

                first_closer = threading.Thread(target=close_adapter)
                first_closer.start()
                with adapter._condition:
                    self.assertTrue(
                        adapter._condition.wait_for(
                            lambda: adapter._closing, timeout=3
                        ),
                        "adapter did not enter its closing state",
                    )

                second_closer = threading.Thread(target=second_close)
                second_closer.start()
                self.assertTrue(second_close_started.wait(2))

                with self.assertRaises(ProviderExecutionError) as caught:
                    adapter.execute("test.run", "late-request")
                self.assertEqual(caught.exception.code, "adapter_closed")
                self.assertFalse(caught.exception.retryable)
                self.assertEqual(caught.exception.attempts, 0)

                adapter.release_requests.set()
                results = [future.result(timeout=3) for future in futures]

                self.assertTrue(
                    adapter.close_started.wait(3),
                    "adapter cleanup did not start after active calls finished",
                )
                adapter.release_close.set()
                first_closer.join(timeout=3)
                second_closer.join(timeout=3)

            self.assertFalse(first_closer.is_alive())
            self.assertFalse(second_closer.is_alive())
            self.assertEqual(close_errors, [])
            self.assertEqual(len(results), call_count)
            self.assertEqual(
                {item["request"] for item in results},
                {f"request-{i}" for i in range(call_count)},
            )
            self.assertTrue(adapter.closed)
            self.assertEqual(adapter.close_calls, 1)
            with adapter._condition:
                self.assertEqual(adapter._active_calls, 0)
        finally:
            adapter.release_requests.set()
            adapter.release_close.set()
            adapter.close()


if __name__ == "__main__":
    unittest.main()
