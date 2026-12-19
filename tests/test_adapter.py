import threading
import time
import unittest

from selfmemo import (
    ProviderAdapterBase,
    ProviderCapability,
    ProviderDescriptor,
    ProviderExecutionError,
    ProviderExecutionPolicy,
)


def descriptor():
    return ProviderDescriptor(
        "test.adapter", "Test Adapter", "1",
        (ProviderCapability("test.run"),),
    )


class RecordingAdapter(ProviderAdapterBase):
    def __init__(self, outcomes=(), **kwargs):
        super().__init__(descriptor(), **kwargs)
        self.outcomes = list(outcomes)
        self.calls = []
        self.close_calls = 0

    def _invoke(self, operation, request, *, timeout_seconds):
        self.calls.append((operation, request, timeout_seconds))
        if self.outcomes:
            outcome = self.outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome
        return request

    def _close(self):
        self.close_calls += 1


class ProviderExecutionPolicyTests(unittest.TestCase):
    def test_defaults_are_bounded(self):
        policy = ProviderExecutionPolicy()
        self.assertEqual(policy.max_attempts, 1)
        self.assertEqual(policy.timeout_seconds, 30.0)

    def test_rejects_invalid_timeout(self):
        for value in (0, -1, float("inf"), float("nan"), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ProviderExecutionPolicy(timeout_seconds=value)

    def test_rejects_invalid_attempts(self):
        for value in (0, -1, 1.5, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ProviderExecutionPolicy(max_attempts=value)

    def test_rejects_invalid_backoff(self):
        for kwargs in (
            {"retry_backoff_seconds": -1},
            {"retry_backoff_seconds": float("nan")},
            {"max_backoff_seconds": -1},
            {"backoff_multiplier": 0.5},
            {"backoff_multiplier": float("inf")},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ProviderExecutionPolicy(**kwargs)


class ProviderAdapterBaseTests(unittest.TestCase):
    def test_execute_passes_timeout_and_normalizes_operation(self):
        adapter = RecordingAdapter(
            execution_policy=ProviderExecutionPolicy(timeout_seconds=4.5)
        )
        self.assertEqual(adapter.execute(" TEST.RUN ", {"x": 1}), {"x": 1})
        self.assertEqual(adapter.calls, [("test.run", {"x": 1}, 4.5)])

    def test_retryable_timeout_retries_and_returns_result(self):
        adapter = RecordingAdapter(
            outcomes=(TimeoutError("slow"), "ok"),
            execution_policy=ProviderExecutionPolicy(
                max_attempts=2, retry_backoff_seconds=0,
            ),
        )
        self.assertEqual(adapter.execute("test.run", None), "ok")
        self.assertEqual(len(adapter.calls), 2)

    def test_retryable_connection_error_exhausts_attempts(self):
        adapter = RecordingAdapter(
            outcomes=(ConnectionError("offline"), ConnectionError("still offline")),
            execution_policy=ProviderExecutionPolicy(max_attempts=2),
        )
        with self.assertRaises(ProviderExecutionError) as caught:
            adapter.execute("test.run", None)
        error = caught.exception
        self.assertEqual(error.provider_id, "test.adapter")
        self.assertEqual(error.operation, "test.run")
        self.assertEqual(error.code, "connection_error")
        self.assertTrue(error.retryable)
        self.assertEqual(error.attempts, 2)
        self.assertEqual(len(adapter.calls), 2)

    def test_non_retryable_exception_is_not_retried(self):
        adapter = RecordingAdapter(
            outcomes=(ValueError("invalid request"), "unused"),
            execution_policy=ProviderExecutionPolicy(max_attempts=3),
        )
        with self.assertRaises(ProviderExecutionError) as caught:
            adapter.execute("test.run", None)
        self.assertEqual(caught.exception.code, "provider_error")
        self.assertFalse(caught.exception.retryable)
        self.assertEqual(caught.exception.attempts, 1)
        self.assertEqual(len(adapter.calls), 1)

    def test_explicit_provider_error_preserves_classification(self):
        adapter = RecordingAdapter(
            outcomes=(ProviderExecutionError(
                "rate limited", provider_id="upstream", operation="old",
                code="rate_limited", retryable=True, attempts=1,
            ), "ok"),
            execution_policy=ProviderExecutionPolicy(max_attempts=2),
        )
        self.assertEqual(adapter.execute("test.run", None), "ok")

    def test_invalid_operation_is_rejected_before_invocation(self):
        adapter = RecordingAdapter()
        with self.assertRaises(ValueError):
            adapter.execute("bad operation", None)
        self.assertEqual(adapter.calls, [])

    def test_close_is_idempotent_and_blocks_future_calls(self):
        adapter = RecordingAdapter()
        adapter.close()
        adapter.close()
        self.assertEqual(adapter.close_calls, 1)
        self.assertTrue(adapter.closed)
        with self.assertRaises(ProviderExecutionError) as caught:
            adapter.execute("test.run", None)
        self.assertEqual(caught.exception.code, "adapter_closed")

    def test_context_manager_closes_adapter(self):
        adapter = RecordingAdapter()
        with adapter as entered:
            self.assertIs(entered, adapter)
            self.assertFalse(adapter.closed)
        self.assertTrue(adapter.closed)
        self.assertEqual(adapter.close_calls, 1)

    def test_close_waits_for_active_execution(self):
        started = threading.Event()
        release = threading.Event()

        class BlockingAdapter(RecordingAdapter):
            def _invoke(self, operation, request, *, timeout_seconds):
                started.set()
                if not release.wait(2):
                    raise TimeoutError("test release timed out")
                return "finished"

        adapter = BlockingAdapter()
        result = []
        worker = threading.Thread(target=lambda: result.append(adapter.execute("test.run", None)))
        worker.start()
        self.assertTrue(started.wait(1))
        closer = threading.Thread(target=adapter.close)
        closer.start()
        time.sleep(0.02)
        self.assertTrue(closer.is_alive())
        release.set()
        worker.join(1)
        closer.join(1)
        self.assertFalse(worker.is_alive())
        self.assertFalse(closer.is_alive())
        self.assertEqual(result, ["finished"])
        self.assertTrue(adapter.closed)
        self.assertEqual(adapter.close_calls, 1)

    def test_close_failure_is_normalized_and_still_closes(self):
        class BrokenCloseAdapter(RecordingAdapter):
            def _close(self):
                raise OSError("resource cleanup failed")

        adapter = BrokenCloseAdapter()
        with self.assertRaises(ProviderExecutionError) as caught:
            adapter.close()
        self.assertEqual(caught.exception.code, "close_failed")
        self.assertFalse(caught.exception.retryable)
        self.assertTrue(adapter.closed)


if __name__ == "__main__":
    unittest.main()
