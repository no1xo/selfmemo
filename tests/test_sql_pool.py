"""Tests for bounded DB-API connection pool lifecycle and concurrency."""
import threading
import unittest

from selfmemo.sql_pool import DBAPIConnectionPool


class FakeConnection:
    def __init__(self):
        self.closed = False
        self.close_count = 0

    def cursor(self):
        return object()

    def close(self):
        self.closed = True
        self.close_count += 1


class PoolTests(unittest.TestCase):
    def test_pool_reuses_connections_and_respects_bound(self):
        made = []
        def factory():
            item = FakeConnection()
            made.append(item)
            return item

        pool = DBAPIConnectionPool(factory, max_size=2, acquire_timeout=0.2)
        with pool.connection() as first:
            with pool.connection() as second:
                self.assertIsNot(first, second)
                self.assertEqual(pool.stats["created"], 2)
                with self.assertRaises(TimeoutError):
                    with pool.connection():
                        pass
        self.assertEqual(pool.stats["idle"], 2)
        self.assertEqual(pool.stats["acquire_wait_count"], 1)
        self.assertEqual(pool.stats["acquire_timeouts"], 1)
        self.assertGreater(pool.stats["acquire_wait_seconds_total"], 0)
        with pool.connection() as reused:
            self.assertIn(reused, made)
        self.assertEqual(len(made), 2)
        pool.close()
        self.assertTrue(all(item.closed for item in made))
        self.assertEqual(pool.stats["created"], 0)

    def test_wait_metrics_record_successful_capacity_wait(self):
        pool = DBAPIConnectionPool(lambda: FakeConnection(), max_size=1, acquire_timeout=1)
        entered = threading.Event()
        waiting = threading.Event()
        acquired = threading.Event()
        original_wait = pool._condition.wait

        def observed_wait(timeout=None):
            waiting.set()
            return original_wait(timeout)

        pool._condition.wait = observed_wait

        def waiter():
            entered.set()
            with pool.connection():
                acquired.set()

        with pool.connection():
            thread = threading.Thread(target=waiter)
            thread.start()
            self.assertTrue(entered.wait(1))
            self.assertTrue(waiting.wait(1))
        thread.join(1)
        self.assertFalse(thread.is_alive())
        self.assertTrue(acquired.is_set())
        stats = pool.stats
        self.assertEqual(stats["acquire_wait_count"], 1)
        self.assertEqual(stats["acquire_timeouts"], 0)
        self.assertGreater(stats["acquire_wait_seconds_total"], 0)
        self.assertGreater(stats["acquire_wait_seconds_max"], 0)
        pool.close()

    def test_immediate_acquisition_does_not_count_as_wait(self):
        pool = DBAPIConnectionPool(lambda: FakeConnection(), max_size=1)
        with pool.connection():
            pass
        stats = pool.stats
        self.assertEqual(stats["acquire_wait_count"], 0)
        self.assertEqual(stats["acquire_wait_seconds_total"], 0)
        self.assertEqual(stats["acquire_timeouts"], 0)
        pool.close()

    def test_factory_failure_releases_reserved_capacity_and_wakes_waiter(self):
        factory_started = threading.Event()
        fail_factory = threading.Event()
        waiting = threading.Event()
        calls = 0
        calls_lock = threading.Lock()

        def factory():
            nonlocal calls
            with calls_lock:
                calls += 1
                call_number = calls
            if call_number == 1:
                factory_started.set()
                self.assertTrue(fail_factory.wait(1))
                raise RuntimeError("connect failed")
            return FakeConnection()

        pool = DBAPIConnectionPool(factory, max_size=1, acquire_timeout=1)
        original_wait = pool._condition.wait

        def observed_wait(timeout=None):
            waiting.set()
            return original_wait(timeout)

        pool._condition.wait = observed_wait
        first_errors = []
        second_acquired = threading.Event()

        def first_worker():
            try:
                with pool.connection():
                    pass
            except RuntimeError as exc:
                first_errors.append(str(exc))

        def second_worker():
            with pool.connection():
                second_acquired.set()

        first = threading.Thread(target=first_worker)
        first.start()
        self.assertTrue(factory_started.wait(1))
        second = threading.Thread(target=second_worker)
        second.start()
        self.assertTrue(waiting.wait(1))
        fail_factory.set()
        first.join(1)
        second.join(1)
        self.assertFalse(first.is_alive())
        self.assertFalse(second.is_alive())
        self.assertEqual(first_errors, ["connect failed"])
        self.assertTrue(second_acquired.is_set())
        self.assertEqual(pool.stats["created"], 1)
        self.assertEqual(pool.stats["leased"], 0)
        self.assertEqual(pool.stats["idle"], 1)
        pool.close()

    def test_exception_discards_connection(self):
        made = []
        def factory():
            item = FakeConnection()
            made.append(item)
            return item

        pool = DBAPIConnectionPool(factory, max_size=1)
        with self.assertRaisesRegex(RuntimeError, "broken"):
            with pool.connection():
                raise RuntimeError("broken")
        self.assertTrue(made[0].closed)
        with pool.connection() as replacement:
            self.assertIsNot(replacement, made[0])
        self.assertEqual(len(made), 2)
        pool.close()

    def test_close_rejects_new_leases_and_closes_idle_connections(self):
        made = []
        pool = DBAPIConnectionPool(lambda: made.append(FakeConnection()) or made[-1])
        with pool.connection():
            pass
        pool.close()
        self.assertTrue(made[0].closed)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            with pool.connection():
                pass

    def test_close_waits_for_leased_connection_to_return_before_discard(self):
        made = []
        pool = DBAPIConnectionPool(lambda: made.append(FakeConnection()) or made[-1])
        entered = threading.Event()
        release = threading.Event()

        def worker():
            with pool.connection():
                entered.set()
                release.wait(1)

        thread = threading.Thread(target=worker)
        thread.start()
        self.assertTrue(entered.wait(1))
        pool.close()
        self.assertFalse(made[0].closed)
        release.set()
        thread.join(1)
        self.assertFalse(thread.is_alive())
        self.assertTrue(made[0].closed)
        self.assertEqual(pool.stats["created"], 0)

    def test_invalid_configuration(self):
        with self.assertRaises(TypeError):
            DBAPIConnectionPool(None)
        with self.assertRaises(ValueError):
            DBAPIConnectionPool(lambda: FakeConnection(), max_size=0)
        with self.assertRaises(ValueError):
            DBAPIConnectionPool(lambda: FakeConnection(), acquire_timeout=0)
        with self.assertRaises(ValueError):
            DBAPIConnectionPool(lambda: FakeConnection(), acquire_timeout=float("nan"))


if __name__ == "__main__":
    unittest.main()
