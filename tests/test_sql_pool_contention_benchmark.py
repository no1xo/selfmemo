import unittest
from argparse import Namespace

from benchmarks.sql_pool_contention import run_benchmark


class SQLPoolContentionBenchmarkTests(unittest.TestCase):
    def test_reports_contention_and_respects_pool_bound(self):
        report = run_benchmark(Namespace(
            workers=4,
            pool_size=1,
            requests_per_worker=3,
            hold_ms=2.0,
            factory_delay_ms=0.0,
            acquire_timeout_ms=1000.0,
        ))
        result = report["result"]
        self.assertEqual(report["benchmark"], "sql-pool-contention")
        self.assertEqual(result["attempted"], 12)
        self.assertEqual(result["succeeded"], 12)
        self.assertEqual(result["timeouts"], 0)
        self.assertLessEqual(result["connections_created"], 1)
        self.assertEqual(result["pool"]["created"], 1)
        self.assertEqual(result["pool"]["leased"], 0)
        self.assertGreater(result["pool"]["acquire_wait_count"], 0)
        self.assertGreater(result["pool"]["acquire_wait_seconds_total"], 0)
        self.assertGreater(result["throughput_requests_per_second"], 0)
        self.assertIsNotNone(result["request_latency_ms"]["p99"])

    def test_rejects_invalid_dimensions(self):
        args = Namespace(
            workers=0,
            pool_size=1,
            requests_per_worker=1,
            hold_ms=0.0,
            factory_delay_ms=0.0,
            acquire_timeout_ms=1000.0,
        )
        with self.assertRaisesRegex(ValueError, "workers"):
            run_benchmark(args)

    def test_reports_acquisition_timeouts_without_retry(self):
        report = run_benchmark(Namespace(
            workers=4,
            pool_size=1,
            requests_per_worker=1,
            hold_ms=20.0,
            factory_delay_ms=0.0,
            acquire_timeout_ms=1.0,
        ))
        result = report["result"]
        self.assertEqual(result["attempted"], 4)
        self.assertEqual(result["succeeded"] + result["timeouts"], 4)
        self.assertGreater(result["timeouts"], 0)
        self.assertEqual(result["pool"]["acquire_timeouts"], result["timeouts"])


if __name__ == "__main__":
    unittest.main()
