import unittest

from benchmarks.sql_replication_drain import _positive_int, percentile, summarize


class SQLReplicationDrainBenchmarkTests(unittest.TestCase):
    def test_percentile_uses_nearest_rank_and_milliseconds(self):
        self.assertEqual(percentile([1_000_000, 2_000_000, 3_000_000, 4_000_000], 0.50), 2.0)
        self.assertEqual(percentile([1_000_000, 2_000_000, 3_000_000, 4_000_000], 0.95), 4.0)
        self.assertEqual(percentile([], 0.95), None)

    def test_percentile_rejects_invalid_quantile(self):
        for quantile in (-0.1, 1.1):
            with self.subTest(quantile=quantile):
                with self.assertRaises(ValueError):
                    percentile([1], quantile)

    def test_summarize_reports_empty_and_nonempty_samples(self):
        self.assertEqual(
            summarize([]),
            {"count": 0, "p50": None, "p95": None, "p99": None, "mean": None},
        )
        result = summarize([1_000_000, 3_000_000])
        self.assertEqual(result["count"], 2)
        self.assertEqual(result["p50"], 1.0)
        self.assertEqual(result["p95"], 3.0)
        self.assertEqual(result["mean"], 2.0)

    def test_positive_integer_validation_rejects_bool_and_bounds(self):
        self.assertEqual(_positive_int(3, "documents"), 3)
        for value in (True, 0, -1, 100_001):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    _positive_int(value, "documents")


if __name__ == "__main__":
    unittest.main()
