import unittest
from argparse import Namespace

from benchmarks.sql_replication_fanout import run_benchmark


class SQLReplicationFanoutBenchmarkTests(unittest.TestCase):
    def test_parallel_targets_reduce_latency_and_preserve_all_outbox_work(self):
        report = run_benchmark(Namespace(
            documents=8, targets=4, apply_delay_ms=3.0, max_workers=4,
        ))
        sequential, parallel = report["results"]
        self.assertEqual(report["benchmark"], "sql-replication-target-fanout")
        self.assertEqual(sequential["replication_operations"], 32)
        self.assertEqual(parallel["replication_operations"], 32)
        self.assertEqual(sequential["applied_operations"], 32)
        self.assertEqual(parallel["applied_operations"], 32)
        self.assertEqual(sequential["pending_after"], 0)
        self.assertEqual(parallel["pending_after"], 0)
        self.assertGreater(sequential["elapsed_seconds"], 0)
        self.assertGreater(parallel["elapsed_seconds"], 0)
        self.assertLess(parallel["elapsed_seconds"], sequential["elapsed_seconds"])

    def test_single_target_has_no_parallel_fanout_gain(self):
        report = run_benchmark(Namespace(
            documents=4, targets=1, apply_delay_ms=0.0, max_workers=4,
        ))
        sequential, parallel = report["results"]
        self.assertEqual(sequential["applied_operations"], 4)
        self.assertEqual(parallel["applied_operations"], 4)
        self.assertEqual(sequential["pending_after"], 0)
        self.assertEqual(parallel["pending_after"], 0)

    def test_rejects_invalid_dimensions(self):
        args = Namespace(documents=0, targets=2, apply_delay_ms=1.0, max_workers=2)
        with self.assertRaisesRegex(ValueError, "documents"):
            run_benchmark(args)
        args.documents = 2
        args.targets = 33
        with self.assertRaisesRegex(ValueError, "targets"):
            run_benchmark(args)
        args.targets = 2
        args.max_workers = 0
        with self.assertRaisesRegex(ValueError, "max_workers"):
            run_benchmark(args)
        args.max_workers = 2
        args.apply_delay_ms = float("inf")
        with self.assertRaisesRegex(ValueError, "apply_delay_ms"):
            run_benchmark(args)


if __name__ == "__main__":
    unittest.main()
