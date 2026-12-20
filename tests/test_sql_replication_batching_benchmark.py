import unittest
from argparse import Namespace

from benchmarks.sql_replication_batching import parse_batch_sizes, run_benchmark


class SQLReplicationBatchingBenchmarkTests(unittest.TestCase):
    def test_parses_sorted_distinct_bounded_batch_sizes(self):
        self.assertEqual(parse_batch_sizes("64, 1,16"), (1, 16, 64))

    def test_rejects_invalid_batch_size_lists(self):
        for value in ("", "1,1", "0,2", "257", "one,2"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    parse_batch_sizes(value)

    def test_rejects_invalid_benchmark_dimensions_before_connecting(self):
        args = Namespace(
            batch_sizes="1,4,16", documents=0, chunks_per_document=1,
            payload_bytes=512, pool_size=4, replica_dialect="mysql",
        )
        with self.assertRaisesRegex(ValueError, "documents"):
            run_benchmark(args)
        args.documents = 10
        args.chunks_per_document = 257
        with self.assertRaisesRegex(ValueError, "chunks_per_document"):
            run_benchmark(args)
        args.chunks_per_document = 1
        args.payload_bytes = 0
        with self.assertRaisesRegex(ValueError, "payload_bytes"):
            run_benchmark(args)
        args.payload_bytes = 512
        args.pool_size = 0
        with self.assertRaisesRegex(ValueError, "pool_size"):
            run_benchmark(args)


if __name__ == "__main__":
    unittest.main()
