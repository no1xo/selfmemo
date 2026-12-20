import unittest
from argparse import Namespace

from benchmarks.sqlite_vector_search import parse_int_list, run_benchmark


class SQLiteVectorSearchBenchmarkTests(unittest.TestCase):
    def test_parses_sorted_distinct_bounded_integer_lists(self):
        self.assertEqual(
            parse_int_list("10000, 1000,5000", name="vector_counts", minimum=100, maximum=100000),
            (1000, 5000, 10000),
        )

    def test_rejects_invalid_integer_lists(self):
        for value in ("", "1,1", "99", "100001", "abc", "100,,200", ",100", "100,"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    parse_int_list(value, name="vector_counts", minimum=100, maximum=100000)


    def test_rejects_memory_explosive_workloads_before_optional_imports(self):
        args = Namespace(
            vector_counts="100000", dimensions=4096, queries=10,
            k=5, ef_values="64,128", m_values="16,32",
            ef_construction_values="200,400", seed=42,
        )
        with self.assertRaisesRegex(ValueError, "safety limit"):
            run_benchmark(args)

    def test_rejects_mismatched_hnsw_configuration_lists(self):
        args = Namespace(
            vector_counts="100,1000", dimensions=128, queries=10,
            k=5, ef_values="64,128", m_values="16,32",
            ef_construction_values="200", seed=42,
        )
        with self.assertRaisesRegex(ValueError, "same number of entries"):
            run_benchmark(args)

    def test_rejects_invalid_benchmark_dimensions_before_optional_imports(self):
        args = Namespace(
            vector_counts="100,1000", dimensions=1, queries=10,
            k=5, ef_values="64,128", m_values="16,32",
            ef_construction_values="200,400", seed=42,
        )
        with self.assertRaisesRegex(ValueError, "dimensions"):
            run_benchmark(args)
        args.dimensions = 128
        args.queries = 4
        with self.assertRaisesRegex(ValueError, "queries"):
            run_benchmark(args)
        args.queries = 10
        args.k = 101
        with self.assertRaisesRegex(ValueError, "k cannot exceed"):
            run_benchmark(args)
        args.k = 5
        args.seed = -1
        with self.assertRaisesRegex(ValueError, "seed"):
            run_benchmark(args)


if __name__ == "__main__":
    unittest.main()
