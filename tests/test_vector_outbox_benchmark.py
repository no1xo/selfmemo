import unittest
from argparse import Namespace

from benchmarks.vector_outbox_drain import run_benchmark


class VectorOutboxDrainBenchmarkTests(unittest.TestCase):
    def test_reports_batching_throughput_and_python_peak_memory(self):
        report = run_benchmark(Namespace(
            documents=5,
            chunks_per_document=3,
            batch_size=2,
            claim_page_size=2,
            chunk_bytes=32,
            embedding_delay_ms=0.0,
            vector_delay_ms=0.0,
        ))

        self.assertEqual(report["benchmark"], "vector-outbox-drain")
        result = report["result"]
        self.assertEqual(result["attempted"], 5)
        self.assertEqual(result["succeeded"], 5)
        self.assertEqual(result["failed"], 0)
        self.assertEqual(result["superseded"], 0)
        self.assertEqual(result["embedding_calls"], 3)
        self.assertEqual(result["vector_upsert_calls"], 3)
        self.assertEqual(result["vectors_embedded"], 15)
        self.assertEqual(result["vectors_upserted"], 15)
        self.assertGreater(result["elapsed_seconds"], 0)
        self.assertGreater(result["python_peak_allocated_bytes"], 0)

    def test_rejects_invalid_benchmark_dimensions(self):
        args = Namespace(
            documents=0,
            chunks_per_document=1,
            batch_size=1,
            claim_page_size=2,
            chunk_bytes=32,
            embedding_delay_ms=0.0,
            vector_delay_ms=0.0,
        )
        with self.assertRaisesRegex(ValueError, "documents"):
            run_benchmark(args)


if __name__ == "__main__":
    unittest.main()
