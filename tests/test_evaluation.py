import json
import math
import unittest

from selfmemo import (
    BenchmarkRunner, EvaluationDataset, EvaluationQuery, MemoryRecord,
    RetrievalEvaluator, SearchResult,
)


def hit(identifier):
    return SearchResult(identifier, identifier + ":chunk", "text", 1.0)


class EvaluationModelTests(unittest.TestCase):
    def test_rejects_invalid_query_and_dataset_records(self):
        with self.assertRaises(TypeError):
            EvaluationQuery(1, "query", ("doc",))
        with self.assertRaises(ValueError):
            EvaluationQuery("", "query", ("doc",))
        with self.assertRaises(TypeError):
            EvaluationQuery("q", "query", "doc")
        with self.assertRaises(ValueError):
            EvaluationQuery("q", "query", ("",))
        with self.assertRaises(ValueError):
            EvaluationQuery("q", "query", ("doc", "doc"))
        query = EvaluationQuery("q", "query", ("doc",))
        with self.assertRaises(ValueError):
            EvaluationDataset((query, query))
        with self.assertRaises(TypeError):
            EvaluationDataset(("not-a-query",))

    def test_empty_dataset_has_zero_metrics_and_valid_json(self):
        report = RetrievalEvaluator().evaluate(
            EvaluationDataset((), name="empty"), lambda query, k: []
        )
        self.assertEqual(report.metrics.query_count, 0)
        self.assertEqual(report.metrics.ndcg_at_k, 0.0)
        self.assertEqual(json.loads(report.to_json())["dataset_name"], "empty")

    def test_json_is_stable_for_fixed_report(self):
        report = RetrievalEvaluator().evaluate(
            EvaluationDataset((EvaluationQuery("q", "query", ("a",)),)),
            lambda query, k: [hit("a")],
        )
        self.assertEqual(report.to_json(), report.to_json())
        self.assertIn('"precision_at_k": 0.2', report.to_json())

    def test_rejects_invalid_evaluator_arguments_and_results(self):
        dataset = EvaluationDataset((EvaluationQuery("q", "query", ("a",)),))
        evaluator = RetrievalEvaluator()
        with self.assertRaises(ValueError):
            evaluator.evaluate(dataset, lambda query, k: [], k=0)
        with self.assertRaises(TypeError):
            evaluator.evaluate(dataset, lambda query, k: [], k=True)
        with self.assertRaises(TypeError):
            evaluator.evaluate(dataset, lambda query, k: [], k=1.5)
        with self.assertRaises(ValueError):
            evaluator.evaluate(dataset, lambda query, k: [], provider_name=" ")
        with self.assertRaises(TypeError):
            evaluator.evaluate(dataset, lambda query, k: None)
        with self.assertRaises(ValueError):
            evaluator.evaluate(dataset, lambda query, k: [object()])


class RetrievalMetricTests(unittest.TestCase):
    def test_precision_recall_mrr_and_ndcg(self):
        dataset = EvaluationDataset((
            EvaluationQuery("q1", "first", ("a", "b")),
            EvaluationQuery("q2", "second", ("z",)),
        ))
        results = {
            "first": [hit("x"), hit("a"), hit("b")],
            "second": [hit("z")],
        }
        report = RetrievalEvaluator().evaluate(
            dataset, lambda query, k: results[query], k=3
        )
        metrics = report.metrics
        self.assertAlmostEqual(metrics.precision_at_k, 0.5)
        self.assertAlmostEqual(metrics.recall_at_k, 1.0)
        self.assertAlmostEqual(metrics.mrr, 0.75)
        q1_dcg = 1 / math.log2(3) + 1 / math.log2(4)
        q1_idcg = 1 + 1 / math.log2(3)
        self.assertAlmostEqual(metrics.ndcg_at_k, (q1_dcg / q1_idcg + 1.0) / 2)
        self.assertEqual(metrics.query_count, 2)
        self.assertGreaterEqual(metrics.mean_latency_ms, 0.0)
        self.assertGreaterEqual(metrics.p95_latency_ms, metrics.p50_latency_ms)

    def test_no_relevant_results_and_empty_relevance_are_zero(self):
        dataset = EvaluationDataset((
            EvaluationQuery("q1", "miss", ("expected",)),
            EvaluationQuery("q2", "none", ()),
        ))
        report = RetrievalEvaluator().evaluate(dataset, lambda query, k: [hit("wrong")])
        self.assertEqual(report.metrics.precision_at_k, 0.0)
        self.assertEqual(report.metrics.recall_at_k, 0.0)
        self.assertEqual(report.metrics.mrr, 0.0)
        self.assertEqual(report.metrics.ndcg_at_k, 0.0)

    def test_duplicate_document_chunks_count_once(self):
        dataset = EvaluationDataset((EvaluationQuery("q", "query", ("doc",)),))
        report = RetrievalEvaluator().evaluate(
            dataset, lambda query, k: [hit("doc"), hit("doc"), hit("other")], k=2
        )
        self.assertEqual(report.query_results[0].retrieved_ids, ("doc", "other"))
        self.assertEqual(report.metrics.precision_at_k, 0.5)

    def test_memory_records_are_supported(self):
        memory = MemoryRecord("memory-1", "A stored fact.", "semantic")
        dataset = EvaluationDataset((EvaluationQuery("q", "fact", ("memory-1",)),))
        report = RetrievalEvaluator().evaluate(dataset, lambda query, k: [memory])
        self.assertEqual(report.metrics.recall_at_k, 1.0)


class BenchmarkRunnerTests(unittest.TestCase):
    def test_compares_providers_in_sorted_order(self):
        dataset = EvaluationDataset((EvaluationQuery("q", "query", ("a",)),))
        reports = BenchmarkRunner().run(dataset, {
            "z-provider": lambda query, k: [hit("wrong")],
            "a-provider": lambda query, k: [hit("a")],
        })
        self.assertEqual(list(reports), ["a-provider", "z-provider"])
        self.assertEqual(reports["a-provider"].metrics.mrr, 1.0)
        self.assertEqual(reports["z-provider"].metrics.mrr, 0.0)

    def test_requires_at_least_one_provider(self):
        with self.assertRaises(ValueError):
            BenchmarkRunner().run(EvaluationDataset(()), {})


if __name__ == "__main__":
    unittest.main()
