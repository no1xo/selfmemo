import unittest

from selfmemo.models import SearchResult
from selfmemo.ranking import order_search_results


class SearchResultOrderingTests(unittest.TestCase):
    def test_equal_chunk_ids_use_document_id_as_final_tie_breaker(self):
        results = [
            SearchResult("doc-z", "shared-chunk", "Z", 0.8),
            SearchResult("doc-a", "shared-chunk", "A", 0.8),
            SearchResult("doc-b", "other-chunk", "B", 0.8),
        ]

        expected = [
            ("other-chunk", "doc-b"),
            ("shared-chunk", "doc-a"),
            ("shared-chunk", "doc-z"),
        ]
        self.assertEqual(
            [(item.chunk_id, item.document_id) for item in order_search_results(results)],
            expected,
        )
        self.assertEqual(
            [(item.chunk_id, item.document_id) for item in order_search_results(list(reversed(results)))],
            expected,
        )

    def test_score_and_chunk_id_precedence_remain_unchanged(self):
        results = [
            SearchResult("doc-a", "chunk-z", "Z", 0.9),
            SearchResult("doc-z", "chunk-a", "A", 0.9),
            SearchResult("doc-a", "chunk-a", "lower", 0.8),
        ]
        self.assertEqual(
            [(item.chunk_id, item.document_id) for item in order_search_results(results)],
            [("chunk-a", "doc-z"), ("chunk-z", "doc-a"), ("chunk-a", "doc-a")],
        )


if __name__ == "__main__":
    unittest.main()
