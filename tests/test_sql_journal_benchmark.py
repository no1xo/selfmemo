import unittest

from benchmarks.sql_replication_journal import (
    _journal_statement_kind,
    parse_worker_levels,
    percentile,
)


class SQLJournalBenchmarkUnitTests(unittest.TestCase):
    def test_worker_levels_are_sorted_and_unique(self):
        self.assertEqual(parse_worker_levels("8, 1,4,2"), (1, 2, 4, 8))

    def test_worker_levels_reject_invalid_values(self):
        for raw in ("", "0,2", "1,1", "2,nope", "65"):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    parse_worker_levels(raw)

    def test_nearest_rank_percentiles(self):
        samples = [10_000_000, 20_000_000, 30_000_000, 40_000_000]
        self.assertEqual(percentile(samples, 0.50), 20.0)
        self.assertEqual(percentile(samples, 0.95), 40.0)
        self.assertEqual(percentile([], 0.95), None)

    def test_percentile_rejects_out_of_range_quantile(self):
        with self.assertRaises(ValueError):
            percentile([1], 1.1)

    def test_journal_statement_classification(self):
        cases = {
            "UPDATE selfmemo_replication_clock SET sequence_value=sequence_value+1 WHERE singleton=1":
                "clock_update",
            "SELECT sequence_value FROM selfmemo_replication_clock WHERE singleton=1 FOR UPDATE":
                "clock_select",
            "INSERT INTO selfmemo_replication_journal(sequence_value, document_id) VALUES (%s, %s)":
                "journal_header_insert",
            "INSERT INTO selfmemo_replication_journal_chunks (sequence_value, chunk_id) VALUES (%s, %s)":
                "journal_chunk_insert",
            "INSERT INTO selfmemo_documents(id, text) VALUES (%s, %s)": None,
        }
        for sql, expected in cases.items():
            with self.subTest(sql=sql):
                self.assertEqual(_journal_statement_kind(sql), expected)

    def test_journal_statement_classification_normalizes_whitespace(self):
        self.assertEqual(
            _journal_statement_kind(
                "  update\\n selfmemo_replication_clock SET sequence_value=1"
            ),
            "clock_update",
        )


if __name__ == "__main__":
    unittest.main()
