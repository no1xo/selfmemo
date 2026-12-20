import unittest

from benchmarks.sql_replication_journal import (
    _journal_statement_kind,
    parse_worker_levels,
    percentile,
    _validate_clock_mode,
    _record_replication_change_postgresql_returning,
    _validate_transaction_hold_ms,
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

    def test_transaction_hold_duration_validation(self):
        self.assertEqual(_validate_transaction_hold_ms(2), 2.0)
        self.assertEqual(_validate_transaction_hold_ms(0), 0.0)
        for value in (-0.1, float("inf"), float("nan"), True):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    _validate_transaction_hold_ms(value)

    def test_clock_mode_is_postgresql_only(self):
        _validate_clock_mode("postgresql", "default")
        _validate_clock_mode("postgresql", "postgresql-update-returning")
        for dialect in ("mysql", "mariadb"):
            with self.subTest(dialect=dialect):
                with self.assertRaises(ValueError):
                    _validate_clock_mode(dialect, "postgresql-update-returning")
        with self.assertRaises(ValueError):
            _validate_clock_mode("postgresql", "unknown")

    def test_postgresql_update_returning_records_event_without_select(self):
        class FakeProvider:
            def __init__(self):
                self.statements = []

            def _execute(self, connection, sql, params=()):
                self.statements.append((sql, params))
                if sql.startswith("UPDATE selfmemo_replication_clock"):
                    return ([{"sequence_value": 42}], 1)
                return ([], 1)

        provider = FakeProvider()
        payload = {
            "document": {"id": "doc-42"},
            "chunks": [{
                "id": "chunk-42", "document_id": "doc-42", "text": "payload",
                "ordinal": 0, "metadata": {},
            }],
        }
        sequence = _record_replication_change_postgresql_returning(
            provider, object(), "doc-42", "upsert", payload
        )
        self.assertEqual(sequence, 42)
        self.assertEqual(len(provider.statements), 3)
        self.assertIn("RETURNING sequence_value", provider.statements[0][0])
        self.assertTrue(provider.statements[1][0].startswith(
            "INSERT INTO selfmemo_replication_journal("
        ))
        self.assertTrue(provider.statements[2][0].startswith(
            "INSERT INTO selfmemo_replication_journal_chunks "
        ))
        self.assertFalse(any("SELECT" in sql for sql, _ in provider.statements))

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
                "  update\n selfmemo_replication_clock SET sequence_value=1"
            ),
            "clock_update",
        )


if __name__ == "__main__":
    unittest.main()
