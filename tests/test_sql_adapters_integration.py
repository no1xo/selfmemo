"""Live SQL adapter integration tests, enabled by the CI service job."""
import os
import unittest

from selfmemo import Chunk, Document, MariaDBStore, MySQLStore, PostgreSQLStore


ENABLED = os.environ.get("SELFMEMO_SQL_INTEGRATION") == "1"


@unittest.skipUnless(ENABLED, "requires the dedicated PostgreSQL/MySQL/MariaDB CI services")
class LiveSQLAdapterIntegrationTests(unittest.TestCase):
    def _exercise(self, store):
        try:
            doc_id = "integration-sql-adapter"
            store.upsert_document(
                Document(doc_id, "database adapter transactional persistence"),
                [Chunk(doc_id + "-chunk", doc_id, "database adapter transactional persistence", 0,
                       {"integration": True})],
            )
            self.assertEqual(store.get_document(doc_id).text,
                             "database adapter transactional persistence")
            results = store.search("database transactional")
            self.assertEqual([result.document_id for result in results], [doc_id])
            self.assertEqual(results[0].score, 1.0)
            store.upsert_document(
                Document(doc_id, "replacement content"),
                [Chunk(doc_id + "-replacement", doc_id, "replacement content", 0)],
            )
            self.assertEqual(store.search("transactional"), [])
            self.assertEqual([r.chunk_id for r in store.search("replacement")],
                             [doc_id + "-replacement"])
            self.assertTrue(store.delete_document(doc_id))
            self.assertIsNone(store.get_document(doc_id))
        finally:
            store.close()

    def test_postgresql_live_round_trip(self):
        store = PostgreSQLStore.connect_postgresql(
            host="127.0.0.1", port=5432, database="selfmemo_test",
            user="postgres", password="selfmemo-test-password",
            timeout_seconds=10, connect_kwargs={"ssl_context": False},
        )
        self._exercise(store)

    def test_mysql_live_round_trip(self):
        store = MySQLStore.connect_mysql(
            host="127.0.0.1", port=3306, database="selfmemo_test",
            user="selfmemo", password="selfmemo-test-password",
            timeout_seconds=10,
        )
        self._exercise(store)

    def test_mariadb_live_round_trip(self):
        store = MariaDBStore.connect_mysql(
            host="127.0.0.1", port=3307, database="selfmemo_test",
            user="selfmemo", password="selfmemo-test-password",
            timeout_seconds=10, dialect="mariadb",
        )
        self._exercise(store)


if __name__ == "__main__":
    unittest.main()
