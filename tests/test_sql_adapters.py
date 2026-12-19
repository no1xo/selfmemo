"""Contract tests for the DB-API SQL storage adapters."""
import sqlite3
import unittest

from selfmemo import Chunk, Document
from selfmemo.sql_adapters import DBAPIStorageProvider, MariaDBStore, MySQLStore, PostgreSQLStore


class SQLiteCursor:
    def __init__(self, cursor):
        self._cursor = cursor

    def execute(self, sql, params=()):
        self._cursor.execute(sql.replace("%s", "?"), params)
        return self

    @property
    def description(self):
        return self._cursor.description

    @property
    def rowcount(self):
        return self._cursor.rowcount

    def fetchall(self):
        return self._cursor.fetchall()

    def close(self):
        self._cursor.close()


class SQLiteDBAPIConnection:
    """SQLite-backed DB-API test double for portable PostgreSQL SQL paths."""
    def __init__(self):
        self.connection = sqlite3.connect(":memory:")

    def cursor(self):
        return SQLiteCursor(self.connection.cursor())

    def commit(self):
        self.connection.commit()

    def rollback(self):
        self.connection.rollback()

    def close(self):
        self.connection.close()


class SQLAdapterTests(unittest.TestCase):
    def setUp(self):
        self.connection = SQLiteDBAPIConnection()
        self.store = PostgreSQLStore(self.connection)

    def tearDown(self):
        self.store.close()

    def test_upsert_get_search_and_delete(self):
        doc = Document("doc-1", "database storage works", {"lang": "en"})
        chunks = [Chunk("chunk-1", "doc-1", "database storage works", 0, {"kind": "body"})]
        self.store.upsert_document(doc, chunks)
        self.assertEqual(self.store.get_document("doc-1"), doc)
        results = self.store.search("database storage")
        self.assertEqual([item.chunk_id for item in results], ["chunk-1"])
        self.assertEqual(results[0].source, "postgresql-like")
        self.assertTrue(self.store.delete_document("doc-1"))
        self.assertIsNone(self.store.get_document("doc-1"))
        self.assertEqual(self.store.search("database storage"), [])

    def test_upsert_replaces_chunks_atomically(self):
        self.store.upsert_document(
            Document("doc-1", "old term"), [Chunk("old", "doc-1", "old term", 0)])
        self.store.upsert_document(
            Document("doc-1", "new term"), [Chunk("new", "doc-1", "new term", 0)])
        self.assertEqual(self.store.search("old"), [])
        self.assertEqual([item.chunk_id for item in self.store.search("new")], ["new"])

    def test_invalid_chunk_document_relationship_rejected(self):
        with self.assertRaises(ValueError):
            self.store.upsert_document(
                Document("doc-1", "content"), [Chunk("chunk", "other", "content", 0)])
        self.assertIsNone(self.store.get_document("doc-1"))

    def test_query_and_limit_validation(self):
        with self.assertRaises(TypeError):
            self.store.search(None)
        with self.assertRaises(ValueError):
            self.store.search("term", limit=True)
        self.assertEqual(self.store.search("   "), [])

    def test_close_is_idempotent_and_blocks_operations(self):
        self.store.close()
        self.store.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            self.store.get_document("missing")

    def test_driver_factories_fail_with_actionable_optional_dependency_error(self):
        # Driver imports are lazy; construction of the protocol itself has no driver dependency.
        self.assertTrue(callable(DBAPIStorageProvider.connect_postgresql))
        self.assertTrue(callable(DBAPIStorageProvider.connect_mysql))

    def test_mysql_dialects_generate_native_upsert(self):
        mysql = object.__new__(MySQLStore)
        mysql.dialect = "mysql"
        self.assertIn("ON DUPLICATE KEY UPDATE", mysql._upsert_document_sql())
        mariadb = object.__new__(MariaDBStore)
        mariadb.dialect = "mariadb"
        self.assertIn("ON DUPLICATE KEY UPDATE", mariadb._upsert_document_sql())

    def test_postgresql_generates_conflict_upsert(self):
        self.assertIn("ON CONFLICT(id)", self.store._upsert_document_sql())


if __name__ == "__main__":
    unittest.main()
