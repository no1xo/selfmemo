import unittest

from selfmemo import (
    BackendDescriptor, BackendRegistry, SQLiteStore, SQLiteVectorStore,
)


class BackendRegistryTests(unittest.TestCase):
    def setUp(self):
        self.registry = BackendRegistry()
        self.sql_local = SQLiteStore()
        self.sql_remote_mock = SQLiteStore()
        self.vector_local = SQLiteVectorStore()
        self.vector_remote_mock = SQLiteVectorStore()

    def tearDown(self):
        for backend in (
            self.sql_local, self.sql_remote_mock,
            self.vector_local, self.vector_remote_mock,
        ):
            backend.close()

    def register(self, backend_id, kind, backend_type, location, role, priority, provider):
        return self.registry.register(
            BackendDescriptor(
                backend_id=backend_id,
                kind=kind,
                backend_type=backend_type,
                location=location,
                role=role,
                priority=priority,
            ),
            provider,
        )

    def test_registers_multiple_local_and_remote_sql_and_vector_instances(self):
        self.register("sql-local", "sql", "sqlite", "local", "primary", 10, self.sql_local)
        self.register("sql-remote", "sql", "postgresql", "remote", "replica", 20, self.sql_remote_mock)
        self.register("vec-local", "vector", "qdrant", "local", "primary", 10, self.vector_local)
        self.register("vec-remote", "vector", "qdrant-cloud", "remote", "replica", 20, self.vector_remote_mock)

        self.assertEqual(len(self.registry.list(kind="sql")), 2)
        self.assertEqual(len(self.registry.list(kind="vector")), 2)
        self.assertEqual(
            {item.descriptor.backend_id for item in self.registry.list(location="remote")},
            {"sql-remote", "vec-remote"},
        )
        self.assertIs(self.registry.resolve("sql").provider, self.sql_local)
        self.assertIs(self.registry.resolve("vector").provider, self.vector_local)
        self.assertIs(self.registry.resolve("sql", "sql-remote").provider, self.sql_remote_mock)

    def test_independent_and_replica_are_not_implicitly_selected(self):
        self.register("sql-archive", "sql", "sqlite", "local", "independent", 1, self.sql_local)
        with self.assertRaisesRegex(LookupError, "no primary"):
            self.registry.resolve("sql")
        self.assertIs(self.registry.resolve("sql", "sql-archive").provider, self.sql_local)

    def test_equal_priority_primaries_are_ambiguous(self):
        self.register("sql-a", "sql", "sqlite", "local", "primary", 10, self.sql_local)
        self.register("sql-b", "sql", "sqlite", "remote", "primary", 10, self.sql_remote_mock)
        with self.assertRaisesRegex(LookupError, "ambiguous"):
            self.registry.resolve("sql")

    def test_duplicate_registration_requires_explicit_replace(self):
        self.register("sql-main", "sql", "sqlite", "local", "primary", 10, self.sql_local)
        with self.assertRaisesRegex(ValueError, "already registered"):
            self.register("sql-main", "sql", "sqlite", "remote", "primary", 10, self.sql_remote_mock)
        self.registry.register(
            BackendDescriptor("sql-main", "sql", "sqlite", "remote", "primary", 10),
            self.sql_remote_mock,
            replace=True,
        )
        self.assertIs(self.registry.resolve("sql").provider, self.sql_remote_mock)

    def test_rejects_incomplete_provider_contract(self):
        with self.assertRaisesRegex(TypeError, "missing required methods"):
            self.registry.register(
                BackendDescriptor("broken", "vector", "custom", "remote"),
                object(),
            )

    def test_unregister_does_not_close_caller_owned_provider_by_default(self):
        class CloseTrackingStore:
            def __init__(self):
                self.closed = False

            def upsert_document(self, document, chunks): pass
            def get_document(self, document_id): return None
            def delete_document(self, document_id): return False
            def search(self, query, *, limit=5): return []
            def close(self): self.closed = True

        provider = CloseTrackingStore()
        self.registry.register(
            BackendDescriptor("owned", "sql", "custom", "local"), provider
        )
        self.assertTrue(self.registry.unregister("sql", "owned"))
        self.assertFalse(provider.closed)

        self.registry.register(
            BackendDescriptor("owned-close", "sql", "custom", "local"), provider
        )
        self.assertTrue(self.registry.unregister("sql", "owned-close", close=True))
        self.assertTrue(provider.closed)

    def test_descriptor_rejects_invalid_metadata(self):
        with self.assertRaisesRegex(ValueError, "location"):
            BackendDescriptor("bad", "sql", "sqlite", "cloud")
        with self.assertRaisesRegex(ValueError, "priority"):
            BackendDescriptor("bad", "sql", "sqlite", "local", priority=True)


if __name__ == "__main__":
    unittest.main()
