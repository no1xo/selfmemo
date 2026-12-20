import importlib.util
import sqlite3
import tempfile
import unittest
from pathlib import Path
from selfmemo import EmbeddingSpace, SQLiteVectorStore, VectorRecord

class SQLiteVectorStoreTests(unittest.TestCase):
    def setUp(self):
        self.store = SQLiteVectorStore()
        self.space = EmbeddingSpace("test", "tiny-model", "1", 3)
    def tearDown(self): self.store.close()

    def test_cosine_search_and_embedding_space_isolation(self):
        other = EmbeddingSpace("test", "other-model", "1", 3)
        self.store.upsert_vectors([
            VectorRecord("doc-a", "chunk-a", self.space, (1, 0, 0), text="alpha text"),
            VectorRecord("doc-b", "chunk-b", self.space, (0, 1, 0), text="beta text"),
            VectorRecord("doc-c", "chunk-c", other, (1, 0, 0)),
        ])
        results = self.store.search_vectors((0.9, 0.1, 0), space=self.space)
        self.assertEqual([item.chunk_id for item in results], ["chunk-a", "chunk-b"])
        self.assertGreater(results[0].score, results[1].score)
        self.assertEqual(results[0].source, "sqlite-vector")
        self.assertEqual(results[0].text, "alpha text")

    def test_chunk_identity_is_scoped_to_document(self):
        self.store.upsert_vectors([
            VectorRecord("doc-b", "shared-chunk", self.space, (1, 0, 0), text="B"),
            VectorRecord("doc-a", "shared-chunk", self.space, (1, 0, 0), text="A"),
        ])
        results = self.store.search_vectors((1, 0, 0), space=self.space, limit=2)
        self.assertEqual(
            [(item.document_id, item.chunk_id, item.text) for item in results],
            [("doc-a", "shared-chunk", "A"), ("doc-b", "shared-chunk", "B")],
        )
        self.assertEqual(self.store.delete_document("doc-a"), 1)
        remaining = self.store.search_vectors((1, 0, 0), space=self.space)
        self.assertEqual([(item.document_id, item.text) for item in remaining], [("doc-b", "B")])

    def test_upsert_rejects_duplicate_document_chunk_identity(self):
        record = VectorRecord("doc-a", "same", self.space, (1, 0, 0))
        with self.assertRaisesRegex(ValueError, "duplicate document/chunk identities"):
            self.store.upsert_vectors([record, record])
        self.assertEqual(self.store.search_vectors((1, 0, 0), space=self.space), [])

    def test_top_k_is_exact_and_ties_use_chunk_id_order(self):
        tied = [
            VectorRecord("doc", chunk_id, self.space, (1, 0, 0), text=chunk_id)
            for chunk_id in ("zeta", "alpha", "gamma", "beta", "delta")
        ]
        self.store.upsert_vectors(tied)
        results = self.store.search_vectors((1, 0, 0), space=self.space, limit=3)
        self.assertEqual([item.chunk_id for item in results], ["alpha", "beta", "delta"])
        self.assertTrue(all(item.score == 1.0 for item in results))

    def test_upsert_replaces_vector_and_stale_chunks_in_same_namespace(self):
        self.store.upsert_vectors([
            VectorRecord("doc-a", "old-chunk", self.space, (1, 0, 0)),
        ])
        self.store.upsert_vectors([
            VectorRecord("doc-a", "new-chunk", self.space, (0, 1, 0)),
        ])
        results = self.store.search_vectors((0, 1, 0), space=self.space)
        self.assertEqual([item.chunk_id for item in results], ["new-chunk"])
        self.assertAlmostEqual(results[0].score, 1.0)

    def test_delete_by_document_and_optional_space(self):
        other = EmbeddingSpace("test", "other", "1", 3)
        self.store.upsert_vectors([
            VectorRecord("doc-a", "a", self.space, (1, 0, 0)),
            VectorRecord("doc-a", "b", other, (1, 0, 0)),
        ])
        self.assertEqual(self.store.delete_document("doc-a", space=self.space), 1)
        self.assertEqual(len(self.store.search_vectors((1, 0, 0), space=other)), 1)
        self.assertEqual(self.store.delete_document("doc-a"), 1)

    def test_single_and_batch_search_limits_require_positive_integers(self):
        invalid_limits = (True, 1.5, 0)
        for limit in invalid_limits:
            with self.subTest(limit=limit, operation="single"):
                with self.assertRaisesRegex(ValueError, "limit must be a positive integer"):
                    self.store.search_vectors((1, 0, 0), space=self.space, limit=limit)
            with self.subTest(limit=limit, operation="batch"):
                with self.assertRaisesRegex(ValueError, "limit must be a positive integer"):
                    self.store.search_vectors_batch(
                        [(1, 0, 0)], space=self.space, limit=limit
                    )

    def test_invalid_dimensions_zero_and_non_finite_vectors(self):
        with self.assertRaises(ValueError): VectorRecord("d", "c", self.space, (1, 0))
        with self.assertRaises(ValueError): VectorRecord("d", "c", self.space, (0, 0, 0))
        with self.assertRaises(ValueError): VectorRecord("d", "c", self.space, (1, float("nan"), 0))
        with self.assertRaises(ValueError): self.store.search_vectors((1, 0), space=self.space)

class VectorSchemaMigrationTests(unittest.TestCase):
    def test_legacy_chunk_primary_key_migrates_without_data_loss(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy-vectors.db"
            space = EmbeddingSpace("provider", "model", "v1", 2)
            connection = sqlite3.connect(path)
            connection.execute("""
                CREATE TABLE vectors (
                    document_id TEXT NOT NULL, chunk_id TEXT NOT NULL,
                    provider TEXT NOT NULL, model TEXT NOT NULL, version TEXT NOT NULL,
                    dimensions INTEGER NOT NULL, vector_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL, text TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY (chunk_id, provider, model, version, dimensions)
                )
            """)
            connection.execute("""
                CREATE INDEX idx_vectors_space
                ON vectors(provider, model, version, dimensions)
            """)
            connection.execute("""
                CREATE INDEX idx_vectors_document ON vectors(document_id)
            """)
            connection.execute(
                "INSERT INTO vectors VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("doc-a", "shared", "provider", "model", "v1", 2,
                 "[1.0, 0.0]", "{}", "legacy"),
            )
            connection.commit()
            connection.close()

            with SQLiteVectorStore(path) as migrated:
                migrated.upsert_vectors([
                    VectorRecord("doc-b", "shared", space, (0, 1), text="new")
                ])
                results = migrated.search_vectors((1, 0), space=space, limit=2)
                self.assertEqual(
                    [(item.document_id, item.chunk_id, item.text) for item in results],
                    [("doc-a", "shared", "legacy"), ("doc-b", "shared", "new")],
                )

class VectorPersistenceTests(unittest.TestCase):
    def test_persistence_across_connections(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vectors.db"
            space = EmbeddingSpace("provider", "model", "v1", 2)
            with SQLiteVectorStore(path) as store:
                store.upsert_vectors([VectorRecord("doc", "chunk", space, (1, 0), text="persisted")])
            with SQLiteVectorStore(path) as reopened:
                results = reopened.search_vectors((1, 0), space=space)
                self.assertEqual(len(results), 1)
                self.assertEqual(results[0].chunk_id, "chunk")
                self.assertEqual(results[0].text, "persisted")

if __name__ == "__main__": unittest.main()

class SQLiteNumpyCacheTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy optional extra is not installed")
    def test_numpy_cache_snapshot_probe_handles_empty_embedding_space(self):
        space = EmbeddingSpace("test", "empty-cache", "1", 2)
        with SQLiteVectorStore(numpy_cache_max_bytes=4096) as store:
            self.assertEqual(store.search_vectors((1, 0), space=space), [])
            self.assertEqual(store._numpy_cache_bytes, 0)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy optional extra is not installed")
    def test_numpy_cache_falls_back_for_duplicate_chunk_ids_across_documents(self):
        space = EmbeddingSpace("test", "duplicate-cache", "1", 2)
        with SQLiteVectorStore(numpy_cache_max_bytes=4096) as store:
            store.upsert_vectors([
                VectorRecord("doc-b", "shared", space, (1, 0), text="B"),
                VectorRecord("doc-a", "shared", space, (1, 0), text="A"),
            ])
            results = store.search_vectors((1, 0), space=space, limit=2)
            self.assertEqual(
                [(item.document_id, item.text) for item in results],
                [("doc-a", "A"), ("doc-b", "B")],
            )
            self.assertEqual(store._numpy_cache_bytes, 0)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy optional extra is not installed")
    def test_numpy_cache_matches_exact_search_and_preserves_tie_order(self):
        space = EmbeddingSpace("test", "cache-model", "1", 3)
        records = [
            VectorRecord("doc", chunk_id, space, vector, metadata={"id": chunk_id}, text=chunk_id)
            for chunk_id, vector in (
                ("zeta", (1, 0, 0)), ("alpha", (1, 0, 0)),
                ("beta", (0, 1, 0)), ("gamma", (0.7, 0.7, 0)),
            )
        ]
        with SQLiteVectorStore(numpy_cache_max_bytes=4096) as cached:
            with SQLiteVectorStore() as baseline:
                cached.upsert_vectors(records)
                baseline.upsert_vectors(records)
                expected = baseline.search_vectors((1, 0, 0), space=space, limit=3)
                actual = cached.search_vectors((1, 0, 0), space=space, limit=3)
                self.assertEqual([item.chunk_id for item in actual], [item.chunk_id for item in expected])
                for left, right in zip(actual, expected):
                    self.assertAlmostEqual(left.score, right.score, places=12)
                self.assertGreater(cached._numpy_cache_bytes, 0)
                self.assertLessEqual(cached._numpy_cache_bytes, 4096)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy optional extra is not installed")
    def test_numpy_cache_invalidates_after_upsert_and_delete(self):
        space = EmbeddingSpace("test", "cache-model", "1", 2)
        with SQLiteVectorStore(numpy_cache_max_bytes=4096) as store:
            store.upsert_vectors([VectorRecord("doc", "old", space, (1, 0))])
            self.assertEqual([r.chunk_id for r in store.search_vectors((1, 0), space=space)], ["old"])
            self.assertGreater(store._numpy_cache_bytes, 0)
            store.upsert_vectors([VectorRecord("doc", "new", space, (0, 1))])
            self.assertEqual(store._numpy_cache_bytes, 0)
            self.assertEqual([r.chunk_id for r in store.search_vectors((0, 1), space=space)], ["new"])
            self.assertEqual(store.delete_document("doc", space=space), 1)
            self.assertEqual(store._numpy_cache_bytes, 0)
            self.assertEqual(store.search_vectors((0, 1), space=space), [])

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy optional extra is not installed")
    def test_numpy_cache_detects_commits_from_another_connection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "shared-vectors.db"
            space = EmbeddingSpace("test", "cache-model", "1", 2)
            with SQLiteVectorStore(path, numpy_cache_max_bytes=4096) as reader:
                with SQLiteVectorStore(path) as writer:
                    writer.upsert_vectors([VectorRecord("doc-a", "a", space, (1, 0))])
                self.assertEqual([r.chunk_id for r in reader.search_vectors((1, 0), space=space)], ["a"])
                with SQLiteVectorStore(path) as writer:
                    writer.upsert_vectors([VectorRecord("doc-b", "b", space, (0, 1))])
                self.assertEqual(
                    [r.chunk_id for r in reader.search_vectors((0, 1), space=space)], ["b", "a"]
                )

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy optional extra is not installed")
    def test_numpy_cache_respects_memory_budget_and_falls_back(self):
        space = EmbeddingSpace("test", "cache-model", "1", 3)
        with SQLiteVectorStore(numpy_cache_max_bytes=1) as store:
            store.upsert_vectors([VectorRecord("doc", "chunk", space, (1, 0, 0))])
            result = store.search_vectors((1, 0, 0), space=space)
            self.assertEqual([item.chunk_id for item in result], ["chunk"])
            self.assertEqual(store._numpy_cache_bytes, 0)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy optional extra is not installed")
    def test_numpy_cache_applies_chunk_id_tie_break_at_top_k_boundary(self):
        space = EmbeddingSpace("test", "tie-cache", "1", 3)
        records = [
            VectorRecord("doc", chunk_id, space, (1, 0, 0))
            for chunk_id in ("zeta", "alpha", "gamma", "beta", "delta")
        ]
        with SQLiteVectorStore(numpy_cache_max_bytes=4096) as store:
            store.upsert_vectors(records)
            results = store.search_vectors((1, 0, 0), space=space, limit=3)
            self.assertEqual([item.chunk_id for item in results], ["alpha", "beta", "delta"])

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy optional extra is not installed")
    def test_numpy_cache_positive_partition_preserves_cutoff_ties(self):
        space = EmbeddingSpace("test", "partition-ties", "1", 3)
        records = [
            VectorRecord("doc", "best", space, (1, 0, 0)),
            VectorRecord("doc", "zeta", space, (0.8, 0.6, 0)),
            VectorRecord("doc", "alpha", space, (0.8, 0.6, 0)),
            VectorRecord("doc", "gamma", space, (0.8, 0.6, 0)),
            VectorRecord("doc", "worse", space, (0, 1, 0)),
        ]
        with SQLiteVectorStore(numpy_cache_max_bytes=4096) as store:
            store.upsert_vectors(records)
            results = store.search_vectors((1, 0, 0), space=space, limit=3)
            self.assertEqual([item.chunk_id for item in results], ["best", "alpha", "gamma"])

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy optional extra is not installed")
    def test_numpy_cache_uses_aggregate_lru_budget_across_spaces(self):
        first = EmbeddingSpace("test", "first", "1", 2)
        second = EmbeddingSpace("test", "second", "1", 2)
        with SQLiteVectorStore(numpy_cache_max_bytes=36) as store:
            store.upsert_vectors([
                VectorRecord("doc-1", "a", first, (1, 0)),
                VectorRecord("doc-2", "b", second, (0, 1)),
            ])
            store.search_vectors((1, 0), space=first)
            self.assertEqual(len(store._numpy_cache), 1)
            store.search_vectors((0, 1), space=second)
            self.assertEqual(len(store._numpy_cache), 1)
            self.assertLessEqual(store._numpy_cache_bytes, 36)
            self.assertIn(("test", "second", "1", 2), store._numpy_cache)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy optional extra is not installed")
    def test_close_releases_numpy_cache_memory(self):
        space = EmbeddingSpace("test", "close-cache", "1", 2)
        store = SQLiteVectorStore(numpy_cache_max_bytes=4096)
        store.upsert_vectors([VectorRecord("doc", "chunk", space, (1, 0))])
        store.search_vectors((1, 0), space=space)
        self.assertGreater(store._numpy_cache_bytes, 0)
        store.close()
        self.assertEqual(store._numpy_cache_bytes, 0)

    def test_numpy_cache_budget_must_be_non_negative_integer(self):
        for value in (-1, 1.5, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                SQLiteVectorStore(numpy_cache_max_bytes=value)


    def test_batch_search_matches_repeated_dependency_free_search(self):
        space = EmbeddingSpace("test", "batch-model", "1", 3)
        records = [
            VectorRecord("doc-a", "zeta", space, (1, 0, 0), text="zeta"),
            VectorRecord("doc-a", "alpha", space, (1, 0, 0), text="alpha"),
            VectorRecord("doc-b", "beta", space, (0, 1, 0), text="beta"),
            VectorRecord("doc-c", "gamma", space, (0.7, 0.7, 0), text="gamma"),
        ]
        with SQLiteVectorStore() as store:
            store.upsert_vectors(records)
            queries = [(1, 0, 0), (0, 1, 0), (1, 1, 0), (0.2, 0.8, 0)]
            actual = store.search_vectors_batch(queries, space=space, limit=3)
            expected = [
                store.search_vectors(query, space=space, limit=3)
                for query in queries
            ]
        self.assertEqual(len(actual), len(expected))
        for actual_row, expected_row in zip(actual, expected):
            self.assertEqual(
                [item.chunk_id for item in actual_row],
                [item.chunk_id for item in expected_row],
            )
            for left, right in zip(actual_row, expected_row):
                self.assertAlmostEqual(left.score, right.score, places=12)
                self.assertEqual(left.text, right.text)
                self.assertEqual(left.metadata, right.metadata)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy optional extra is not installed")
    def test_numpy_batch_search_matches_single_search_across_query_blocks(self):
        space = EmbeddingSpace("test", "batch-cache-model", "1", 3)
        records = [
            VectorRecord("doc", f"chunk-{index:03d}", space, vector)
            for index, vector in enumerate((
                (1, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1),
                (0.7, 0.7, 0), (0.6, 0, 0.8),
            ))
        ]
        queries = [
            (1.0, float(index % 3) / 3.0, float((index + 1) % 4) / 4.0)
            for index in range(70)
        ]
        with SQLiteVectorStore(numpy_cache_max_bytes=4096) as store:
            store.upsert_vectors(records)
            actual = store.search_vectors_batch(queries, space=space, limit=4)
            expected = [
                store.search_vectors(query, space=space, limit=4)
                for query in queries
            ]
            self.assertEqual(len(actual), 70)
            for actual_row, expected_row in zip(actual, expected):
                self.assertEqual(
                    [item.chunk_id for item in actual_row],
                    [item.chunk_id for item in expected_row],
                )
                for left, right in zip(actual_row, expected_row):
                    self.assertAlmostEqual(left.score, right.score, places=12)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy optional extra is not installed")
    def test_numpy_batch_search_preserves_exact_duplicate_tie_order(self):
        space = EmbeddingSpace("test", "batch-ties", "1", 2)
        with SQLiteVectorStore(numpy_cache_max_bytes=4096) as store:
            store.upsert_vectors([
                VectorRecord("doc", chunk_id, space, (1, 0))
                for chunk_id in ("zeta", "alpha", "gamma", "beta")
            ])
            result = store.search_vectors_batch(
                [(1, 0), (0.5, 0.5)], space=space, limit=3
            )
            self.assertEqual(
                [item.chunk_id for item in result[0]], ["alpha", "beta", "gamma"]
            )

    def test_batch_search_empty_input_and_invalid_arguments(self):
        space = EmbeddingSpace("test", "batch-validation", "1", 3)
        with SQLiteVectorStore() as store:
            self.assertEqual(store.search_vectors_batch([], space=space), [])
            with self.assertRaises(ValueError):
                store.search_vectors_batch([(1, 0, 0)], space=space, limit=0)
            with self.assertRaises(ValueError):
                store.search_vectors_batch([(0, 0, 0)], space=space)
            with self.assertRaises(ValueError):
                store.search_vectors_batch([(1, 0)], space=space)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy optional extra is not installed")
    def test_batch_search_detects_external_connection_commits(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "batch-shared-vectors.db"
            space = EmbeddingSpace("test", "batch-external", "1", 2)
            with SQLiteVectorStore(path, numpy_cache_max_bytes=4096) as reader:
                with SQLiteVectorStore(path) as writer:
                    writer.upsert_vectors([
                        VectorRecord("doc-a", "a", space, (1, 0))
                    ])
                self.assertEqual(
                    [item.chunk_id for item in reader.search_vectors_batch(
                        [(1, 0)], space=space
                    )[0]],
                    ["a"],
                )
                with SQLiteVectorStore(path) as writer:
                    writer.upsert_vectors([
                        VectorRecord("doc-b", "b", space, (0, 1))
                    ])
                actual = reader.search_vectors_batch(
                    [(0, 1), (1, 0)], space=space, limit=2
                )
                expected = [
                    reader.search_vectors(query, space=space, limit=2)
                    for query in ((0, 1), (1, 0))
                ]
                self.assertEqual(
                    [[item.chunk_id for item in row] for row in actual],
                    [[item.chunk_id for item in row] for row in expected],
                )

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy optional extra is not installed")
    def test_batch_search_falls_back_when_numpy_cache_budget_is_too_small(self):
        space = EmbeddingSpace("test", "batch-small-cache", "1", 3)
        with SQLiteVectorStore(numpy_cache_max_bytes=1) as store:
            store.upsert_vectors([
                VectorRecord("doc", "a", space, (1, 0, 0)),
                VectorRecord("doc", "b", space, (0, 1, 0)),
            ])
            actual = store.search_vectors_batch(
                [(1, 0, 0), (0, 1, 0)], space=space, limit=2
            )
            self.assertEqual(
                [[item.chunk_id for item in row] for row in actual],
                [["a", "b"], ["b", "a"]],
            )
            self.assertEqual(store._numpy_cache_bytes, 0)

    def test_batch_search_hydrates_more_than_sqlite_parameter_limit(self):
        space = EmbeddingSpace("test", "batch-large-hydration", "1", 2)
        records = [
            VectorRecord("doc", f"chunk-{index:04d}", space, (1, 0))
            for index in range(905)
        ]
        with SQLiteVectorStore(numpy_cache_max_bytes=0) as store:
            store.upsert_vectors(records)
            actual = store.search_vectors_batch(
                [(1, 0), (0.5, 0.5)], space=space, limit=905
            )
        self.assertEqual([len(row) for row in actual], [905, 905])
        self.assertEqual(
            [item.chunk_id for item in actual[0]],
            [f"chunk-{index:04d}" for index in range(905)],
        )

    def test_batch_search_python_fallback_keeps_metadata_in_one_wal_snapshot(self):
        self._assert_batch_snapshot_survives_external_commit(numpy_enabled=False)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy optional extra is not installed")
    def test_batch_search_numpy_path_keeps_metadata_in_one_wal_snapshot(self):
        self._assert_batch_snapshot_survives_external_commit(numpy_enabled=True)

    def _assert_batch_snapshot_survives_external_commit(self, *, numpy_enabled):
        import sqlite3

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "batch-snapshot.db"
            with sqlite3.connect(path) as connection:
                connection.execute("PRAGMA journal_mode=WAL")
            space = EmbeddingSpace("test", f"batch-snapshot-{numpy_enabled}", "1", 2)
            budget = 4096 if numpy_enabled else 0
            with SQLiteVectorStore(path, numpy_cache_max_bytes=budget) as reader:
                with SQLiteVectorStore(path) as writer:
                    writer.upsert_vectors([VectorRecord(
                        "doc", "stable-chunk", space, (1, 0),
                        metadata={"revision": "old"}, text="old payload",
                    )])

                committed = []

                def commit_between_rank_and_hydration(statement):
                    normalized = statement.lstrip().upper()
                    is_hydration = (
                        normalized.startswith("SELECT DOCUMENT_ID, CHUNK_ID, METADATA_JSON, TEXT")
                        if numpy_enabled
                        else normalized.startswith("SELECT DOCUMENT_ID, CHUNK_ID, VECTOR_JSON, METADATA_JSON, TEXT")
                    )
                    if is_hydration and not committed:
                        with SQLiteVectorStore(path) as writer:
                            writer.upsert_vectors([VectorRecord(
                                "doc", "stable-chunk", space, (0, 1),
                                metadata={"revision": "new"}, text="new payload",
                            )])
                        committed.append(True)

                reader._connection.set_trace_callback(commit_between_rank_and_hydration)
                try:
                    results = reader.search_vectors_batch(
                        [(1, 0), (0, 1)], space=space, limit=1
                    )
                finally:
                    reader._connection.set_trace_callback(None)

                self.assertEqual(committed, [True])
                self.assertEqual(
                    [[item.text for item in row] for row in results],
                    [["old payload"], ["old payload"]],
                )
                self.assertEqual(
                    [[item.metadata["revision"] for item in row] for row in results],
                    [["old"], ["old"]],
                )

                # The next call must observe the external commit and its new vector.
                refreshed = reader.search_vectors_batch(
                    [(0, 1)], space=space, limit=1
                )
                self.assertEqual(refreshed[0][0].text, "new payload")
                self.assertEqual(refreshed[0][0].metadata["revision"], "new")

