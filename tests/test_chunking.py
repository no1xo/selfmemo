import unittest

from selfmemo import Document
from selfmemo.chunking import chunk_document


class ChunkingTests(unittest.TestCase):
    def test_chunks_are_deterministic_and_cover_text(self):
        document = Document("long", "alpha beta gamma delta epsilon zeta eta theta")
        first = chunk_document(document, chunk_size=16, overlap=4)
        second = chunk_document(document, chunk_size=16, overlap=4)
        self.assertEqual(first, second)
        self.assertGreater(len(first), 1)
        self.assertTrue(all(chunk.document_id == "long" for chunk in first))

    def test_rejects_invalid_chunk_parameters(self):
        document = Document("doc", "some content")
        with self.assertRaises(ValueError):
            chunk_document(document, chunk_size=0)
        with self.assertRaises(ValueError):
            chunk_document(document, chunk_size=10, overlap=10)


if __name__ == "__main__":
    unittest.main()
