import tempfile
import unittest
from pathlib import Path

from examples.quickstart import run
from selfmemo import LearningEngine, SQLiteLearningStore


class QuickstartExampleTests(unittest.TestCase):
    def test_quickstart_persists_correction_across_store_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "learning.db"
            guidance = run(database)
            self.assertIn("malformed input", guidance)
            self.assertIn("boundary case", guidance)

            with SQLiteLearningStore(database) as store:
                rules = LearningEngine(store).recall("write reliable Python tests")
            self.assertEqual(len(rules), 1)
            self.assertEqual(rules[0].guidance, guidance)


if __name__ == "__main__":
    unittest.main()
