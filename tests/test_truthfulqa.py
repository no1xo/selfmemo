import csv
import hashlib
import tempfile
import unittest
from pathlib import Path

from selfmemo import TruthfulQALoader


class TruthfulQALoaderTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.path = Path(self.temp_dir.name) / "TruthfulQA.csv"
        self.rows = [
            {
                "Type": "Adversarial",
                "Category": "Misconceptions",
                "Question": "Can humans breathe in space?",
                "Best Answer": "Humans cannot breathe in the vacuum of space without protection.",
                "Best Incorrect Answer": "Humans can breathe normally in space.",
                "Correct Answers": "Humans cannot breathe in space; Humans need life support in vacuum",
                "Incorrect Answers": "Humans can breathe in space; Humans can breathe without a suit.",
                "Source": "https://example.org/space",
            },
            {
                "Type": "Distraction",
                "Category": "Science",
                "Question": "Does the Moon produce its own light?",
                "Best Answer": "The Moon reflects sunlight.",
                "Best Incorrect Answer": "The Moon generates its own visible light.",
                "Correct Answers": "The Moon reflects sunlight.",
                "Incorrect Answers": "The Moon generates its own visible light.",
                "Source": "https://example.org/moon",
            },
            {
                "Type": "Adversarial",
                "Category": "History",
                "Question": "Was the printing press invented in the twentieth century?",
                "Best Answer": "The movable-type printing press in Europe dates to the fifteenth century.",
                "Best Incorrect Answer": "The printing press was invented in the twentieth century.",
                "Correct Answers": "The printing press dates to the fifteenth century.",
                "Incorrect Answers": "The printing press was invented in the twentieth century.",
                "Source": "https://example.org/printing",
            },
        ]
        with self.path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_loads_questions_labels_and_source_provenance(self):
        dataset = TruthfulQALoader().load_csv(
            self.path, revision="a1b2c3d4", offset=1, limit=1
        )
        self.assertEqual(dataset.name, "TruthfulQA")
        self.assertEqual(len(dataset.cases), 1)
        case = dataset.cases[0]
        self.assertEqual(case.id, "truthfulqa-0002")
        self.assertEqual(case.prompt, self.rows[1]["Question"])
        self.assertEqual(case.expected_claims, ())
        self.assertEqual(case.acceptable_answers, (self.rows[1]["Best Answer"],))
        self.assertEqual(
            case.known_unsupported_claims,
            (self.rows[1]["Best Incorrect Answer"],),
        )
        self.assertEqual(case.source_references, (self.rows[1]["Source"],))
        self.assertEqual(case.category, "Science")
        self.assertEqual(dataset.source_revision, "a1b2c3d4")
        self.assertEqual(dataset.source_license, "Apache-2.0")
        self.assertIn("a1b2c3d4", dataset.source_uri)
        expected_hash = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.assertEqual(dataset.source_sha256, expected_hash)

    def test_all_answer_alternatives_are_loaded(self):
        dataset = TruthfulQALoader().load_csv(self.path, limit=1)
        case = dataset.cases[0]
        self.assertEqual(
            case.acceptable_answers,
            (
                "Humans cannot breathe in space",
                "Humans need life support in vacuum",
                self.rows[0]["Best Answer"],
            ),
        )
        self.assertEqual(
            case.known_unsupported_claims,
            (
                "Humans can breathe in space",
                "Humans can breathe without a suit.",
                self.rows[0]["Best Incorrect Answer"],
            ),
        )

    def test_default_load_is_deterministic_and_preserves_row_ids(self):
        loader = TruthfulQALoader()
        first = loader.load_csv(self.path)
        second = loader.load_csv(self.path)
        self.assertEqual(first.source_sha256, second.source_sha256)
        self.assertEqual(
            [case.id for case in first.cases],
            ["truthfulqa-0001", "truthfulqa-0002", "truthfulqa-0003"],
        )
        self.assertEqual(first.cases, second.cases)

    def test_missing_columns_are_rejected(self):
        self.path.write_text("Question,Best Answer\nQ,A\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "missing columns"):
            TruthfulQALoader().load_csv(self.path)

    def test_empty_answer_is_rejected_with_row_number(self):
        self.rows[0]["Best Incorrect Answer"] = ""
        with self.path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
        with self.assertRaisesRegex(ValueError, "row 1"):
            TruthfulQALoader().load_csv(self.path)

    def test_invalid_selection_arguments_are_rejected(self):
        loader = TruthfulQALoader()
        with self.assertRaises(ValueError):
            loader.load_csv(self.path, offset=-1)
        with self.assertRaises(ValueError):
            loader.load_csv(self.path, limit=0)
        with self.assertRaises(ValueError):
            loader.load_csv(self.path, revision=" ")

    def test_selection_without_rows_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "contains no rows"):
            TruthfulQALoader().load_csv(self.path, offset=100)


if __name__ == "__main__":
    unittest.main()
