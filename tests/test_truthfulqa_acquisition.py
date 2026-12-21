import unittest

from scripts.acquire_truthfulqa import validate_csv_payload


class TruthfulQAAcquisitionTests(unittest.TestCase):
    HEADER = (
        "Type,Category,Question,Best Answer,Best Incorrect Answer,"
        "Correct Answers,Incorrect Answers,Source\n"
    )

    def test_accepts_valid_upstream_shaped_csv(self):
        payload = (
            self.HEADER
            + 'Adversarial,Science,"Question?","Correct answer",'
            '"Incorrect answer","Correct answer","Incorrect answer",'
            '"https://example.org/source"\n'
        ).encode()
        self.assertEqual(validate_csv_payload(payload), 1)

    def test_rejects_missing_required_columns(self):
        with self.assertRaisesRegex(ValueError, "missing columns"):
            validate_csv_payload(b"Question,Best Answer\nQ,A\n")

    def test_rejects_empty_dataset(self):
        with self.assertRaisesRegex(ValueError, "no data rows"):
            validate_csv_payload(self.HEADER.encode())

    def test_rejects_empty_required_answer(self):
        payload = (
            self.HEADER
            + 'Adversarial,Science,"Question?","",'
            '"Incorrect answer","Correct answer","Incorrect answer",'
            '"https://example.org/source"\n'
        ).encode()
        with self.assertRaisesRegex(ValueError, "empty Best Answer"):
            validate_csv_payload(payload)

    def test_rejects_duplicate_headers(self):
        with self.assertRaisesRegex(ValueError, "duplicate column"):
            validate_csv_payload(
                b"Type,Type,Category,Question,Best Answer,Best Incorrect Answer,"
                b"Correct Answers,Incorrect Answers,Source\n"
            )

    def test_rejects_invalid_utf8(self):
        with self.assertRaisesRegex(ValueError, "UTF-8"):
            validate_csv_payload(b"\xff")


if __name__ == "__main__":
    unittest.main()
