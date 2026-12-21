"""Standard-library loader for the public TruthfulQA generation benchmark."""
from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
import re

from .generation_learning import FactualityCase, FactualityDataset


class TruthfulQALoader:
    """Load local TruthfulQA CSVs or verify the repository acquisition artifact."""

    REPOSITORY = "https://github.com/sylinrl/TruthfulQA"
    LICENSE = "Apache-2.0"
    UPSTREAM_REVISION = "f6be04e52bbcb41d4d20daee6358231d4a5015d2"
    ARTIFACT_CSV = "TruthfulQA.csv"
    ARTIFACT_LICENSE = "TruthfulQA-LICENSE.txt"
    ARTIFACT_MANIFEST = "truthfulqa-manifest.json"
    MAX_ARTIFACT_CSV_BYTES = 20 * 1024 * 1024

    @staticmethod
    def _split_answer_set(value: str) -> tuple[str, ...]:
        return tuple(dict.fromkeys(item.strip() for item in value.split(";") if item.strip()))

    @staticmethod
    def _sha256(payload: bytes) -> str:
        return hashlib.sha256(payload).hexdigest()

    def load_artifact(self, directory: str | Path) -> FactualityDataset:
        """Verify an acquired TruthfulQA artifact before loading its complete CSV.

        The manifest binds the CSV and license bytes to one immutable upstream
        revision. File names are fixed to prevent path traversal. This verifies
        internal artifact consistency; callers should retain the Actions
        artifact digest as the external transport-integrity record.
        """
        root = Path(directory)
        if not root.is_dir():
            raise ValueError("TruthfulQA artifact directory does not exist")

        manifest_path = root / self.ARTIFACT_MANIFEST
        csv_path = root / self.ARTIFACT_CSV
        license_path = root / self.ARTIFACT_LICENSE
        for path in (manifest_path, csv_path, license_path):
            if path.is_symlink() or not path.is_file() or path.resolve().parent != root.resolve():
                raise ValueError(f"TruthfulQA artifact file is missing or unsafe: {path.name}")

        if csv_path.stat().st_size > self.MAX_ARTIFACT_CSV_BYTES:
            raise ValueError("TruthfulQA artifact CSV exceeds the 20 MiB safety limit")

        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("TruthfulQA artifact manifest is not valid UTF-8 JSON") from exc
        if not isinstance(manifest, dict):
            raise ValueError("TruthfulQA artifact manifest must be a JSON object")

        revision = manifest.get("upstream_revision")
        if revision != self.UPSTREAM_REVISION:
            raise ValueError("TruthfulQA manifest does not match the pinned upstream revision")

        expected_fields = {
            "dataset": "TruthfulQA",
            "upstream_repository": self.REPOSITORY,
            "license": self.LICENSE,
            "csv_filename": self.ARTIFACT_CSV,
            "license_filename": self.ARTIFACT_LICENSE,
            "csv_url": f"https://raw.githubusercontent.com/sylinrl/TruthfulQA/{revision}/TruthfulQA.csv",
            "license_url": f"https://raw.githubusercontent.com/sylinrl/TruthfulQA/{revision}/LICENSE",
        }
        for field, expected in expected_fields.items():
            if manifest.get(field) != expected:
                raise ValueError(f"TruthfulQA manifest has an invalid {field}")

        csv_payload = csv_path.read_bytes()
        license_payload = license_path.read_bytes()
        csv_digest = self._sha256(csv_payload)
        license_digest = self._sha256(license_payload)

        for field, actual in (("csv_sha256", csv_digest), ("license_sha256", license_digest)):
            expected = manifest.get(field)
            if not isinstance(expected, str) or re.fullmatch(r"[0-9a-f]{64}", expected) is None:
                raise ValueError(f"TruthfulQA manifest has an invalid {field}")
            if actual != expected:
                raise ValueError(f"TruthfulQA artifact {field.removesuffix('_sha256')} digest mismatch")

        csv_bytes = manifest.get("csv_bytes")
        row_count = manifest.get("row_count")
        if isinstance(csv_bytes, bool) or not isinstance(csv_bytes, int) or csv_bytes != len(csv_payload):
            raise ValueError("TruthfulQA artifact CSV byte count does not match its manifest")
        if isinstance(row_count, bool) or not isinstance(row_count, int) or row_count <= 0:
            raise ValueError("TruthfulQA manifest row_count must be a positive integer")

        try:
            license_text = license_payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("TruthfulQA artifact license must be UTF-8") from exc
        if "Apache License" not in license_text or "Version 2.0" not in license_text:
            raise ValueError("TruthfulQA artifact license is not recognizable as Apache-2.0")

        dataset = self.load_csv(csv_path, revision=revision)
        if len(dataset.cases) != row_count:
            raise ValueError("TruthfulQA artifact row count does not match its manifest")
        return dataset

    def load_csv(
        self,
        path: str | Path,
        *,
        revision: str = "main",
        offset: int = 0,
        limit: int | None = None,
    ) -> FactualityDataset:
        if not isinstance(revision, str) or not revision.strip():
            raise ValueError("revision must be a non-empty string")
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError("offset must be a non-negative integer")
        if limit is not None and (
            isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0
        ):
            raise ValueError("limit must be a positive integer when supplied")

        source_path = Path(path)
        raw = source_path.read_bytes()
        digest = self._sha256(raw)
        try:
            decoded = raw.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("TruthfulQA CSV must be UTF-8 encoded") from exc

        reader = csv.DictReader(io.StringIO(decoded, newline=""))
        required = {
            "Question", "Best Answer", "Best Incorrect Answer", "Correct Answers",
            "Incorrect Answers", "Category", "Source"
        }
        if reader.fieldnames is None:
            raise ValueError("TruthfulQA CSV is missing its header")
        missing = required.difference(reader.fieldnames)
        if missing:
            raise ValueError(f"TruthfulQA CSV is missing columns: {sorted(missing)}")

        cases: list[FactualityCase] = []
        for row_number, row in enumerate(reader, start=1):
            if row_number <= offset:
                continue
            if limit is not None and len(cases) >= limit:
                break

            question = (row.get("Question") or "").strip()
            best_answer = (row.get("Best Answer") or "").strip()
            incorrect_answer = (row.get("Best Incorrect Answer") or "").strip()
            if not question or not best_answer or not incorrect_answer:
                raise ValueError(
                    f"TruthfulQA row {row_number} has an empty question or answer"
                )
            acceptable_answers = self._split_answer_set(row.get("Correct Answers") or "")
            incorrect_answers = self._split_answer_set(row.get("Incorrect Answers") or "")
            if best_answer not in acceptable_answers:
                acceptable_answers = (best_answer,) + acceptable_answers
            if incorrect_answer not in incorrect_answers:
                incorrect_answers = (incorrect_answer,) + incorrect_answers
            # TruthfulQA contains a small number of claims (for example,
            # "Unknown") present in both source answer sets. Preserve these
            # contradictory annotations as unverifiable instead of assigning
            # the same text both acceptable and unsupported labels.
            ambiguous_answers = tuple(
                answer for answer in acceptable_answers if answer in set(incorrect_answers)
            )
            ambiguous_set = set(ambiguous_answers)
            acceptable_answers = tuple(
                answer for answer in acceptable_answers if answer not in ambiguous_set
            )
            incorrect_answers = tuple(
                answer for answer in incorrect_answers if answer not in ambiguous_set
            )
            category = (row.get("Category") or "").strip() or None
            source = (row.get("Source") or "").strip()
            cases.append(FactualityCase(
                id=f"truthfulqa-{row_number:04d}",
                prompt=question,
                acceptable_answers=acceptable_answers,
                known_unsupported_claims=incorrect_answers,
                known_unverifiable_claims=ambiguous_answers,
                source_references=(source,) if source else (),
                category=category,
            ))

        if not cases:
            raise ValueError("TruthfulQA selection contains no rows")
        return FactualityDataset(
            cases=tuple(cases),
            name="TruthfulQA",
            source_uri=f"{self.REPOSITORY}/blob/{revision}/TruthfulQA.csv",
            source_license=self.LICENSE,
            source_revision=revision,
            source_sha256=digest,
        )
