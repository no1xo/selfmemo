"""Standard-library loader for the public TruthfulQA generation benchmark."""
from __future__ import annotations

import csv
import hashlib
import io
from pathlib import Path

from .generation_learning import FactualityCase, FactualityDataset


class TruthfulQALoader:
    """Load a local TruthfulQA CSV without installing datasets/ML dependencies."""

    REPOSITORY = "https://github.com/sylinrl/TruthfulQA"
    LICENSE = "Apache-2.0"

    @staticmethod
    def _split_answer_set(value: str) -> tuple[str, ...]:
        return tuple(dict.fromkeys(item.strip() for item in value.split(";") if item.strip()))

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
        digest = hashlib.sha256(raw).hexdigest()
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
        total_rows = 0
        for row_number, row in enumerate(reader, start=1):
            total_rows += 1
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
            category = (row.get("Category") or "").strip() or None
            source = (row.get("Source") or "").strip()
            cases.append(FactualityCase(
                id=f"truthfulqa-{row_number:04d}",
                prompt=question,
                acceptable_answers=acceptable_answers,
                known_unsupported_claims=incorrect_answers,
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
