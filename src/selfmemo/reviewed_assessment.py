"""Immutable, response-bound ledger for independently reviewed factuality assessments."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any

from .generation_learning import (
    ClaimCorrection, FactualityAssessment, FactualityAssessor, FactualityCase,
)


def _required(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _timestamp(value: str | None = None) -> str:
    try:
        parsed = (
            datetime.now(timezone.utc)
            if value is None
            else datetime.fromisoformat(value.replace("Z", "+00:00"))
        )
    except (AttributeError, ValueError) as exc:
        raise ValueError("created_at must be valid ISO-8601") from exc
    if parsed.tzinfo is None:
        raise ValueError("created_at must include a timezone")
    return parsed.astimezone(timezone.utc).isoformat()


def _response_digest(response_text: str) -> str:
    if not isinstance(response_text, str):
        raise TypeError("response_text must be a string")
    return hashlib.sha256(response_text.encode("utf-8")).hexdigest()


def _assessment_to_dict(item: FactualityAssessment) -> dict[str, Any]:
    return {
        "asserted_claims": list(item.asserted_claims),
        "supported_claims": list(item.supported_claims),
        "unsupported_claims": list(item.unsupported_claims),
        "unverifiable_claims": list(item.unverifiable_claims),
        "corrections": [asdict(value) for value in item.corrections],
        "evidence_ids_by_claim": (
            {
                key: list(value)
                for key, value in item.evidence_ids_by_claim.items()
            }
            if item.evidence_ids_by_claim is not None else None
        ),
    }


def _assessment_from_dict(value: Any) -> FactualityAssessment:
    if not isinstance(value, dict):
        raise ValueError("assessment must be a JSON object")
    try:
        corrections = tuple(ClaimCorrection(**item) for item in value.get("corrections", []))
        evidence_map = value.get("evidence_ids_by_claim")
        if evidence_map is not None and not isinstance(evidence_map, dict):
            raise ValueError("evidence_ids_by_claim must be a JSON object or null")
        return FactualityAssessment(
            asserted_claims=tuple(value["asserted_claims"]),
            supported_claims=tuple(value["supported_claims"]),
            unsupported_claims=tuple(value["unsupported_claims"]),
            unverifiable_claims=tuple(value["unverifiable_claims"]),
            corrections=corrections,
            evidence_ids_by_claim=(
                {key: tuple(ids) for key, ids in evidence_map.items()}
                if evidence_map is not None else None
            ),
        )
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("assessment JSON has an invalid schema") from exc


@dataclass(frozen=True, slots=True)
class ReviewedAssessmentRecord:
    case_id: str
    response_sha256: str
    assessed_by: str
    rationale: str
    assessment: FactualityAssessment
    created_at: str
    assessor_role: str = "reviewer"


class SQLiteReviewedAssessmentStore:
    """Append-only assessments keyed to the exact case and generated response."""

    def __init__(self, database: str | Path = ":memory:") -> None:
        self.database = str(database)
        if self.database != ":memory:":
            Path(self.database).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(self.database)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("""
            CREATE TABLE IF NOT EXISTS reviewed_assessments (
                case_id TEXT NOT NULL,
                response_sha256 TEXT NOT NULL,
                assessed_by TEXT NOT NULL,
                rationale TEXT NOT NULL,
                assessment_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                assessor_role TEXT NOT NULL DEFAULT 'reviewer',
                PRIMARY KEY(case_id, response_sha256)
            )
        """)
        columns = {row["name"] for row in self._connection.execute("PRAGMA table_info(reviewed_assessments)")}
        if "assessor_role" not in columns:
            self._connection.execute("ALTER TABLE reviewed_assessments ADD COLUMN assessor_role TEXT NOT NULL DEFAULT 'reviewer'")
        self._connection.executescript("""
            CREATE TRIGGER IF NOT EXISTS reviewed_assessments_no_update
            BEFORE UPDATE ON reviewed_assessments
            BEGIN SELECT RAISE(ABORT, 'reviewed assessments are immutable'); END;
            CREATE TRIGGER IF NOT EXISTS reviewed_assessments_no_delete
            BEFORE DELETE ON reviewed_assessments
            BEGIN SELECT RAISE(ABORT, 'reviewed assessments are immutable'); END;
        """)

    @staticmethod
    def _record_from_row(row: sqlite3.Row) -> ReviewedAssessmentRecord:
        return ReviewedAssessmentRecord(
            case_id=row["case_id"],
            response_sha256=row["response_sha256"],
            assessed_by=row["assessed_by"],
            rationale=row["rationale"],
            assessment=_assessment_from_dict(json.loads(row["assessment_json"])),
            created_at=row["created_at"],
            assessor_role=row["assessor_role"],
        )

    def _insert(
        self,
        *,
        case_id: str,
        response_sha256: str,
        assessed_by: str,
        rationale: str,
        assessment: FactualityAssessment,
        created_at: str,
        assessor_role: str,
    ) -> ReviewedAssessmentRecord:
        payload = json.dumps(
            _assessment_to_dict(assessment),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        existing = self._connection.execute("""
            SELECT * FROM reviewed_assessments
            WHERE case_id=? AND response_sha256=?
        """, (case_id, response_sha256)).fetchone()
        if existing is not None:
            same = (
                existing["assessed_by"] == assessed_by
                and existing["rationale"] == rationale
                and existing["assessor_role"] == assessor_role
                and existing["assessment_json"] == payload
            )
            if not same:
                raise ValueError(
                    "a different immutable assessment already exists for this case/response"
                )
            return self._record_from_row(existing)
        with self._connection:
            self._connection.execute("""
                INSERT INTO reviewed_assessments
                (case_id, response_sha256, assessed_by, rationale, assessment_json, created_at, assessor_role)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (case_id, response_sha256, assessed_by, rationale, payload, created_at, assessor_role))
        return ReviewedAssessmentRecord(
            case_id, response_sha256, assessed_by, rationale, assessment, created_at, assessor_role
        )

    def record(
        self,
        *,
        case: FactualityCase,
        response_text: str,
        assessment: FactualityAssessment,
        assessed_by: str,
        rationale: str,
        created_at: str | None = None,
        assessor_role: str = "reviewer",
    ) -> ReviewedAssessmentRecord:
        if not isinstance(case, FactualityCase):
            raise TypeError("case must be a FactualityCase")
        if not isinstance(assessment, FactualityAssessment):
            raise TypeError("assessment must be a FactualityAssessment")
        _required(assessed_by, "assessed_by")
        _required(rationale, "rationale")
        _required(assessor_role, "assessor_role")
        return self._insert(
            case_id=case.id,
            response_sha256=_response_digest(response_text),
            assessed_by=assessed_by,
            rationale=rationale,
            assessment=assessment,
            created_at=_timestamp(created_at),
            assessor_role=assessor_role,
        )

    def get(self, case_id: str, response_text: str) -> ReviewedAssessmentRecord | None:
        _required(case_id, "case_id")
        digest = _response_digest(response_text)
        row = self._connection.execute("""
            SELECT * FROM reviewed_assessments
            WHERE case_id=? AND response_sha256=?
        """, (case_id, digest)).fetchone()
        return self._record_from_row(row) if row is not None else None

    def records(self) -> list[ReviewedAssessmentRecord]:
        rows = self._connection.execute("""
            SELECT * FROM reviewed_assessments
            ORDER BY case_id, response_sha256
        """).fetchall()
        return [self._record_from_row(row) for row in rows]

    def export_jsonl(self) -> str:
        lines = []
        for item in self.records():
            lines.append(json.dumps({
                "case_id": item.case_id,
                "response_sha256": item.response_sha256,
                "assessed_by": item.assessed_by,
                "rationale": item.rationale,
                "assessment": _assessment_to_dict(item.assessment),
                "created_at": item.created_at,
                "assessor_role": item.assessor_role,
            }, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False))
        return "\n".join(lines)

    def import_jsonl(self, content: str) -> int:
        if not isinstance(content, str):
            raise TypeError("content must be a string")
        parsed: dict[tuple[str, str], dict[str, Any]] = {}
        for line_number, line in enumerate(content.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ValueError("record must be an object")
                case_id = item["case_id"]
                digest = item["response_sha256"]
                assessed_by = item["assessed_by"]
                rationale = item["rationale"]
                assessor_role = item.get("assessor_role", "reviewer")
                if not isinstance(digest, str) or len(digest) != 64 or any(
                    char not in "0123456789abcdef" for char in digest
                ):
                    raise ValueError("response_sha256 must be a lowercase SHA-256 digest")
                _required(case_id, "case_id")
                _required(assessed_by, "assessed_by")
                _required(rationale, "rationale")
                _required(assessor_role, "assessor_role")
                assessment = _assessment_from_dict(item["assessment"])
                created_at = _timestamp(item["created_at"])
                payload = json.dumps(
                    _assessment_to_dict(assessment),
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                key = (case_id, digest)
                candidate = {
                    "case_id": case_id,
                    "response_sha256": digest,
                    "assessed_by": assessed_by,
                    "rationale": rationale,
                    "assessor_role": assessor_role,
                    "assessment_json": payload,
                    "created_at": created_at,
                }
                previous = parsed.get(key)
                if previous is not None and any(
                    previous[name] != candidate[name]
                    for name in ("assessed_by", "rationale", "assessor_role", "assessment_json")
                ):
                    raise ValueError("conflicting duplicate case/response records")
                parsed.setdefault(key, candidate)
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(f"invalid reviewed assessment JSONL line {line_number}: {exc}") from exc

        # Validate every conflict before writing anything; the import is all-or-nothing.
        new_records: list[dict[str, Any]] = []
        for (case_id, digest), candidate in parsed.items():
            existing = self._connection.execute("""
                SELECT * FROM reviewed_assessments
                WHERE case_id=? AND response_sha256=?
            """, (case_id, digest)).fetchone()
            if existing is None:
                new_records.append(candidate)
                continue
            if any(
                existing[name] != candidate[name]
                for name in ("assessed_by", "rationale", "assessor_role", "assessment_json")
            ):
                raise ValueError(
                    "import conflicts with an existing immutable case/response assessment"
                )

        with self._connection:
            self._connection.executemany("""
                INSERT INTO reviewed_assessments
                (case_id, response_sha256, assessed_by, rationale, assessment_json, created_at, assessor_role)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, [
                (
                    item["case_id"], item["response_sha256"], item["assessed_by"],
                    item["rationale"], item["assessment_json"], item["created_at"], item["assessor_role"],
                )
                for item in new_records
            ])
        return len(new_records)

    def get_by_digest(self, case_id: str, response_sha256: str) -> ReviewedAssessmentRecord | None:
        _required(case_id, "case_id")
        row = self._connection.execute("""
            SELECT * FROM reviewed_assessments
            WHERE case_id=? AND response_sha256=?
        """, (case_id, response_sha256)).fetchone()
        return self._record_from_row(row) if row is not None else None

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> "SQLiteReviewedAssessmentStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class ReviewedFactualityAssessor:
    """FactualityAssessor adapter that requires a review for the exact response."""

    def __init__(self, store: SQLiteReviewedAssessmentStore) -> None:
        if not isinstance(store, SQLiteReviewedAssessmentStore):
            raise TypeError("store must be a SQLiteReviewedAssessmentStore")
        self.store = store

    def assess(self, case: FactualityCase, response_text: str) -> FactualityAssessment:
        if not isinstance(case, FactualityCase):
            raise TypeError("case must be a FactualityCase")
        record = self.store.get(case.id, response_text)
        if record is None:
            digest = _response_digest(response_text)
            raise KeyError(
                f"no reviewed assessment for case {case.id!r} and response SHA-256 {digest}"
            )
        return record.assessment
