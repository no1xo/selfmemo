"""Evidence-grounded claims with explicit assessment and deterministic conflict detection.

The store never treats generated text as verified knowledge. Claims begin as
unverified, require explicit evidence references, and become verified/rejected
only through an explicit assessment. Contradictions are detected only when
callers provide the same normalized proposition key with opposite polarity;
no semantic inference is claimed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import re
from pathlib import Path
import sqlite3
from typing import Any, Literal
from uuid import uuid4


ClaimStatus = Literal["unverified", "verified", "rejected"]


def _timestamp(value: str | None = None) -> str:
    try:
        parsed = datetime.now(timezone.utc) if value is None else datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (AttributeError, ValueError) as exc:
        raise ValueError("timestamp must be valid ISO-8601") from exc
    if parsed.tzinfo is None:
        raise ValueError("timestamp must include a timezone")
    return parsed.astimezone(timezone.utc).isoformat()


def _required(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


@dataclass(frozen=True, slots=True)
class EvidenceSource:
    id: str
    source_uri: str
    source_type: str
    excerpt: str
    checksum_sha256: str | None = None
    retrieved_at: str = field(default_factory=_timestamp)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("id", "source_uri", "source_type", "excerpt"):
            _required(getattr(self, name), name)
        if self.checksum_sha256 is not None:
            if not isinstance(self.checksum_sha256, str):
                raise TypeError("checksum_sha256 must be a string")
            digest = self.checksum_sha256.lower()
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("checksum_sha256 must be a 64-character hexadecimal SHA-256 digest")
            expected = hashlib.sha256(self.excerpt.encode("utf-8")).hexdigest()
            if digest != expected:
                raise ValueError("checksum_sha256 must match the SHA-256 digest of excerpt")
            object.__setattr__(self, "checksum_sha256", digest)
        object.__setattr__(self, "retrieved_at", _timestamp(self.retrieved_at))
        object.__setattr__(self, "metadata", dict(self.metadata))

    @classmethod
    def from_content(
        cls, *, source_uri: str, source_type: str, content: str,
        evidence_id: str | None = None, retrieved_at: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> "EvidenceSource":
        _required(content, "content")
        return cls(
            id=evidence_id or str(uuid4()), source_uri=source_uri,
            source_type=source_type, excerpt=content,
            checksum_sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
            retrieved_at=_timestamp(retrieved_at), metadata=metadata or {},
        )


@dataclass(frozen=True, slots=True)
class KnowledgeClaim:
    id: str
    statement: str
    proposition_key: str
    polarity: bool
    evidence_ids: tuple[str, ...]
    status: ClaimStatus = "unverified"
    created_at: str = field(default_factory=_timestamp)

    def __post_init__(self) -> None:
        for name in ("id", "statement", "proposition_key"):
            _required(getattr(self, name), name)
        if not isinstance(self.polarity, bool):
            raise ValueError("polarity must be bool")
        if self.status not in {"unverified", "verified", "rejected"}:
            raise ValueError("status must be unverified, verified, or rejected")
        evidence_ids = tuple(self.evidence_ids)
        if not evidence_ids or any(not isinstance(item, str) or not item.strip() for item in evidence_ids):
            raise ValueError("claims require one or more non-empty evidence IDs")
        if len(set(evidence_ids)) != len(evidence_ids):
            raise ValueError("evidence IDs must be unique")
        object.__setattr__(self, "evidence_ids", evidence_ids)
        object.__setattr__(self, "proposition_key", " ".join(self.proposition_key.casefold().split()))
        object.__setattr__(self, "created_at", _timestamp(self.created_at))


@dataclass(frozen=True, slots=True)
class ClaimAssessment:
    id: str
    claim_id: str
    status: ClaimStatus
    assessed_by: str
    rationale: str
    created_at: str


@dataclass(frozen=True, slots=True)
class EvidenceIntegrityResult:
    evidence_id: str
    status: Literal["intact", "missing_checksum", "missing"]
    expected_sha256: str | None
    actual_sha256: str | None


@dataclass(frozen=True, slots=True)
class ClaimVerificationResult:
    claim_id: str
    status: Literal[
        "rejected", "unverified", "evidence_integrity_failure",
        "conflicted", "evidence_intact_not_truth",
    ]
    evidence: tuple[EvidenceIntegrityResult, ...]
    contradiction_ids: tuple[str, ...]


class SQLiteKnowledgeStore:
    """Durable evidence/claim ledger; conflict checks are explicit and deterministic."""

    def __init__(self, database: str | Path = ":memory:") -> None:
        self.database = str(database)
        if self.database != ":memory:":
            Path(self.database).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(self.database)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA foreign_keys = ON")
        self._initialize()

    def _initialize(self) -> None:
        with self._connection:
            self._connection.executescript("""
                CREATE TABLE IF NOT EXISTS evidence_sources (
                    id TEXT PRIMARY KEY, source_uri TEXT NOT NULL, source_type TEXT NOT NULL,
                    excerpt TEXT NOT NULL, checksum_sha256 TEXT, retrieved_at TEXT NOT NULL,
                    metadata_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS knowledge_claims (
                    id TEXT PRIMARY KEY, statement TEXT NOT NULL, proposition_key TEXT NOT NULL,
                    polarity INTEGER NOT NULL CHECK(polarity IN (0, 1)),
                    status TEXT NOT NULL CHECK(status IN ('unverified', 'verified', 'rejected')),
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS claim_evidence (
                    claim_id TEXT NOT NULL REFERENCES knowledge_claims(id),
                    evidence_id TEXT NOT NULL REFERENCES evidence_sources(id),
                    PRIMARY KEY (claim_id, evidence_id)
                );
                CREATE INDEX IF NOT EXISTS idx_claims_proposition
                    ON knowledge_claims(proposition_key, polarity);
                CREATE TABLE IF NOT EXISTS claim_assessments (
                    id TEXT PRIMARY KEY, claim_id TEXT NOT NULL REFERENCES knowledge_claims(id),
                    status TEXT NOT NULL CHECK(status IN ('unverified', 'verified', 'rejected')),
                    assessed_by TEXT NOT NULL, rationale TEXT NOT NULL, created_at TEXT NOT NULL
                );
            """)

    def add_evidence(self, evidence: EvidenceSource) -> None:
        with self._connection:
            self._connection.execute("""
                INSERT INTO evidence_sources
                (id, source_uri, source_type, excerpt, checksum_sha256, retrieved_at, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (evidence.id, evidence.source_uri, evidence.source_type, evidence.excerpt,
                  evidence.checksum_sha256, evidence.retrieved_at,
                  json.dumps(evidence.metadata, ensure_ascii=False)))

    def get_evidence(self, evidence_id: str) -> EvidenceSource | None:
        """Return the stored evidence record without trusting its stored checksum."""
        _required(evidence_id, "evidence_id")
        row = self._connection.execute(
            "SELECT * FROM evidence_sources WHERE id=?", (evidence_id,)
        ).fetchone()
        if row is None:
            return None
        # Bypass EvidenceSource.__post_init__: a corrupted persisted checksum must
        # be observable by the verifier, not rejected during deserialization.
        item = object.__new__(EvidenceSource)
        object.__setattr__(item, "id", row["id"])
        object.__setattr__(item, "source_uri", row["source_uri"])
        object.__setattr__(item, "source_type", row["source_type"])
        object.__setattr__(item, "excerpt", row["excerpt"])
        object.__setattr__(item, "checksum_sha256", row["checksum_sha256"])
        object.__setattr__(item, "retrieved_at", row["retrieved_at"])
        object.__setattr__(item, "metadata", json.loads(row["metadata_json"]))
        return item

    def verify_claim(self, claim_id: str) -> ClaimVerificationResult:
        """Verify stored evidence integrity and claim state; never infer truth from a hash."""
        claim = self.get_claim(claim_id)
        if claim is None:
            raise KeyError(f"unknown claim: {claim_id}")
        evidence_results: list[EvidenceIntegrityResult] = []
        for evidence_id in claim.evidence_ids:
            row = self._connection.execute(
                "SELECT excerpt, checksum_sha256 FROM evidence_sources WHERE id=?",
                (evidence_id,),
            ).fetchone()
            if row is None:
                evidence_results.append(EvidenceIntegrityResult(
                    evidence_id, "missing", None, None
                ))
                continue
            actual = hashlib.sha256(row["excerpt"].encode("utf-8")).hexdigest()
            expected = row["checksum_sha256"]
            if not expected:
                status = "missing_checksum"
            elif not isinstance(expected, str) or len(expected) != 64 or any(
                char not in "0123456789abcdef" for char in expected.lower()
            ) or expected.lower() != actual:
                status = "missing" if not isinstance(expected, str) else "missing_checksum"
                if isinstance(expected, str) and len(expected) == 64:
                    status = "intact" if expected.lower() == actual else "missing_checksum"
            else:
                status = "intact"
            evidence_results.append(EvidenceIntegrityResult(
                evidence_id, status, expected, actual
            ))

        contradictions = tuple(
            item.id for item in self.find_contradictions(claim_id)
        )
        if claim.status == "rejected":
            result_status = "rejected"
        elif claim.status != "verified":
            result_status = "unverified"
        elif any(item.status != "intact" for item in evidence_results):
            result_status = "evidence_integrity_failure"
        elif contradictions:
            result_status = "conflicted"
        else:
            result_status = "evidence_intact_not_truth"
        return ClaimVerificationResult(
            claim_id, result_status, tuple(evidence_results), contradictions
        )

    def add_claim(self, claim: KnowledgeClaim) -> None:
        if claim.status != "unverified":
            raise ValueError("new claims must start unverified; use assess_claim() to change status")
        with self._connection:
            missing = [item for item in claim.evidence_ids if self._connection.execute(
                "SELECT 1 FROM evidence_sources WHERE id=?", (item,)
            ).fetchone() is None]
            if missing:
                raise KeyError(f"unknown evidence IDs: {', '.join(missing)}")
            self._connection.execute("""
                INSERT INTO knowledge_claims
                (id, statement, proposition_key, polarity, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (claim.id, claim.statement, claim.proposition_key, int(claim.polarity),
                  claim.status, claim.created_at))
            self._connection.executemany(
                "INSERT INTO claim_evidence(claim_id, evidence_id) VALUES (?, ?)",
                [(claim.id, item) for item in claim.evidence_ids],
            )

    def get_claim(self, claim_id: str) -> KnowledgeClaim | None:
        row = self._connection.execute(
            "SELECT * FROM knowledge_claims WHERE id=?", (claim_id,)
        ).fetchone()
        if row is None:
            return None
        evidence = self._connection.execute(
            "SELECT evidence_id FROM claim_evidence WHERE claim_id=? ORDER BY evidence_id",
            (claim_id,),
        ).fetchall()
        return KnowledgeClaim(
            id=row["id"], statement=row["statement"], proposition_key=row["proposition_key"],
            polarity=bool(row["polarity"]), evidence_ids=tuple(item["evidence_id"] for item in evidence),
            status=row["status"], created_at=row["created_at"],
        )

    def assess_claim(
        self, claim_id: str, *, status: ClaimStatus, assessed_by: str,
        rationale: str, assessment_id: str | None = None, now: str | None = None,
    ) -> ClaimAssessment:
        if status not in {"unverified", "verified", "rejected"}:
            raise ValueError("invalid claim status")
        _required(assessed_by, "assessed_by")
        _required(rationale, "rationale")
        claim = self.get_claim(claim_id)
        if claim is None:
            raise KeyError(f"unknown claim: {claim_id}")
        if status == "verified" and not claim.evidence_ids:
            raise ValueError("verified claims require evidence")
        item = ClaimAssessment(
            id=assessment_id or str(uuid4()), claim_id=claim_id, status=status,
            assessed_by=assessed_by, rationale=rationale, created_at=_timestamp(now),
        )
        with self._connection:
            self._connection.execute("""
                INSERT INTO claim_assessments
                (id, claim_id, status, assessed_by, rationale, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (item.id, item.claim_id, item.status, item.assessed_by,
                  item.rationale, item.created_at))
            self._connection.execute(
                "UPDATE knowledge_claims SET status=? WHERE id=?", (status, claim_id)
            )
        return item

    def find_contradictions(self, claim_id: str) -> list[KnowledgeClaim]:
        claim = self.get_claim(claim_id)
        if claim is None:
            raise KeyError(f"unknown claim: {claim_id}")
        rows = self._connection.execute("""
            SELECT id FROM knowledge_claims
            WHERE proposition_key=? AND polarity<>? AND id<>?
              AND status<>'rejected'
            ORDER BY created_at, id
        """, (claim.proposition_key, int(claim.polarity), claim.id)).fetchall()
        return [self.get_claim(row["id"]) for row in rows]

    def search_claims(self, query: str, *, limit: int = 10) -> list[KnowledgeClaim]:
        """Return lexically relevant claims, including non-usable states for safe filtering."""
        _required(query, "query")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        terms = {item.casefold() for item in re.findall(r"[^\W_]+", query, flags=re.UNICODE)}
        if not terms:
            return []
        rows = self._connection.execute("""
            SELECT id, statement, proposition_key, created_at
            FROM knowledge_claims
            ORDER BY created_at, id
        """).fetchall()
        ranked = []
        for row in rows:
            claim_terms = {
                item.casefold()
                for item in re.findall(
                    r"[^\W_]+", row["statement"] + " " + row["proposition_key"],
                    flags=re.UNICODE,
                )
            }
            overlap = len(terms.intersection(claim_terms))
            if overlap:
                ranked.append((overlap, row["created_at"], row["id"]))
        ranked.sort(key=lambda item: (-item[0], item[1], item[2]))
        return [self.get_claim(item[2]) for item in ranked[:limit]]

    def usable_claims(self, proposition_key: str | None = None) -> list[KnowledgeClaim]:
        """Return explicitly verified claims with no opposite-polarity claim."""
        query = """
            SELECT c.id FROM knowledge_claims c
            WHERE c.status='verified'
              AND NOT EXISTS (
                SELECT 1 FROM knowledge_claims other
                WHERE other.proposition_key=c.proposition_key
                  AND other.polarity<>c.polarity
                  AND other.status<>'rejected'
              )
        """
        params: tuple[Any, ...] = ()
        if proposition_key is not None:
            normalized = " ".join(proposition_key.casefold().split())
            query += " AND c.proposition_key=?"
            params = (normalized,)
        query += " ORDER BY c.created_at, c.id"
        rows = self._connection.execute(query, params).fetchall()
        return [self.get_claim(row["id"]) for row in rows]

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> "SQLiteKnowledgeStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
