"""Provider-independent experience, feedback, and durable learning rules.

This layer learns reusable guidance from explicit corrections without training or
depending on any model implementation. Model/provider identifiers are provenance
only; they never participate in rule lookup.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3
from typing import Any
from uuid import uuid4


def _timestamp(value: str | None = None) -> str:
    parsed = datetime.now(timezone.utc) if value is None else datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("timestamps must include a timezone")
    return parsed.astimezone(timezone.utc).isoformat()


@dataclass(frozen=True, slots=True)
class LearningExperience:
    id: str
    task: str
    input_text: str
    output_text: str
    provider: str = "unknown"
    model: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=_timestamp)

    def __post_init__(self) -> None:
        for name in ("id", "task", "input_text", "output_text", "provider", "model"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        object.__setattr__(self, "metadata", dict(self.metadata))
        object.__setattr__(self, "created_at", _timestamp(self.created_at))


@dataclass(frozen=True, slots=True)
class LearningFeedback:
    id: str
    experience_id: str
    score: float
    correction: str | None = None
    notes: str = ""
    created_at: str = field(default_factory=_timestamp)

    def __post_init__(self) -> None:
        if not self.id.strip() or not self.experience_id.strip():
            raise ValueError("feedback and experience IDs must not be empty")
        if isinstance(self.score, bool) or not math.isfinite(self.score) or not -1.0 <= self.score <= 1.0:
            raise ValueError("score must be finite and between -1 and 1")
        if self.correction is not None and not self.correction.strip():
            raise ValueError("correction must be non-empty when supplied")
        object.__setattr__(self, "created_at", _timestamp(self.created_at))


@dataclass(frozen=True, slots=True)
class LearnedRule:
    id: str
    task: str
    guidance: str
    source_experience_id: str
    source_feedback_id: str
    confidence: float
    created_at: str


class SQLiteLearningStore:
    """Append-only experience/feedback ledger and durable, searchable learning rules."""

    def __init__(self, database: str | Path = ":memory:") -> None:
        self.database = str(database)
        if self.database != ":memory:":
            Path(self.database).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(self.database)
        self._connection.row_factory = sqlite3.Row
        self._initialize()

    def _initialize(self) -> None:
        with self._connection:
            self._connection.execute("""
                CREATE TABLE IF NOT EXISTS learning_experiences (
                    id TEXT PRIMARY KEY, task TEXT NOT NULL, input_text TEXT NOT NULL,
                    output_text TEXT NOT NULL, provider TEXT NOT NULL, model TEXT NOT NULL,
                    metadata_json TEXT NOT NULL, created_at TEXT NOT NULL
                )
            """)
            self._connection.execute("""
                CREATE TABLE IF NOT EXISTS learning_feedback (
                    id TEXT PRIMARY KEY, experience_id TEXT NOT NULL REFERENCES learning_experiences(id),
                    score REAL NOT NULL CHECK(score >= -1 AND score <= 1),
                    correction TEXT, notes TEXT NOT NULL, created_at TEXT NOT NULL
                )
            """)
            self._connection.execute("""
                CREATE TABLE IF NOT EXISTS learned_rules (
                    id TEXT PRIMARY KEY, task TEXT NOT NULL, guidance TEXT NOT NULL,
                    source_experience_id TEXT NOT NULL REFERENCES learning_experiences(id),
                    source_feedback_id TEXT NOT NULL UNIQUE REFERENCES learning_feedback(id),
                    confidence REAL NOT NULL CHECK(confidence >= 0 AND confidence <= 1),
                    created_at TEXT NOT NULL
                )
            """)
            self._connection.execute("""
                CREATE VIRTUAL TABLE IF NOT EXISTS learned_rules_fts
                USING fts5(rule_id UNINDEXED, task, guidance, tokenize='unicode61')
            """)

    def record_experience(self, item: LearningExperience) -> None:
        with self._connection:
            self._connection.execute("""
                INSERT INTO learning_experiences
                (id, task, input_text, output_text, provider, model, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (item.id, item.task, item.input_text, item.output_text, item.provider,
                  item.model, json.dumps(item.metadata, ensure_ascii=False), item.created_at))

    def get_experience(self, experience_id: str) -> LearningExperience | None:
        row = self._connection.execute(
            "SELECT * FROM learning_experiences WHERE id=?", (experience_id,)
        ).fetchone()
        if row is None:
            return None
        return LearningExperience(
            id=row["id"], task=row["task"], input_text=row["input_text"],
            output_text=row["output_text"], provider=row["provider"], model=row["model"],
            metadata=json.loads(row["metadata_json"]), created_at=row["created_at"],
        )

    def record_feedback(self, item: LearningFeedback) -> None:
        with self._connection:
            self._connection.execute("""
                INSERT INTO learning_feedback
                (id, experience_id, score, correction, notes, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (item.id, item.experience_id, item.score, item.correction, item.notes, item.created_at))

    def record_rule(self, rule: LearnedRule) -> None:
        with self._connection:
            self._connection.execute("""
                INSERT INTO learned_rules
                (id, task, guidance, source_experience_id, source_feedback_id, confidence, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (rule.id, rule.task, rule.guidance, rule.source_experience_id,
                  rule.source_feedback_id, rule.confidence, rule.created_at))
            self._connection.execute(
                "INSERT INTO learned_rules_fts(rule_id, task, guidance) VALUES (?, ?, ?)",
                (rule.id, rule.task, rule.guidance),
            )

    def search_rules(self, task: str, *, limit: int = 5) -> list[LearnedRule]:
        if limit <= 0:
            raise ValueError("limit must be positive")
        terms = [term for term in task.split() if term]
        if not terms:
            return []
        match = " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)
        rows = self._connection.execute("""
            SELECT r.* FROM learned_rules_fts f
            JOIN learned_rules r ON r.id=f.rule_id
            WHERE learned_rules_fts MATCH ?
            ORDER BY bm25(learned_rules_fts), r.confidence DESC, r.created_at DESC, r.id
            LIMIT ?
        """, (match, limit)).fetchall()
        return [LearnedRule(
            id=row["id"], task=row["task"], guidance=row["guidance"],
            source_experience_id=row["source_experience_id"],
            source_feedback_id=row["source_feedback_id"],
            confidence=row["confidence"], created_at=row["created_at"],
        ) for row in rows]

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> "SQLiteLearningStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class LearningEngine:
    """Turns explicit corrective feedback into provider-neutral reusable guidance."""

    def __init__(self, store: SQLiteLearningStore) -> None:
        self.store = store

    def observe(
        self, *, task: str, input_text: str, output_text: str,
        provider: str = "unknown", model: str = "unknown",
        metadata: dict[str, Any] | None = None, experience_id: str | None = None,
        now: str | None = None,
    ) -> LearningExperience:
        item = LearningExperience(
            id=experience_id or str(uuid4()), task=task, input_text=input_text,
            output_text=output_text, provider=provider, model=model,
            metadata=metadata or {}, created_at=_timestamp(now),
        )
        self.store.record_experience(item)
        return item

    def feedback(
        self, experience_id: str, *, score: float, correction: str | None = None,
        notes: str = "", feedback_id: str | None = None, now: str | None = None,
    ) -> LearningFeedback:
        experience = self.store.get_experience(experience_id)
        if experience is None:
            raise KeyError(f"unknown learning experience: {experience_id}")
        item = LearningFeedback(
            id=feedback_id or str(uuid4()), experience_id=experience_id,
            score=score, correction=correction, notes=notes, created_at=_timestamp(now),
        )
        self.store.record_feedback(item)
        # Ratings alone are evidence, not instructions. Only an explicit correction
        # can become reusable guidance; no model is called to infer a rule.
        if correction is not None:
            rule = LearnedRule(
                id=str(uuid4()), task=experience.task, guidance=correction,
                source_experience_id=experience.id, source_feedback_id=item.id,
                confidence=max(0.0, min(1.0, (score + 1.0) / 2.0)),
                created_at=item.created_at,
            )
            self.store.record_rule(rule)
        return item

    def recall(self, task: str, *, limit: int = 5) -> list[LearnedRule]:
        return self.store.search_rules(task, limit=limit)
