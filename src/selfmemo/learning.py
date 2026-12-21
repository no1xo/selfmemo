"""Provider-independent experience, feedback, and durable learning rules.

This layer learns reusable guidance from explicit corrections without training or
depending on any model implementation. Model/provider identifiers are provenance
only; they never participate in rule lookup.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3
from typing import Any
from uuid import uuid4


def _timestamp(value: str | None = None) -> str:
    if value is not None and not isinstance(value, str):
        raise TypeError("timestamp must be a string")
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
        for name in ("id", "experience_id"):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise TypeError(f"{name} must be a string")
            if not value.strip():
                raise ValueError(f"{name} must be non-empty")
        if isinstance(self.score, bool) or not isinstance(self.score, (int, float)):
            raise TypeError("score must be numeric")
        if not -1.0 <= self.score <= 1.0 or not math.isfinite(self.score):
            raise ValueError("score must be finite and between -1 and 1")
        if self.correction is not None:
            if not isinstance(self.correction, str):
                raise TypeError("correction must be a string when supplied")
            if not self.correction.strip():
                raise ValueError("correction must be non-empty when supplied")
        if not isinstance(self.notes, str):
            raise TypeError("notes must be a string")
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


@dataclass(frozen=True, slots=True)
class LearningRuleEvent:
    event_id: str
    rule_id: str
    event_type: str
    previous_state: str | None
    new_state: str
    related_rule_id: str | None
    actor: str
    rationale: str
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

    @contextmanager
    def _write_transaction(self):
        """Serialize lifecycle read/validate/write transitions across connections."""
        self._connection.execute("BEGIN IMMEDIATE")
        try:
            yield
            self._connection.commit()
        except BaseException:
            self._connection.rollback()
            raise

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
            self._connection.execute("""
                CREATE TABLE IF NOT EXISTS learned_rule_state (
                    rule_id TEXT PRIMARY KEY REFERENCES learned_rules(id),
                    status TEXT NOT NULL CHECK(status IN ('active', 'superseded', 'retracted', 'conflicted')),
                    updated_at TEXT NOT NULL
                )
            """)
            self._connection.execute("""
                CREATE TABLE IF NOT EXISTS learned_rule_events (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL UNIQUE,
                    rule_id TEXT NOT NULL REFERENCES learned_rules(id),
                    event_type TEXT NOT NULL,
                    previous_state TEXT,
                    new_state TEXT NOT NULL CHECK(new_state IN ('active', 'superseded', 'retracted', 'conflicted')),
                    related_rule_id TEXT REFERENCES learned_rules(id),
                    actor TEXT NOT NULL,
                    rationale TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
            """)
            self._connection.execute("""
                CREATE TABLE IF NOT EXISTS learned_rule_conflicts (
                    conflict_id TEXT PRIMARY KEY,
                    rule_a TEXT NOT NULL REFERENCES learned_rules(id),
                    rule_b TEXT NOT NULL REFERENCES learned_rules(id),
                    status TEXT NOT NULL CHECK(status IN ('open', 'resolved')),
                    actor TEXT NOT NULL,
                    rationale TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    resolved_at TEXT,
                    resolution TEXT
                )
            """)
            self._connection.executescript("""
                CREATE TRIGGER IF NOT EXISTS learned_rule_events_no_update
                BEFORE UPDATE ON learned_rule_events
                BEGIN SELECT RAISE(ABORT, 'learning rule events are immutable'); END;
                CREATE TRIGGER IF NOT EXISTS learned_rule_events_no_delete
                BEFORE DELETE ON learned_rule_events
                BEGIN SELECT RAISE(ABORT, 'learning rule events are immutable'); END;
            """)
            self._connection.execute("""
                INSERT OR IGNORE INTO learned_rule_state(rule_id, status, updated_at)
                SELECT id, 'active', created_at FROM learned_rules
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

    def _insert_feedback(self, item: LearningFeedback) -> None:
        self._connection.execute("""
            INSERT INTO learning_feedback
            (id, experience_id, score, correction, notes, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (item.id, item.experience_id, item.score, item.correction, item.notes, item.created_at))

    def record_feedback(self, item: LearningFeedback) -> None:
        with self._connection:
            self._insert_feedback(item)

    @staticmethod
    def _validate_rule(rule: LearnedRule) -> None:
        if not isinstance(rule, LearnedRule):
            raise TypeError("rule must be a LearnedRule")
        for name in (
            "id", "task", "guidance", "source_experience_id",
            "source_feedback_id", "created_at",
        ):
            value = getattr(rule, name)
            if not isinstance(value, str):
                raise TypeError(f"{name} must be a string")
            if not value.strip():
                raise ValueError(f"{name} must be non-empty")
        if isinstance(rule.confidence, bool) or not isinstance(rule.confidence, (int, float)):
            raise TypeError("confidence must be numeric")
        if not 0.0 <= rule.confidence <= 1.0 or not math.isfinite(rule.confidence):
            raise ValueError("confidence must be finite and between 0 and 1")
        _timestamp(rule.created_at)

    def _insert_rule(self, rule: LearnedRule) -> None:
        self._validate_rule(rule)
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
        self._connection.execute(
            "INSERT INTO learned_rule_state(rule_id, status, updated_at) VALUES (?, 'active', ?)",
            (rule.id, rule.created_at),
        )
        self._append_rule_event(
            rule_id=rule.id, event_type="created", previous_state=None,
            new_state="active", related_rule_id=None, actor="learning_engine",
            rationale="Created from explicit corrective feedback.",
            created_at=rule.created_at,
        )

    def record_rule(self, rule: LearnedRule) -> None:
        with self._connection:
            self._insert_rule(rule)

    def record_feedback_and_rule(
        self, feedback: LearningFeedback, rule: LearnedRule,
    ) -> None:
        """Persist one correction and its derived rule as a single SQLite transaction."""
        with self._write_transaction():
            self._insert_feedback(feedback)
            self._insert_rule(rule)

    def _append_rule_event(
        self, *, rule_id: str, event_type: str, previous_state: str | None,
        new_state: str, related_rule_id: str | None, actor: str,
        rationale: str, created_at: str,
    ) -> LearningRuleEvent:
        event = LearningRuleEvent(
            event_id=str(uuid4()), rule_id=rule_id, event_type=event_type,
            previous_state=previous_state, new_state=new_state,
            related_rule_id=related_rule_id, actor=actor,
            rationale=rationale, created_at=created_at,
        )
        self._connection.execute("""
            INSERT INTO learned_rule_events
            (event_id, rule_id, event_type, previous_state, new_state,
             related_rule_id, actor, rationale, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            event.event_id, event.rule_id, event.event_type, event.previous_state,
            event.new_state, event.related_rule_id, event.actor,
            event.rationale, event.created_at,
        ))
        return event

    def _rule_row(self, rule_id: str) -> sqlite3.Row:
        row = self._connection.execute(
            "SELECT * FROM learned_rules WHERE id=?", (rule_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"unknown learned rule: {rule_id}")
        return row

    def get_rule_status(self, rule_id: str) -> str:
        row = self._connection.execute(
            "SELECT status FROM learned_rule_state WHERE rule_id=?", (rule_id,)
        ).fetchone()
        if row is None:
            self._rule_row(rule_id)
            raise RuntimeError("learned rule lifecycle state is missing")
        return str(row["status"])

    def list_rule_events(self, rule_id: str | None = None) -> list[LearningRuleEvent]:
        if rule_id is None:
            rows = self._connection.execute(
                "SELECT * FROM learned_rule_events ORDER BY sequence"
            ).fetchall()
        else:
            rows = self._connection.execute(
                "SELECT * FROM learned_rule_events WHERE rule_id=? ORDER BY sequence",
                (rule_id,),
            ).fetchall()
        return [LearningRuleEvent(
            event_id=row["event_id"], rule_id=row["rule_id"],
            event_type=row["event_type"], previous_state=row["previous_state"],
            new_state=row["new_state"], related_rule_id=row["related_rule_id"],
            actor=row["actor"], rationale=row["rationale"], created_at=row["created_at"],
        ) for row in rows]

    @staticmethod
    def _lifecycle_actor(actor: str, rationale: str) -> tuple[str, str]:
        if not isinstance(actor, str) or not actor.strip():
            raise ValueError("actor must be a non-empty string")
        if not isinstance(rationale, str) or not rationale.strip():
            raise ValueError("rationale must be a non-empty string")
        return actor.strip(), rationale.strip()

    def supersede_rule(
        self, rule_id: str, replacement_rule_id: str, *,
        actor: str, rationale: str, now: str | None = None,
    ) -> None:
        actor, rationale = self._lifecycle_actor(actor, rationale)
        if rule_id == replacement_rule_id:
            raise ValueError("a rule cannot supersede itself")
        timestamp = _timestamp(now)
        with self._write_transaction():
            old = self._rule_row(rule_id)
            replacement = self._rule_row(replacement_rule_id)
            if old["task"] != replacement["task"]:
                raise ValueError("replacement rule must belong to the same task")
            if self.get_rule_status(rule_id) != "active":
                raise ValueError("only active rules can be superseded")
            if self.get_rule_status(replacement_rule_id) != "active":
                raise ValueError("replacement rule must be active")
            self._connection.execute(
                "UPDATE learned_rule_state SET status='superseded', updated_at=? WHERE rule_id=?",
                (timestamp, rule_id),
            )
            self._append_rule_event(
                rule_id=rule_id, event_type="superseded", previous_state="active",
                new_state="superseded", related_rule_id=replacement_rule_id,
                actor=actor, rationale=rationale, created_at=timestamp,
            )

    def retract_rule(
        self, rule_id: str, *, actor: str, rationale: str,
        now: str | None = None,
    ) -> None:
        actor, rationale = self._lifecycle_actor(actor, rationale)
        timestamp = _timestamp(now)
        with self._write_transaction():
            self._rule_row(rule_id)
            current = self.get_rule_status(rule_id)
            if current != "active":
                raise ValueError("only active rules can be retracted")
            self._connection.execute(
                "UPDATE learned_rule_state SET status='retracted', updated_at=? WHERE rule_id=?",
                (timestamp, rule_id),
            )
            self._append_rule_event(
                rule_id=rule_id, event_type="retracted", previous_state="active",
                new_state="retracted", related_rule_id=None, actor=actor,
                rationale=rationale, created_at=timestamp,
            )

    def mark_rule_conflict(
        self, rule_a: str, rule_b: str, *, actor: str, rationale: str,
        now: str | None = None,
    ) -> str:
        actor, rationale = self._lifecycle_actor(actor, rationale)
        if rule_a == rule_b:
            raise ValueError("a rule cannot conflict with itself")
        timestamp = _timestamp(now)
        first, second = sorted((rule_a, rule_b))
        conflict_id = str(uuid4())
        with self._write_transaction():
            left = self._rule_row(first)
            right = self._rule_row(second)
            if left["task"] != right["task"]:
                raise ValueError("conflicting rules must belong to the same task")
            if self.get_rule_status(first) != "active" or self.get_rule_status(second) != "active":
                raise ValueError("only active rules can be marked as conflicting")
            self._connection.execute("""
                INSERT INTO learned_rule_conflicts
                (conflict_id, rule_a, rule_b, status, actor, rationale, created_at)
                VALUES (?, ?, ?, 'open', ?, ?, ?)
            """, (conflict_id, first, second, actor, rationale, timestamp))
            for rule_id, related in ((first, second), (second, first)):
                self._connection.execute(
                    "UPDATE learned_rule_state SET status='conflicted', updated_at=? WHERE rule_id=?",
                    (timestamp, rule_id),
                )
                self._append_rule_event(
                    rule_id=rule_id, event_type="conflict_marked",
                    previous_state="active", new_state="conflicted",
                    related_rule_id=related, actor=actor,
                    rationale=rationale, created_at=timestamp,
                )
        return conflict_id

    def resolve_rule_conflict(
        self, conflict_id: str, *, keep_rule_id: str, retire_rule_id: str,
        disposition: str = "superseded", actor: str, rationale: str,
        now: str | None = None,
    ) -> None:
        actor, rationale = self._lifecycle_actor(actor, rationale)
        if disposition not in {"superseded", "retracted"}:
            raise ValueError("disposition must be 'superseded' or 'retracted'")
        timestamp = _timestamp(now)
        with self._write_transaction():
            conflict = self._connection.execute(
                "SELECT * FROM learned_rule_conflicts WHERE conflict_id=?",
                (conflict_id,),
            ).fetchone()
            if conflict is None:
                raise KeyError(f"unknown learning rule conflict: {conflict_id}")
            if conflict["status"] != "open":
                raise ValueError("learning rule conflict is already resolved")
            pair = {conflict["rule_a"], conflict["rule_b"]}
            if {keep_rule_id, retire_rule_id} != pair:
                raise ValueError("resolution must select exactly the two conflicting rules")
            if self.get_rule_status(keep_rule_id) != "conflicted" or self.get_rule_status(retire_rule_id) != "conflicted":
                raise ValueError("conflicted rule state is inconsistent")
            self._connection.execute(
                "UPDATE learned_rule_conflicts SET status='resolved', resolved_at=?, resolution=? WHERE conflict_id=?",
                (timestamp, rationale, conflict_id),
            )
            self._connection.execute(
                "UPDATE learned_rule_state SET status='active', updated_at=? WHERE rule_id=?",
                (timestamp, keep_rule_id),
            )
            self._connection.execute(
                "UPDATE learned_rule_state SET status=?, updated_at=? WHERE rule_id=?",
                (disposition, timestamp, retire_rule_id),
            )
            self._append_rule_event(
                rule_id=keep_rule_id, event_type="conflict_resolved",
                previous_state="conflicted", new_state="active",
                related_rule_id=retire_rule_id, actor=actor,
                rationale=rationale, created_at=timestamp,
            )
            self._append_rule_event(
                rule_id=retire_rule_id, event_type=disposition,
                previous_state="conflicted", new_state=disposition,
                related_rule_id=keep_rule_id, actor=actor,
                rationale=rationale, created_at=timestamp,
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
            JOIN learned_rule_state s ON s.rule_id=r.id
            WHERE learned_rules_fts MATCH ? AND s.status='active'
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
        # Ratings alone are evidence, not instructions. Only an explicit correction
        # can become reusable guidance; no model is called to infer a rule.
        if correction is None:
            self.store.record_feedback(item)
        else:
            rule = LearnedRule(
                id=str(uuid4()), task=experience.task, guidance=correction,
                source_experience_id=experience.id, source_feedback_id=item.id,
                confidence=0.5,
                created_at=item.created_at,
            )
            self.store.record_feedback_and_rule(item, rule)
        return item

    def recall(self, task: str, *, limit: int = 5) -> list[LearnedRule]:
        return self.store.search_rules(task, limit=limit)

    def rule_status(self, rule_id: str) -> str:
        return self.store.get_rule_status(rule_id)

    def rule_events(self, rule_id: str | None = None) -> list[LearningRuleEvent]:
        return self.store.list_rule_events(rule_id)

    def supersede_rule(
        self, rule_id: str, replacement_rule_id: str, *,
        actor: str, rationale: str, now: str | None = None,
    ) -> None:
        self.store.supersede_rule(
            rule_id, replacement_rule_id, actor=actor,
            rationale=rationale, now=now,
        )

    def retract_rule(
        self, rule_id: str, *, actor: str, rationale: str,
        now: str | None = None,
    ) -> None:
        self.store.retract_rule(
            rule_id, actor=actor, rationale=rationale, now=now,
        )

    def mark_rule_conflict(
        self, rule_a: str, rule_b: str, *, actor: str,
        rationale: str, now: str | None = None,
    ) -> str:
        return self.store.mark_rule_conflict(
            rule_a, rule_b, actor=actor, rationale=rationale, now=now,
        )

    def resolve_rule_conflict(
        self, conflict_id: str, *, keep_rule_id: str, retire_rule_id: str,
        disposition: str = "superseded", actor: str, rationale: str,
        now: str | None = None,
    ) -> None:
        self.store.resolve_rule_conflict(
            conflict_id, keep_rule_id=keep_rule_id,
            retire_rule_id=retire_rule_id, disposition=disposition,
            actor=actor, rationale=rationale, now=now,
        )
