"""Outcome-grounded confidence calibration and evidence-gated abstention.

Only explicitly assessed correctness outcomes enter calibration. User ratings,
model self-reports, and unverified generated text are not correctness labels.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import sqlite3
from typing import Any


def _required(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _probability(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be finite and between 0 and 1")


@dataclass(frozen=True, slots=True)
class ConfidenceObservation:
    """A confidence prediction paired with an independently assessed outcome."""

    id: str
    confidence: float
    correct: bool
    assessed_by: str
    rationale: str
    scope: str = "global"

    def __post_init__(self) -> None:
        for name in ("id", "assessed_by", "rationale", "scope"):
            _required(getattr(self, name), name)
        _probability(self.confidence, "confidence")
        if not isinstance(self.correct, bool):
            raise TypeError("correct must be bool; subjective ratings are not correctness labels")


@dataclass(frozen=True, slots=True)
class CalibrationEstimate:
    scope: str
    raw_confidence: float
    calibrated_confidence: float
    lower_bound: float
    observation_count: int
    correct_count: int


@dataclass(frozen=True, slots=True)
class CalibrationMetrics:
    observation_count: int
    brier_score: float | None
    expected_calibration_error: float | None


@dataclass(frozen=True, slots=True)
class AbstentionDecision:
    allowed: bool
    reason: str
    calibrated_confidence: float | None
    lower_bound: float | None
    observation_count: int


class SQLiteConfidenceStore:
    """Append-only ledger of independently assessed confidence outcomes."""

    def __init__(self, database: str | Path = ":memory:") -> None:
        self.database = str(database)
        if self.database != ":memory:":
            Path(self.database).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(self.database)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("""
            CREATE TABLE IF NOT EXISTS confidence_observations (
                id TEXT PRIMARY KEY,
                confidence REAL NOT NULL CHECK(confidence >= 0 AND confidence <= 1),
                correct INTEGER NOT NULL CHECK(correct IN (0, 1)),
                assessed_by TEXT NOT NULL,
                rationale TEXT NOT NULL,
                scope TEXT NOT NULL
            )
        """)
        self._connection.executescript("""
            CREATE TRIGGER IF NOT EXISTS confidence_observations_no_update
            BEFORE UPDATE ON confidence_observations
            BEGIN SELECT RAISE(ABORT, 'confidence observations are immutable'); END;
            CREATE TRIGGER IF NOT EXISTS confidence_observations_no_delete
            BEFORE DELETE ON confidence_observations
            BEGIN SELECT RAISE(ABORT, 'confidence observations are immutable'); END;
        """)
        self._connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_confidence_scope_score "
            "ON confidence_observations(scope, confidence)"
        )

    def record(self, item: ConfidenceObservation) -> None:
        with self._connection:
            self._connection.execute("""
                INSERT INTO confidence_observations
                (id, confidence, correct, assessed_by, rationale, scope)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (item.id, item.confidence, int(item.correct), item.assessed_by,
                  item.rationale, item.scope))

    def observations(self, *, scope: str = "global") -> list[ConfidenceObservation]:
        _required(scope, "scope")
        rows = self._connection.execute("""
            SELECT * FROM confidence_observations
            WHERE scope=? ORDER BY rowid
        """, (scope,)).fetchall()
        return [ConfidenceObservation(
            id=row["id"], confidence=row["confidence"], correct=bool(row["correct"]),
            assessed_by=row["assessed_by"], rationale=row["rationale"], scope=row["scope"],
        ) for row in rows]

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> "SQLiteConfidenceStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class ConfidenceCalibrator:
    """Empirically calibrate confidence using explicit correctness assessments.

    Predictions are grouped into equal-width confidence buckets. The posterior
    mean shrinks observed accuracy toward the raw confidence with a weak Beta
    prior; a Wilson lower confidence bound is retained for conservative gating.
    """

    def __init__(
        self, store: SQLiteConfidenceStore, *, bins: int = 10,
        prior_strength: float = 2.0,
    ) -> None:
        if isinstance(bins, bool) or not isinstance(bins, int) or bins < 2:
            raise ValueError("bins must be an integer >= 2")
        if isinstance(prior_strength, bool) or not isinstance(prior_strength, (int, float)):
            raise TypeError("prior_strength must be numeric")
        if not math.isfinite(prior_strength) or prior_strength <= 0:
            raise ValueError("prior_strength must be finite and positive")
        self.store = store
        self.bins = bins
        self.prior_strength = float(prior_strength)

    def _bucket(self, confidence: float) -> tuple[float, float]:
        _probability(confidence, "confidence")
        index = min(int(confidence * self.bins), self.bins - 1)
        return index / self.bins, (index + 1) / self.bins

    @staticmethod
    def _wilson_lower(correct: int, total: int, *, z: float = 1.96) -> float:
        if total == 0:
            return 0.0
        rate = correct / total
        z2 = z * z
        denominator = 1.0 + z2 / total
        center = rate + z2 / (2.0 * total)
        margin = z * math.sqrt((rate * (1.0 - rate) + z2 / (4.0 * total)) / total)
        return max(0.0, (center - margin) / denominator)

    def calibrate(self, confidence: float, *, scope: str = "global") -> CalibrationEstimate:
        _required(scope, "scope")
        lower, upper = self._bucket(confidence)
        rows = self.store._connection.execute("""
            SELECT COUNT(*) AS total, COALESCE(SUM(correct), 0) AS correct
            FROM confidence_observations
            WHERE scope=? AND confidence>=? AND confidence<?
        """, (scope, lower, upper)).fetchone()
        total, correct = int(rows["total"]), int(rows["correct"])
        # Confidence=1.0 belongs to the final bucket whose upper edge is 1.0.
        if confidence == 1.0:
            row = self.store._connection.execute("""
                SELECT COUNT(*) AS total, COALESCE(SUM(correct), 0) AS correct
                FROM confidence_observations
                WHERE scope=? AND confidence=1.0
            """, (scope,)).fetchone()
            exact_total, exact_correct = int(row["total"]), int(row["correct"])
            # The main bucket query excludes its upper boundary; include the edge.
            total += exact_total
            correct += exact_correct
        # Keep both Beta prior parameters strictly positive at the 0/1 edges.
        prior_mean = min(max(float(confidence), 1e-6), 1.0 - 1e-6)
        calibrated = (
            correct + self.prior_strength * prior_mean
        ) / (total + self.prior_strength)
        return CalibrationEstimate(
            scope=scope, raw_confidence=float(confidence),
            calibrated_confidence=calibrated,
            lower_bound=self._wilson_lower(correct, total),
            observation_count=total, correct_count=correct,
        )

    def metrics(self, *, scope: str = "global") -> CalibrationMetrics:
        items = self.store.observations(scope=scope)
        if not items:
            # No observations means both empirical metrics are undefined, not zero.
            return CalibrationMetrics(0, None, None)
        brier = sum((item.confidence - float(item.correct)) ** 2 for item in items) / len(items)
        buckets: dict[int, list[ConfidenceObservation]] = {}
        for item in items:
            index = min(int(item.confidence * self.bins), self.bins - 1)
            buckets.setdefault(index, []).append(item)
        ece = sum(
            len(bucket) / len(items) * abs(
                sum(item.confidence for item in bucket) / len(bucket)
                - sum(float(item.correct) for item in bucket) / len(bucket)
            )
            for bucket in buckets.values()
        )
        return CalibrationMetrics(len(items), brier, ece)


class AbstentionPolicy:
    """Permit an answer only when evidence and calibrated reliability are sufficient."""

    def __init__(
        self, calibrator: ConfidenceCalibrator, *,
        minimum_observations: int = 20, minimum_lower_bound: float = 0.80,
    ) -> None:
        if isinstance(minimum_observations, bool) or not isinstance(minimum_observations, int):
            raise TypeError("minimum_observations must be an integer")
        if minimum_observations < 1:
            raise ValueError("minimum_observations must be positive")
        _probability(minimum_lower_bound, "minimum_lower_bound")
        self.calibrator = calibrator
        self.minimum_observations = minimum_observations
        self.minimum_lower_bound = minimum_lower_bound

    def decide(
        self, confidence: float, *, evidence_verified: bool,
        contradiction_free: bool, scope: str = "global",
    ) -> AbstentionDecision:
        if not isinstance(evidence_verified, bool) or not isinstance(contradiction_free, bool):
            raise TypeError("evidence_verified and contradiction_free must be bool")
        estimate = self.calibrator.calibrate(confidence, scope=scope)
        if not evidence_verified:
            reason = "evidence_not_verified"
        elif not contradiction_free:
            reason = "contradictory_evidence"
        elif estimate.observation_count < self.minimum_observations:
            reason = "insufficient_calibration_data"
        elif estimate.lower_bound < self.minimum_lower_bound:
            reason = "calibrated_confidence_below_threshold"
        else:
            return AbstentionDecision(
                True, "sufficient_evidence_and_calibration",
                estimate.calibrated_confidence, estimate.lower_bound,
                estimate.observation_count,
            )
        return AbstentionDecision(
            False, reason, estimate.calibrated_confidence,
            estimate.lower_bound, estimate.observation_count,
        )

    def decide_claim(
        self, knowledge_store: Any, claim_id: str, confidence: float, *,
        scope: str = "global",
    ) -> AbstentionDecision:
        claim = knowledge_store.get_claim(claim_id)
        if claim is None:
            return AbstentionDecision(False, "unknown_claim", None, None, 0)

        # A verified status is not sufficient: persisted evidence may have been
        # altered after assessment. Recompute every referenced digest on the
        # decision path and fail closed before the claim can enter context.
        verification = knowledge_store.verify_claim(claim_id)
        if verification.status == "evidence_integrity_failure":
            estimate = self.calibrator.calibrate(confidence, scope=scope)
            return AbstentionDecision(
                False, "evidence_integrity_failure",
                estimate.calibrated_confidence, estimate.lower_bound,
                estimate.observation_count,
            )
        if claim.status != "verified" or verification.status == "unverified":
            return self.decide(
                confidence, evidence_verified=False, contradiction_free=False, scope=scope
            )
        contradictions = verification.contradiction_ids
        return self.decide(
            confidence, evidence_verified=True,
            contradiction_free=not contradictions, scope=scope,
        )
