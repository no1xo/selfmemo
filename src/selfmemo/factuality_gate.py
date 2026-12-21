"""Review-backed factuality quality gates with deterministic paired statistics."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from typing import Mapping

from .confidence import ConfidenceCalibrator, SQLiteConfidenceStore
from .generation_learning import (
    FactualityAssessment, FactualityDataset, FactualityEvaluationReport,
    FactualityEvaluator,
)
from .reproducible_evaluation import ReproducibleFactualityRun, dataset_fingerprint
from .review_workflow import ReviewedAssessmentWorkflow


def _canonical(value: object) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False,
    )


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _probability(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric")
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1")
    return float(value)


@dataclass(frozen=True, slots=True)
class FactualityGateCriteria:
    """Predeclared quality thresholds; no post-result defaults are inferred."""

    minimum_cases: int = 1
    minimum_paired_cases: int = 1
    minimum_expected_claim_recall: float | None = None
    minimum_factual_precision: float | None = None
    maximum_hallucination_rate: float | None = None
    maximum_unverifiable_rate: float | None = None
    maximum_abstention_rate: float | None = None
    minimum_paired_win_rate: float | None = None
    maximum_mcnemar_p_value: float | None = None
    maximum_brier_score: float | None = None
    maximum_ece: float | None = None
    minimum_calibration_observations: int = 20
    calibration_bins: int = 10

    def __post_init__(self) -> None:
        for name in ("minimum_cases", "minimum_paired_cases", "minimum_calibration_observations"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(self.calibration_bins, bool) or not isinstance(self.calibration_bins, int) or self.calibration_bins < 2:
            raise ValueError("calibration_bins must be an integer >= 2")
        thresholds = (
            "minimum_expected_claim_recall", "minimum_factual_precision",
            "maximum_hallucination_rate", "maximum_unverifiable_rate",
            "maximum_abstention_rate", "minimum_paired_win_rate",
            "maximum_mcnemar_p_value", "maximum_brier_score", "maximum_ece",
        )
        configured = 0
        for name in thresholds:
            value = getattr(self, name)
            if value is not None:
                _probability(value, name)
                configured += 1
        if configured == 0:
            raise ValueError("at least one factuality or calibration threshold must be declared")


@dataclass(frozen=True, slots=True)
class FactualityEvaluationPlan:
    """Immutable pre-run binding of dataset, code, generation settings, and thresholds."""

    dataset_fingerprint_sha256: str
    code_revision: str
    generation_config: Mapping[str, object]
    criteria: FactualityGateCriteria
    created_at: str
    plan_sha256: str
    runtime_manifest_sha256: str | None = None

    @classmethod
    def create(
        cls,
        dataset: FactualityDataset,
        criteria: FactualityGateCriteria,
        *,
        code_revision: str,
        generation_config: Mapping[str, object],
        created_at: str | None = None,
        runtime_manifest_sha256: str | None = None,
    ) -> "FactualityEvaluationPlan":
        if not isinstance(dataset, FactualityDataset):
            raise TypeError("dataset must be a FactualityDataset")
        if not isinstance(criteria, FactualityGateCriteria):
            raise TypeError("criteria must be FactualityGateCriteria")
        if not isinstance(code_revision, str) or not re.fullmatch(r"[0-9a-fA-F]{7,64}", code_revision):
            raise ValueError("code_revision must be a 7-64 character hexadecimal Git revision")
        if not isinstance(generation_config, Mapping):
            raise TypeError("generation_config must be a mapping")
        config = dict(generation_config)
        _canonical(config)
        runtime_digest = None
        if runtime_manifest_sha256 is not None:
            if not isinstance(runtime_manifest_sha256, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", runtime_manifest_sha256):
                raise ValueError("runtime_manifest_sha256 must be a 64-character hexadecimal digest")
            runtime_digest = runtime_manifest_sha256.lower()
        if created_at is None:
            timestamp = datetime.now(timezone.utc).isoformat()
        else:
            parsed = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                raise ValueError("created_at must include a timezone")
            timestamp = parsed.astimezone(timezone.utc).isoformat()
        payload = {
            "schema": "selfmemo.factuality-evaluation-plan",
            "schema_version": 1,
            "dataset_fingerprint_sha256": dataset_fingerprint(dataset),
            "code_revision": code_revision.lower(),
            "generation_config": config,
            "runtime_manifest_sha256": runtime_digest,
            "criteria": asdict(criteria),
            "created_at": timestamp,
        }
        return cls(
            dataset_fingerprint_sha256=payload["dataset_fingerprint_sha256"],
            code_revision=payload["code_revision"],
            generation_config=config,
            criteria=criteria,
            created_at=timestamp,
            plan_sha256=_digest(_canonical(payload)),
            runtime_manifest_sha256=runtime_digest,
        )

    def _payload(self) -> dict[str, object]:
        return {
            "schema": "selfmemo.factuality-evaluation-plan",
            "schema_version": 1,
            "dataset_fingerprint_sha256": self.dataset_fingerprint_sha256,
            "code_revision": self.code_revision,
            "generation_config": dict(self.generation_config),
            "runtime_manifest_sha256": self.runtime_manifest_sha256,
            "criteria": asdict(self.criteria),
            "created_at": self.created_at,
        }

    def verify(self) -> bool:
        return _digest(_canonical(self._payload())) == self.plan_sha256


@dataclass(frozen=True, slots=True)
class FactualityGateCheck:
    name: str
    passed: bool
    observed: float | int | None
    threshold: float | int
    comparison: str


@dataclass(frozen=True, slots=True)
class FactualityGateArtifact:
    dataset_fingerprint_sha256: str
    evaluation_run_sha256: str
    evaluation_plan_sha256: str
    criteria: Mapping[str, object]
    metrics: Mapping[str, object]
    paired: Mapping[str, object]
    review_provenance: Mapping[str, object]
    calibration: Mapping[str, object] | None
    checks: tuple[FactualityGateCheck, ...]
    passed: bool
    gate_sha256: str
    runtime_manifest_sha256: str | None = None

    def _payload(self) -> dict[str, object]:
        return {
            "schema": "selfmemo.factuality-quality-gate",
            "schema_version": 1,
            "dataset_fingerprint_sha256": self.dataset_fingerprint_sha256,
            "evaluation_run_sha256": self.evaluation_run_sha256,
            "evaluation_plan_sha256": self.evaluation_plan_sha256,
            "runtime_manifest_sha256": self.runtime_manifest_sha256,
            "criteria": dict(self.criteria),
            "metrics": dict(self.metrics),
            "paired": dict(self.paired),
            "review_provenance": dict(self.review_provenance),
            "calibration": dict(self.calibration) if self.calibration is not None else None,
            "checks": [asdict(item) for item in self.checks],
            "passed": self.passed,
        }

    def verify(self) -> bool:
        return _digest(_canonical(self._payload())) == self.gate_sha256

    def to_dict(self) -> dict[str, object]:
        payload = self._payload()
        payload["integrity"] = {"gate_sha256": self.gate_sha256}
        return payload

    def to_json(self, *, indent: int = 2) -> str:
        if isinstance(indent, bool) or not isinstance(indent, int) or indent < 0:
            raise ValueError("indent must be a non-negative integer")
        return json.dumps(
            self.to_dict(), ensure_ascii=False, sort_keys=True,
            indent=indent, allow_nan=False,
        )


class FactualityQualityGate:
    """Evaluate exact-response-bound independent reviews against predeclared criteria.

    The caller's reviewer registry is used only to validate asserted reviewer
    metadata. Authentication and reviewer qualification remain out-of-band.
    """

    def __init__(self, workflow: ReviewedAssessmentWorkflow) -> None:
        if not isinstance(workflow, ReviewedAssessmentWorkflow):
            raise TypeError("workflow must be a ReviewedAssessmentWorkflow")
        self.workflow = workflow

    @staticmethod
    def _queue_tasks(queue_content: str) -> tuple[dict[str, object], dict[str, dict[str, object]]]:
        payload = json.loads(queue_content)
        dataset = payload.get("dataset")
        tasks = payload.get("tasks")
        if not isinstance(dataset, dict) or not isinstance(tasks, list):
            raise ValueError("review queue is missing dataset metadata or tasks")
        indexed: dict[str, dict[str, object]] = {}
        for task in tasks:
            if not isinstance(task, dict) or not isinstance(task.get("case_id"), str):
                raise ValueError("review queue contains an invalid task")
            if task["case_id"] in indexed:
                raise ValueError("review queue contains duplicate case IDs")
            indexed[task["case_id"]] = task
        return dataset, indexed

    @staticmethod
    def _case_correct(case: object, assessment: FactualityAssessment) -> bool | None:
        expected = set(case.expected_claims)
        acceptable = set(case.acceptable_answers)
        if not expected and not acceptable:
            return None
        supported = set(assessment.supported_claims)
        return (
            expected.issubset(supported)
            and (not acceptable or bool(acceptable.intersection(supported)))
            and not assessment.unsupported_claims
            and not assessment.unverifiable_claims
        )

    @staticmethod
    def _mcnemar_exact(wins: int, losses: int) -> float:
        discordant = wins + losses
        if discordant == 0:
            return 1.0
        tail = sum(math.comb(discordant, k) for k in range(min(wins, losses) + 1))
        return min(1.0, 2.0 * tail / (2 ** discordant))

    def evaluate(
        self,
        dataset: FactualityDataset,
        report: FactualityEvaluationReport,
        reproducible_run: ReproducibleFactualityRun,
        plan: FactualityEvaluationPlan,
        *,
        baseline_review_queue: str,
        augmented_review_queue: str | None,
        confidence_store: SQLiteConfidenceStore | None = None,
        confidence_scope: str | None = None,
    ) -> FactualityGateArtifact:
        if not isinstance(dataset, FactualityDataset):
            raise TypeError("dataset must be a FactualityDataset")
        if not isinstance(report, FactualityEvaluationReport):
            raise TypeError("report must be a FactualityEvaluationReport")
        if not isinstance(reproducible_run, ReproducibleFactualityRun) or not reproducible_run.verify():
            raise ValueError("a valid reproducible evaluation run is required")
        if not isinstance(plan, FactualityEvaluationPlan) or not plan.verify():
            raise ValueError("a valid predeclared factuality evaluation plan is required")
        criteria = plan.criteria
        if plan.dataset_fingerprint_sha256 != dataset_fingerprint(dataset):
            raise ValueError("evaluation plan does not bind the supplied dataset")
        if reproducible_run.manifest.get("evaluation_plan_sha256") != plan.plan_sha256:
            raise ValueError("reproducible run does not bind the predeclared evaluation plan")
        if reproducible_run.manifest.get("runtime_manifest_sha256") != plan.runtime_manifest_sha256:
            raise ValueError("evaluation plan runtime manifest does not match reproducible run")
        if reproducible_run.manifest.get("code_revision") != plan.code_revision:
            raise ValueError("evaluation plan code revision does not match reproducible run")
        generation = reproducible_run.manifest.get("generation")
        if not isinstance(generation, Mapping) or generation.get("config") != dict(plan.generation_config):
            raise ValueError("evaluation plan generation settings do not match reproducible run")
        if report.dataset_name != dataset.name:
            raise ValueError("report dataset name does not match dataset")
        if reproducible_run.report != report.to_dict():
            raise ValueError("reproducible run does not bind the supplied report")
        fingerprint = dataset_fingerprint(dataset)
        run_dataset = reproducible_run.manifest.get("dataset")
        if not isinstance(run_dataset, Mapping) or run_dataset.get("fingerprint_sha256") != fingerprint:
            raise ValueError("reproducible run does not bind the supplied dataset fingerprint")

        cases_by_id = {case.id: case for case in dataset.cases}
        report_ids = [item.case_id for item in report.cases]
        if report_ids != [case.id for case in dataset.cases]:
            raise ValueError("report case IDs/order do not match dataset")
        expected_baseline = FactualityEvaluator._metrics(
            dataset, [item.baseline_assessment for item in report.cases], 0
        )
        expected_augmented = FactualityEvaluator._metrics(
            dataset,
            [item.augmented_assessment for item in report.cases],
            sum(1 for item in report.cases if item.abstained),
        )
        if report.baseline != expected_baseline or report.augmented != expected_augmented:
            raise ValueError("report metrics do not match dataset labels and case assessments")

        baseline_dataset, baseline_tasks = self._queue_tasks(baseline_review_queue)
        baseline_coverage = self.workflow.coverage(baseline_review_queue)
        non_abstained = {item.case_id for item in report.cases if not item.abstained}
        if set(baseline_tasks) != set(cases_by_id):
            raise ValueError("baseline review queue must cover every dataset case exactly")
        if baseline_coverage.pending_cases:
            raise ValueError("baseline review queue has missing or unauthorized reviews")
        expected_augmented_tasks = non_abstained
        if expected_augmented_tasks:
            if not isinstance(augmented_review_queue, str):
                raise ValueError("augmented review queue is required for every non-abstained response")
            augmented_dataset, augmented_tasks = self._queue_tasks(augmented_review_queue)
            augmented_coverage = self.workflow.coverage(augmented_review_queue)
            if set(augmented_tasks) != expected_augmented_tasks:
                raise ValueError("augmented review queue must cover every non-abstained case exactly")
            if augmented_coverage.pending_cases:
                raise ValueError("augmented review queue has missing or unauthorized reviews")
        else:
            if augmented_review_queue is not None:
                raise ValueError("augmented review queue must be omitted when every case abstained")
            augmented_dataset, augmented_tasks = baseline_dataset, {}
            augmented_coverage = None

        expected_metadata = {
            "name": dataset.name,
            "source_uri": dataset.source_uri,
            "source_license": dataset.source_license,
            "source_revision": dataset.source_revision,
            "source_sha256": dataset.source_sha256,
        }
        for metadata in (baseline_dataset, augmented_dataset):
            for key, value in expected_metadata.items():
                if metadata.get(key) != value:
                    raise ValueError(f"review queue dataset provenance mismatch for {key}")

        review_records: list[dict[str, object]] = []
        for item in report.cases:
            case = cases_by_id[item.case_id]
            baseline_task = baseline_tasks[item.case_id]
            if baseline_task.get("prompt") != case.prompt or baseline_task.get("response") != item.baseline_response:
                raise ValueError(f"baseline review task does not bind exact response for {item.case_id!r}")
            if baseline_task.get("source_references") != list(case.source_references) or baseline_task.get("category") != case.category:
                raise ValueError(f"baseline review task context mismatch for {item.case_id!r}")
            baseline_record = self.workflow.store.get(item.case_id, item.baseline_response)
            if baseline_record is None or self.workflow.reviewer_roles.get(baseline_record.assessed_by) != baseline_record.assessor_role:
                raise ValueError(f"baseline review provenance is not allowlisted for {item.case_id!r}")
            if baseline_record.assessment != item.baseline_assessment:
                raise ValueError(f"baseline report assessment does not match ledger for {item.case_id!r}")
            review_records.append({
                "mode": "baseline", "case_id": item.case_id,
                "response_sha256": baseline_record.response_sha256,
                "assessed_by": baseline_record.assessed_by,
                "assessor_role": baseline_record.assessor_role,
                "rationale": baseline_record.rationale,
                "created_at": baseline_record.created_at,
            })

            if item.abstained:
                if item.augmented_response is not None:
                    raise ValueError(f"abstained case {item.case_id!r} contains an augmented response")
                continue
            augmented_task = augmented_tasks[item.case_id]
            if augmented_task.get("prompt") != case.prompt or augmented_task.get("response") != item.augmented_response:
                raise ValueError(f"augmented review task does not bind exact response for {item.case_id!r}")
            if augmented_task.get("source_references") != list(case.source_references) or augmented_task.get("category") != case.category:
                raise ValueError(f"augmented review task context mismatch for {item.case_id!r}")
            augmented_record = self.workflow.store.get(item.case_id, str(item.augmented_response))
            if augmented_record is None or self.workflow.reviewer_roles.get(augmented_record.assessed_by) != augmented_record.assessor_role:
                raise ValueError(f"augmented review provenance is not allowlisted for {item.case_id!r}")
            if augmented_record.assessment != item.augmented_assessment:
                raise ValueError(f"augmented report assessment does not match ledger for {item.case_id!r}")
            review_records.append({
                "mode": "augmented", "case_id": item.case_id,
                "response_sha256": augmented_record.response_sha256,
                "assessed_by": augmented_record.assessed_by,
                "assessor_role": augmented_record.assessor_role,
                "rationale": augmented_record.rationale,
                "created_at": augmented_record.created_at,
            })

        # The same exact response may appear in both arms; one immutable
        # case/response review is sufficient and must not be double-counted.
        unique_records = {
            (item["case_id"], item["response_sha256"]): item
            for item in review_records
        }
        review_records = [
            unique_records[key] for key in sorted(unique_records)
        ]

        baseline_success = augmented_success = paired_cases = wins = losses = ties = 0
        for item in report.cases:
            case = cases_by_id[item.case_id]
            base = self._case_correct(case, item.baseline_assessment)
            augmented = (
                False if item.abstained
                else self._case_correct(case, item.augmented_assessment)
            )
            if base is None:
                continue
            paired_cases += 1
            baseline_success += int(base)
            augmented_success += int(bool(augmented))
            if bool(augmented) and not base:
                wins += 1
            elif base and not bool(augmented):
                losses += 1
            else:
                ties += 1

        win_rate = wins / (wins + losses) if wins + losses else None
        mcnemar_p = self._mcnemar_exact(wins, losses)
        paired = {
            "paired_cases": paired_cases,
            "baseline_correct_cases": baseline_success,
            "augmented_correct_cases": augmented_success,
            "augmented_wins": wins,
            "augmented_losses": losses,
            "ties": ties,
            "win_rate_excluding_ties": win_rate,
            "exact_mcnemar_p_value": mcnemar_p,
        }
        metrics = {
            "baseline": asdict(report.baseline),
            "augmented": asdict(report.augmented),
            "augmented_minus_baseline": report.metric_deltas(),
        }
        checks: list[FactualityGateCheck] = []

        def check(name: str, observed: float | int | None, threshold: float | int, comparison: str, passed: bool) -> None:
            checks.append(FactualityGateCheck(name, passed, observed, threshold, comparison))

        check("minimum_cases", len(dataset.cases), criteria.minimum_cases, ">=", len(dataset.cases) >= criteria.minimum_cases)
        check("minimum_paired_cases", paired_cases, criteria.minimum_paired_cases, ">=", paired_cases >= criteria.minimum_paired_cases)
        for field, metric_name, threshold, comparison in (
            ("minimum_expected_claim_recall", "expected_claim_recall", criteria.minimum_expected_claim_recall, ">="),
            ("minimum_factual_precision", "factual_precision", criteria.minimum_factual_precision, ">="),
            ("maximum_hallucination_rate", "hallucination_rate", criteria.maximum_hallucination_rate, "<="),
            ("maximum_unverifiable_rate", "unverifiable_rate", criteria.maximum_unverifiable_rate, "<="),
            ("maximum_abstention_rate", "abstention_rate", criteria.maximum_abstention_rate, "<="),
        ):
            if threshold is not None:
                observed = getattr(report.augmented, metric_name)
                check(field, observed, threshold, comparison,
                      observed >= threshold if comparison == ">=" else observed <= threshold)
        if criteria.minimum_paired_win_rate is not None:
            observed = win_rate
            check("minimum_paired_win_rate", observed, criteria.minimum_paired_win_rate, ">=",
                  observed is not None and observed >= criteria.minimum_paired_win_rate)
        if criteria.maximum_mcnemar_p_value is not None:
            check("maximum_mcnemar_p_value", mcnemar_p, criteria.maximum_mcnemar_p_value, "<=",
                  mcnemar_p <= criteria.maximum_mcnemar_p_value)

        calibration: dict[str, object] | None = None
        needs_calibration = criteria.maximum_brier_score is not None or criteria.maximum_ece is not None
        if confidence_store is not None:
            if not isinstance(confidence_store, SQLiteConfidenceStore):
                raise TypeError("confidence_store must be SQLiteConfidenceStore")
            if not isinstance(confidence_scope, str) or not confidence_scope.strip():
                raise ValueError("confidence_scope is required with confidence_store")
            observations = confidence_store.observations(scope=confidence_scope)
            unauthorized = [item.id for item in observations if item.assessed_by not in self.workflow.reviewer_roles]
            observation_payload = [
                {
                    "id": item.id, "confidence": item.confidence, "correct": item.correct,
                    "assessed_by": item.assessed_by, "rationale": item.rationale,
                    "scope": item.scope,
                }
                for item in observations
            ]
            calibration_metrics = ConfidenceCalibrator(
                confidence_store, bins=criteria.calibration_bins
            ).metrics(scope=confidence_scope)
            calibration = {
                "scope": confidence_scope,
                "observation_count": calibration_metrics.observation_count,
                "brier_score": calibration_metrics.brier_score,
                "expected_calibration_error": calibration_metrics.expected_calibration_error,
                "observation_sha256": _digest(_canonical(observation_payload)),
                "unauthorized_observation_ids": unauthorized,
            }
        elif needs_calibration:
            calibration = None

        if needs_calibration:
            count = int(calibration["observation_count"]) if calibration is not None else 0
            enough = count >= criteria.minimum_calibration_observations
            authorized = calibration is not None and not calibration["unauthorized_observation_ids"]
            check("minimum_calibration_observations", count, criteria.minimum_calibration_observations, ">=", enough and bool(authorized))
            if criteria.maximum_brier_score is not None:
                raw_brier = calibration["brier_score"] if calibration is not None else None
                observed = float(raw_brier) if raw_brier is not None else None
                check("maximum_brier_score", observed, criteria.maximum_brier_score, "<=",
                      observed is not None and enough and bool(authorized) and observed <= criteria.maximum_brier_score)
            if criteria.maximum_ece is not None:
                raw_ece = calibration["expected_calibration_error"] if calibration is not None else None
                observed = float(raw_ece) if raw_ece is not None else None
                check("maximum_ece", observed, criteria.maximum_ece, "<=",
                      observed is not None and enough and bool(authorized) and observed <= criteria.maximum_ece)

        review_provenance = {
            "required_response_reviews": len(review_records),
            "reviewed_response_count": len(review_records),
            "coverage": 1.0,
            "baseline_queue_sha256": _digest(baseline_review_queue),
            "augmented_queue_sha256": (
                _digest(augmented_review_queue) if augmented_review_queue is not None else None
            ),
            "review_records_sha256": _digest(_canonical(review_records)),
            "reviewers": sorted({
                (item["assessed_by"], item["assessor_role"]) for item in review_records
            }),
        }
        checks_payload = [asdict(item) for item in checks]
        payload = {
            "schema": "selfmemo.factuality-quality-gate",
            "schema_version": 1,
            "dataset_fingerprint_sha256": fingerprint,
            "evaluation_run_sha256": reproducible_run.run_sha256,
            "evaluation_plan_sha256": plan.plan_sha256,
            "runtime_manifest_sha256": plan.runtime_manifest_sha256,
            "criteria": asdict(criteria),
            "metrics": metrics,
            "paired": paired,
            "review_provenance": review_provenance,
            "calibration": calibration,
            "checks": checks_payload,
            "passed": all(item.passed for item in checks),
        }
        gate_digest = _digest(_canonical(payload))
        return FactualityGateArtifact(
            dataset_fingerprint_sha256=fingerprint,
            evaluation_run_sha256=reproducible_run.run_sha256,
            evaluation_plan_sha256=plan.plan_sha256,
            criteria=asdict(criteria),
            metrics=metrics,
            paired=paired,
            review_provenance=review_provenance,
            calibration=calibration,
            checks=tuple(checks),
            passed=all(item.passed for item in checks),
            gate_sha256=gate_digest,
            runtime_manifest_sha256=plan.runtime_manifest_sha256,
        )
