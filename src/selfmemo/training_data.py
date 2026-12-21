"""Deterministic training corpus export from exact-response-bound reviewed assessments.

This module does not authenticate reviewers, infer factuality, or train model
weights. It only exports examples whose complete claim assessments, evidence
references, and reviewer metadata pass caller-supplied allowlists.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Mapping, Sequence

from .generation_learning import (
    FactualityAssessment,
    FactualityDataset,
    FactualityEvaluationReport,
    FactualityEvaluator,
)
from .reviewed_assessment import SQLiteReviewedAssessmentStore
from .reproducible_evaluation import dataset_fingerprint


def _canonical(value: object) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False,
    )


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _normalize(value: str) -> str:
    return " ".join(value.casefold().split())


@dataclass(frozen=True, slots=True)
class ReviewedSFTExample:
    example_id: str
    case_id: str
    mode: str
    prompt: str
    target: str
    evidence_ids: tuple[str, ...]
    source_references: tuple[str, ...]
    reviewer_id: str
    reviewer_role: str
    response_sha256: str

    def __post_init__(self) -> None:
        for name in (
            "example_id", "case_id", "mode", "prompt", "target",
            "reviewer_id", "reviewer_role", "response_sha256",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if self.mode not in {"baseline", "augmented"}:
            raise ValueError("mode must be baseline or augmented")
        if len(self.response_sha256) != 64 or any(
            item not in "0123456789abcdef" for item in self.response_sha256
        ):
            raise ValueError("response_sha256 must be a lowercase SHA-256 digest")
        for name in ("evidence_ids", "source_references"):
            values = tuple(getattr(self, name))
            if (name == "evidence_ids" and not values) or any(
                not isinstance(item, str) or not item.strip() for item in values
            ):
                raise ValueError(f"{name} must contain valid strings")
            if len(values) != len(set(values)):
                raise ValueError(f"{name} must be unique")
            object.__setattr__(self, name, values)


@dataclass(frozen=True, slots=True)
class ReviewedPreferencePair:
    pair_id: str
    case_id: str
    mode: str
    prompt: str
    chosen: str
    rejected: str
    evidence_ids: tuple[str, ...]
    source_references: tuple[str, ...]
    reviewer_id: str
    reviewer_role: str
    response_sha256: str

    def __post_init__(self) -> None:
        for name in (
            "pair_id", "case_id", "mode", "prompt", "chosen", "rejected",
            "reviewer_id", "reviewer_role", "response_sha256",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if self.mode not in {"baseline", "augmented"}:
            raise ValueError("mode must be baseline or augmented")
        if self.chosen == self.rejected:
            raise ValueError("chosen and rejected responses must differ")
        if len(self.response_sha256) != 64 or any(
            item not in "0123456789abcdef" for item in self.response_sha256
        ):
            raise ValueError("response_sha256 must be a lowercase SHA-256 digest")
        for name in ("evidence_ids", "source_references"):
            values = tuple(getattr(self, name))
            if (name == "evidence_ids" and not values) or any(
                not isinstance(item, str) or not item.strip() for item in values
            ):
                raise ValueError(f"{name} must contain valid strings")
            if len(values) != len(set(values)):
                raise ValueError(f"{name} must be unique")
            object.__setattr__(self, name, values)


@dataclass(frozen=True, slots=True)
class ReviewedTrainingDataset:
    examples: tuple[ReviewedSFTExample, ...]
    preference_pairs: tuple[ReviewedPreferencePair, ...]
    dataset_name: str
    dataset_fingerprint_sha256: str
    dataset_source_uri: str | None
    dataset_source_license: str | None
    dataset_source_revision: str | None
    dataset_source_sha256: str | None
    dataset_sha256: str
    skipped_unverifiable: int
    skipped_incomplete_corrections: int
    schema_version: int = 1

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("unsupported training dataset schema")
        if min(self.skipped_unverifiable, self.skipped_incomplete_corrections) < 0:
            raise ValueError("skip counts must be non-negative")
        payload = self._payload()
        expected = _digest(_canonical(payload))
        if self.dataset_sha256 != expected:
            raise ValueError("training dataset digest does not match its contents")

    def _payload(self) -> dict[str, object]:
        return {
            "schema": "selfmemo.reviewed-training-dataset",
            "schema_version": self.schema_version,
            "dataset": {
                "name": self.dataset_name,
                "fingerprint_sha256": self.dataset_fingerprint_sha256,
                "source_uri": self.dataset_source_uri,
                "source_license": self.dataset_source_license,
                "source_revision": self.dataset_source_revision,
                "source_sha256": self.dataset_source_sha256,
            },
            "examples": [asdict(item) for item in self.examples],
            "preference_pairs": [asdict(item) for item in self.preference_pairs],
            "skipped_unverifiable": self.skipped_unverifiable,
            "skipped_incomplete_corrections": self.skipped_incomplete_corrections,
        }

    def verify(self) -> bool:
        return _digest(_canonical(self._payload())) == self.dataset_sha256

    def to_dict(self) -> dict[str, object]:
        payload = self._payload()
        payload["integrity"] = {"dataset_sha256": self.dataset_sha256}
        return payload

    def to_jsonl(self) -> str:
        rows = []
        for item in self.examples:
            rows.append(_canonical({
                "schema": "selfmemo.training-example",
                "schema_version": 1,
                "kind": "sft",
                **asdict(item),
            }))
        for item in self.preference_pairs:
            rows.append(_canonical({
                "schema": "selfmemo.training-example",
                "schema_version": 1,
                "kind": "preference",
                **asdict(item),
            }))
        return "\n".join(rows)


class ReviewedTrainingDatasetBuilder:
    """Export only fully supported, independently reviewed response targets.

    Reviewer IDs/roles are checked against caller-provided trusted metadata.
    This is an authorization metadata check, not reviewer authentication.
    """

    def build(
        self,
        dataset: FactualityDataset,
        report: FactualityEvaluationReport,
        store: SQLiteReviewedAssessmentStore,
        *,
        reviewer_roles: Mapping[str, str],
        modes: Sequence[str] = ("baseline", "augmented"),
    ) -> ReviewedTrainingDataset:
        if not isinstance(dataset, FactualityDataset):
            raise TypeError("dataset must be a FactualityDataset")
        if not isinstance(report, FactualityEvaluationReport):
            raise TypeError("report must be a FactualityEvaluationReport")
        if not isinstance(store, SQLiteReviewedAssessmentStore):
            raise TypeError("store must be a SQLiteReviewedAssessmentStore")
        if not isinstance(reviewer_roles, Mapping) or not reviewer_roles:
            raise ValueError("reviewer_roles must be a non-empty trusted mapping")
        allowed: dict[str, str] = {}
        for reviewer_id, role in reviewer_roles.items():
            if not isinstance(reviewer_id, str) or not reviewer_id.strip():
                raise ValueError("reviewer IDs must be non-empty strings")
            if not isinstance(role, str) or not role.strip():
                raise ValueError("reviewer roles must be non-empty strings")
            allowed[reviewer_id] = role
        selected_modes = tuple(modes)
        if not selected_modes or any(item not in {"baseline", "augmented"} for item in selected_modes):
            raise ValueError("modes must select baseline and/or augmented")
        if len(selected_modes) != len(set(selected_modes)):
            raise ValueError("modes must not contain duplicates")
        cases = {item.id: item for item in dataset.cases}
        if report.dataset_name != dataset.name:
            raise ValueError("report dataset name does not match dataset")
        if [item.case_id for item in report.cases] != [item.id for item in dataset.cases]:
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
            raise ValueError("report metrics do not match its case assessments")
        expected_provenance = (
            dataset.source_uri, dataset.source_license,
            dataset.source_revision, dataset.source_sha256,
        )
        report_provenance = (
            report.dataset_source_uri, report.dataset_source_license,
            report.dataset_source_revision, report.dataset_source_sha256,
        )
        if report_provenance != expected_provenance:
            raise ValueError("report dataset provenance does not match dataset")

        examples: list[ReviewedSFTExample] = []
        pairs: list[ReviewedPreferencePair] = []
        skipped_unverifiable = 0
        skipped_incomplete = 0
        seen_examples: set[str] = set()
        seen_pairs: set[str] = set()

        for result in report.cases:
            case = cases[result.case_id]
            for mode in selected_modes:
                response = (
                    result.baseline_response if mode == "baseline"
                    else result.augmented_response
                )
                if result.abstained and result.augmented_response is not None:
                    raise ValueError(f"abstained case {case.id!r} must not contain an augmented response")
                if not result.abstained and result.augmented_response is None:
                    raise ValueError(f"non-abstained case {case.id!r} must contain an augmented response")
                if response is None:
                    continue
                assessment = (
                    result.baseline_assessment if mode == "baseline"
                    else result.augmented_assessment
                )
                if not isinstance(assessment, FactualityAssessment):
                    raise TypeError("report assessments must be FactualityAssessment instances")
                record = store.get(case.id, response)
                if record is None:
                    raise ValueError(f"missing immutable review for {case.id!r}/{mode}")
                if allowed.get(record.assessed_by) != record.assessor_role:
                    raise ValueError(f"reviewer is not allowlisted for {case.id!r}/{mode}")
                if record.assessment != assessment:
                    raise ValueError(f"report assessment differs from immutable review for {case.id!r}/{mode}")
                if any(item.assessed_by != record.assessed_by for item in assessment.corrections):
                    raise ValueError(f"correction reviewer does not match immutable review for {case.id!r}/{mode}")
                if not assessment.supported_claims and not assessment.corrections:
                    skipped_unverifiable += 1
                    continue
                correction_claims = {item.correction for item in assessment.corrections}
                approved_targets = set(assessment.supported_claims) | correction_claims
                if (
                    not set(case.expected_claims).issubset(approved_targets)
                    or (
                        case.acceptable_answers
                        and not set(case.acceptable_answers).intersection(approved_targets)
                    )
                ):
                    skipped_unverifiable += 1
                    continue
                evidence_ids = sorted({
                    evidence_id
                    for claim in assessment.supported_claims
                    for evidence_id in (assessment.evidence_ids_by_claim or {}).get(claim, ())
                } | {
                    evidence_id
                    for correction in assessment.corrections
                    for evidence_id in correction.evidence_ids
                })
                if any(
                    not (assessment.evidence_ids_by_claim or {}).get(claim)
                    for claim in assessment.supported_claims
                ):
                    skipped_unverifiable += 1
                    continue

                target = response
                corrections_by_claim = {item.claim: item for item in assessment.corrections}
                if assessment.unverifiable_claims:
                    skipped_unverifiable += 1
                    continue
                if assessment.unsupported_claims:
                    if set(corrections_by_claim) != set(assessment.unsupported_claims):
                        skipped_incomplete += 1
                        continue
                    valid_corrections = True
                    for claim, correction in corrections_by_claim.items():
                        if not correction.evidence_ids:
                            valid_corrections = False
                            break
                        if response.count(claim) != 1:
                            valid_corrections = False
                            break
                    if not valid_corrections:
                        skipped_incomplete += 1
                        continue
                    for claim, correction in corrections_by_claim.items():
                        target = target.replace(claim, correction.correction, 1)
                    normalized_target = _normalize(target)
                    if any(_normalize(claim) in normalized_target for claim in assessment.unsupported_claims):
                        skipped_incomplete += 1
                        continue

                example_id = _digest(_canonical({
                    "case_id": case.id, "mode": mode,
                    "prompt": case.prompt, "target": target,
                    "response_sha256": record.response_sha256,
                }))
                if example_id not in seen_examples:
                    examples.append(ReviewedSFTExample(
                        example_id=example_id, case_id=case.id, mode=mode,
                        prompt=case.prompt, target=target,
                        evidence_ids=tuple(evidence_ids),
                        source_references=case.source_references,
                        reviewer_id=record.assessed_by,
                        reviewer_role=record.assessor_role,
                        response_sha256=record.response_sha256,
                    ))
                    seen_examples.add(example_id)
                if target != response:
                    pair_id = _digest(_canonical({
                        "case_id": case.id, "mode": mode,
                        "prompt": case.prompt, "chosen": target,
                        "rejected": response,
                        "response_sha256": record.response_sha256,
                    }))
                    if pair_id not in seen_pairs:
                        pairs.append(ReviewedPreferencePair(
                            pair_id=pair_id, case_id=case.id, mode=mode,
                            prompt=case.prompt, chosen=target, rejected=response,
                            evidence_ids=tuple(evidence_ids),
                            source_references=case.source_references,
                            reviewer_id=record.assessed_by,
                            reviewer_role=record.assessor_role,
                            response_sha256=record.response_sha256,
                        ))
                        seen_pairs.add(pair_id)

        examples.sort(key=lambda item: item.example_id)
        pairs.sort(key=lambda item: item.pair_id)
        payload = {
            "schema": "selfmemo.reviewed-training-dataset",
            "schema_version": 1,
            "dataset": {
                "name": dataset.name,
                "fingerprint_sha256": dataset_fingerprint(dataset),
                "source_uri": dataset.source_uri,
                "source_license": dataset.source_license,
                "source_revision": dataset.source_revision,
                "source_sha256": dataset.source_sha256,
            },
            "examples": [asdict(item) for item in examples],
            "preference_pairs": [asdict(item) for item in pairs],
            "skipped_unverifiable": skipped_unverifiable,
            "skipped_incomplete_corrections": skipped_incomplete,
        }
        return ReviewedTrainingDataset(
            examples=tuple(examples),
            preference_pairs=tuple(pairs),
            dataset_name=dataset.name,
            dataset_fingerprint_sha256=dataset_fingerprint(dataset),
            dataset_source_uri=dataset.source_uri,
            dataset_source_license=dataset.source_license,
            dataset_source_revision=dataset.source_revision,
            dataset_source_sha256=dataset.source_sha256,
            dataset_sha256=_digest(_canonical(payload)),
            skipped_unverifiable=skipped_unverifiable,
            skipped_incomplete_corrections=skipped_incomplete,
        )
