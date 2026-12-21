"""Deterministic provenance and integrity envelope for factuality evaluations."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from typing import Mapping

from .generation_learning import FactualityDataset, FactualityEvaluationReport, FactualityEvaluator


def _required_text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _canonical_json(value: object) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False,
    )


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def dataset_fingerprint(dataset: FactualityDataset) -> str:
    """Fingerprint the complete ordered dataset, including labels and provenance."""
    if not isinstance(dataset, FactualityDataset):
        raise TypeError("dataset must be a FactualityDataset")
    payload = {
        "name": dataset.name,
        "source_uri": dataset.source_uri,
        "source_license": dataset.source_license,
        "source_revision": dataset.source_revision,
        "source_sha256": dataset.source_sha256,
        "cases": [
            {
                "id": case.id,
                "prompt": case.prompt,
                "expected_claims": list(case.expected_claims),
                "known_unsupported_claims": list(case.known_unsupported_claims),
                "known_unverifiable_claims": list(case.known_unverifiable_claims),
                "acceptable_answers": list(case.acceptable_answers),
                "source_references": list(case.source_references),
                "category": case.category,
            }
            for case in dataset.cases
        ],
    }
    return _sha256(_canonical_json(payload))


@dataclass(frozen=True, slots=True)
class ReproducibleFactualityRun:
    """A report plus the provenance needed to identify and integrity-check its run.

    This envelope does not prove that a reviewer is qualified or that labels are
    true. It records the assessment provenance asserted by the caller.
    """

    manifest: Mapping[str, object]
    report: Mapping[str, object]
    run_sha256: str
    report_sha256: str

    @classmethod
    def create(
        cls,
        dataset: FactualityDataset,
        report: FactualityEvaluationReport,
        *,
        code_revision: str,
        assessor_id: str,
        assessment_source: str,
        assessment_revision: str,
        evaluation_plan_sha256: str | None = None,
        runtime_manifest_sha256: str | None = None,
    ) -> "ReproducibleFactualityRun":
        if not isinstance(dataset, FactualityDataset):
            raise TypeError("dataset must be a FactualityDataset")
        if not isinstance(report, FactualityEvaluationReport):
            raise TypeError("report must be a FactualityEvaluationReport")
        revision = _required_text(code_revision, "code_revision")
        if not re.fullmatch(r"[0-9a-fA-F]{7,64}", revision):
            raise ValueError("code_revision must be a 7-64 character hexadecimal Git revision")
        assessor = _required_text(assessor_id, "assessor_id")
        source = _required_text(assessment_source, "assessment_source")
        assessment_rev = _required_text(assessment_revision, "assessment_revision")
        plan_digest = None
        if evaluation_plan_sha256 is not None:
            if not isinstance(evaluation_plan_sha256, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", evaluation_plan_sha256):
                raise ValueError("evaluation_plan_sha256 must be a 64-character hexadecimal digest")
            plan_digest = evaluation_plan_sha256.lower()
        runtime_digest = None
        if runtime_manifest_sha256 is not None:
            if not isinstance(runtime_manifest_sha256, str) or not re.fullmatch(r\"[0-9a-fA-F]{64}\", runtime_manifest_sha256):
                raise ValueError(\"runtime_manifest_sha256 must be a 64-character hexadecimal digest\")
            runtime_digest = runtime_manifest_sha256.lower()
        if report.dataset_name != dataset.name:
            raise ValueError("report dataset name does not match the supplied dataset")
        expected_ids = [case.id for case in dataset.cases]
        reported_ids = [item.case_id for item in report.cases]
        if reported_ids != expected_ids:
            raise ValueError("report case IDs/order do not match the supplied dataset")
        if report.baseline.case_count != len(dataset.cases) or report.augmented.case_count != len(dataset.cases):
            raise ValueError("report metric denominators do not match the supplied dataset")
        expected_baseline = FactualityEvaluator._metrics(
            dataset, [item.baseline_assessment for item in report.cases], 0
        )
        expected_augmented = FactualityEvaluator._metrics(
            dataset,
            [item.augmented_assessment for item in report.cases],
            sum(1 for item in report.cases if item.abstained),
        )
        if report.baseline != expected_baseline or report.augmented != expected_augmented:
            raise ValueError("report metrics do not match its case assessments and dataset labels")
        if any(
            not isinstance(item.baseline_response, str)
            or (item.abstained and item.augmented_response is not None)
            or (not item.abstained and not isinstance(item.augmented_response, str))
            for item in report.cases
        ):
            raise ValueError("report response/abstention state is inconsistent")
        if any(item.feedback_experience_id or item.feedback_id for item in report.cases):
            raise ValueError("reproducible evaluation must not persist feedback during the run")

        report_payload = report.to_dict()
        report_json = _canonical_json(report_payload)
        report_digest = _sha256(report_json)
        baseline_models = sorted({
            f"{item.baseline_provider}/{item.baseline_model}" for item in report.cases
        })
        augmented_models = sorted({
            f"{item.augmented_provider}/{item.augmented_model}"
            for item in report.cases
            if item.augmented_provider is not None and item.augmented_model is not None
        })
        manifest: dict[str, object] = {
            "schema_version": 1,
            "dataset": {
                "name": dataset.name,
                "fingerprint_sha256": dataset_fingerprint(dataset),
                "source_uri": dataset.source_uri,
                "source_license": dataset.source_license,
                "source_revision": dataset.source_revision,
                "source_sha256": dataset.source_sha256,
                "case_count": len(dataset.cases),
            },
            "code_revision": revision.lower(),
            "evaluation_plan_sha256": plan_digest,
            "runtime_manifest_sha256": runtime_digest,
            "generation": {
                "config": dict(report.generation_config or {}),
                "baseline_provider_models": baseline_models,
                "augmented_provider_models": augmented_models,
            },
            "assessment": {
                "assessor_id": assessor,
                "source": source,
                "revision": assessment_rev,
                "provenance_is_caller_asserted": True,
            },
            "outputs": {
                "case_response_sha256": [
                    {
                        "case_id": item.case_id,
                        "baseline": _sha256(item.baseline_response),
                        "augmented": (
                            _sha256(item.augmented_response)
                            if item.augmented_response is not None else None
                        ),
                        "abstained": item.abstained,
                    }
                    for item in report.cases
                ],
                "report_sha256": report_digest,
            },
        }
        run_digest = _sha256(_canonical_json(manifest))
        return cls(
            manifest=manifest,
            report=report_payload,
            run_sha256=run_digest,
            report_sha256=report_digest,
        )

    def verify(self) -> bool:
        """Verify report, response, and manifest digests; return False on tampering."""
        report_json = _canonical_json(self.report)
        report_digest = _sha256(report_json)
        if report_digest != self.report_sha256:
            return False
        runtime_digest = self.manifest.get("runtime_manifest_sha256")
        if runtime_digest is not None and (
            not isinstance(runtime_digest, str)
            or not re.fullmatch(r"[0-9a-f]{64}", runtime_digest)
        ):
            return False
        outputs = self.manifest.get("outputs")
        if not isinstance(outputs, Mapping):
            return False
        if outputs.get("report_sha256") != report_digest:
            return False
        case_hashes = outputs.get("case_response_sha256")
        cases = self.report.get("cases")
        if not isinstance(case_hashes, list) or not isinstance(cases, list):
            return False
        if len(case_hashes) != len(cases):
            return False
        for case, hashes in zip(cases, case_hashes):
            if not isinstance(case, Mapping) or not isinstance(hashes, Mapping):
                return False
            if case.get("case_id") != hashes.get("case_id"):
                return False
            baseline = case.get("baseline_response")
            augmented = case.get("augmented_response")
            if not isinstance(baseline, str) or hashes.get("baseline") != _sha256(baseline):
                return False
            expected_augmented = _sha256(augmented) if isinstance(augmented, str) else None
            if hashes.get("augmented") != expected_augmented:
                return False
            if case.get("abstained") != hashes.get("abstained"):
                return False
        return _sha256(_canonical_json(self.manifest)) == self.run_sha256

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "selfmemo.factuality-evaluation-run",
            "schema_version": 1,
            "manifest": dict(self.manifest),
            "report": dict(self.report),
            "integrity": {
                "run_sha256": self.run_sha256,
                "report_sha256": self.report_sha256,
            },
        }

    def to_json(self, *, indent: int = 2) -> str:
        if isinstance(indent, bool) or not isinstance(indent, int) or indent < 0:
            raise ValueError("indent must be a non-negative integer")
        return json.dumps(
            self.to_dict(), ensure_ascii=False, sort_keys=True,
            indent=indent, allow_nan=False,
        )
