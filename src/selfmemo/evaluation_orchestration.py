"""Deterministic orchestration of reproducible factuality evaluation artifacts."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Mapping

from .factuality_gate import (
    FactualityEvaluationPlan,
    FactualityGateArtifact,
    FactualityQualityGate,
)
from .generation_learning import FactualityDataset, FactualityEvaluationReport
from .holdout_evaluation import HoldoutEvaluationManifest
from .paired_evaluation import PairedEvaluationArtifact, PairedReviewManifest
from .reproducible_evaluation import ReproducibleFactualityRun, dataset_fingerprint
from .runtime_manifest import ModelRuntimeManifest
from .training_artifact_manifest import TrainingArtifactManifest
from .training_data import ReviewedTrainingDataset


def _canonical(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def _digest(value: object) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _response_digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class FactualityEvaluationBundle:
    """Integrity envelope joining the run, predeclared plan, reviews and gate."""

    manifest: Mapping[str, object]
    gate_artifact: FactualityGateArtifact
    bundle_sha256: str

    @classmethod
    def create(
        cls,
        dataset: FactualityDataset,
        report: FactualityEvaluationReport,
        run: ReproducibleFactualityRun,
        plan: FactualityEvaluationPlan,
        quality_gate: FactualityQualityGate,
        *,
        baseline_review_queue: str,
        augmented_review_queue: str | None,
        paired_artifact: PairedEvaluationArtifact | None = None,
        paired_review_manifest: PairedReviewManifest | None = None,
        training_dataset: ReviewedTrainingDataset | None = None,
        holdout_manifest: HoldoutEvaluationManifest | None = None,
        training_artifact: TrainingArtifactManifest | None = None,
        evaluation_runtime: ModelRuntimeManifest | None = None,
    ) -> "FactualityEvaluationBundle":
        if not isinstance(dataset, FactualityDataset):
            raise TypeError("dataset must be a FactualityDataset")
        if not isinstance(report, FactualityEvaluationReport):
            raise TypeError("report must be a FactualityEvaluationReport")
        if not isinstance(run, ReproducibleFactualityRun) or not run.verify():
            raise ValueError("a valid reproducible evaluation run is required")
        if not isinstance(plan, FactualityEvaluationPlan) or not plan.verify():
            raise ValueError("a valid predeclared evaluation plan is required")
        if not isinstance(quality_gate, FactualityQualityGate):
            raise TypeError("quality_gate must be a FactualityQualityGate")
        if run.report != report.to_dict():
            raise ValueError("reproducible run does not bind the supplied report")
        if plan.dataset_fingerprint_sha256 != dataset_fingerprint(dataset):
            raise ValueError("evaluation plan does not bind the supplied dataset")
        if run.manifest.get("evaluation_plan_sha256") != plan.plan_sha256:
            raise ValueError("reproducible run does not bind the supplied plan")
        if run.manifest.get("code_revision") != plan.code_revision:
            raise ValueError("run and plan code revisions differ")
        if run.manifest.get("runtime_manifest_sha256") != plan.runtime_manifest_sha256:
            raise ValueError("run and plan runtime manifests differ")

        has_abstentions = any(item.abstained for item in report.cases)
        if (paired_artifact is None) != (paired_review_manifest is None):
            raise ValueError("paired output and paired review manifests must be supplied together")
        paired_digest = None
        paired_review_digest = None
        if paired_artifact is not None:
            if has_abstentions:
                raise ValueError(
                    "paired holdout artifacts require a non-abstained response for every case; "
                    "use the review-backed gate path for abstention-containing runs"
                )
            if not isinstance(paired_artifact, PairedEvaluationArtifact) or not paired_artifact.verify():
                raise ValueError("paired evaluation artifact is invalid")
            if not isinstance(paired_review_manifest, PairedReviewManifest):
                raise TypeError("paired_review_manifest must be a PairedReviewManifest")
            if not isinstance(training_dataset, ReviewedTrainingDataset):
                raise TypeError("training_dataset is required with paired artifacts")
            if not isinstance(holdout_manifest, HoldoutEvaluationManifest):
                raise TypeError("holdout_manifest is required with paired artifacts")
            if not isinstance(training_artifact, TrainingArtifactManifest):
                raise TypeError("training_artifact is required with paired artifacts")
            if not isinstance(evaluation_runtime, ModelRuntimeManifest):
                raise TypeError("evaluation_runtime is required with paired artifacts")
            expected_baseline = {
                item.case_id: item.baseline_response for item in report.cases
            }
            expected_augmented = {
                item.case_id: item.augmented_response for item in report.cases
            }
            if not paired_artifact.verify_inputs(
                training_dataset, dataset, holdout_manifest, training_artifact,
                evaluation_runtime, expected_baseline, expected_augmented,
            ):
                raise ValueError("paired artifact inputs do not match supplied training and runtime manifests")
            if not paired_review_manifest.verify_artifact(paired_artifact):
                raise ValueError("paired review manifest does not cover the paired artifact")
            manifest = paired_artifact.manifest
            if manifest.get("dataset_fingerprint_sha256") != dataset_fingerprint(dataset):
                raise ValueError("paired artifact dataset differs from evaluation dataset")
            if manifest.get("code_revision") != plan.code_revision:
                raise ValueError("paired artifact code revision differs from evaluation plan")
            if manifest.get("evaluation_runtime_manifest_sha256") != plan.runtime_manifest_sha256:
                raise ValueError("paired artifact runtime differs from evaluation plan")
            expected_pairs = sorted(
                [
                    {
                        "case_id": item.case_id,
                        "baseline_response_sha256": _response_digest(item.baseline_response),
                        "augmented_response_sha256": _response_digest(item.augmented_response),
                    }
                    for item in report.cases
                    if isinstance(item.baseline_response, str)
                    and isinstance(item.augmented_response, str)
                ],
                key=lambda item: item["case_id"],
            )
            if manifest.get("response_pairs") != expected_pairs:
                raise ValueError("paired artifact responses do not match the reproducible report")
            paired_digest = paired_artifact.manifest_sha256
            paired_review_digest = paired_review_manifest.manifest_sha256

        gate_artifact = quality_gate.evaluate(
            dataset,
            report,
            run,
            plan,
            baseline_review_queue=baseline_review_queue,
            augmented_review_queue=augmented_review_queue,
        )
        if not isinstance(gate_artifact, FactualityGateArtifact) or not gate_artifact.verify():
            raise ValueError("factuality quality gate returned an invalid artifact")

        payload: dict[str, object] = {
            "schema": "selfmemo.factuality-evaluation-bundle",
            "schema_version": 1,
            "dataset_fingerprint_sha256": dataset_fingerprint(dataset),
            "evaluation_run_sha256": run.run_sha256,
            "evaluation_plan_sha256": plan.plan_sha256,
            "code_revision": plan.code_revision,
            "runtime_manifest_sha256": plan.runtime_manifest_sha256,
            "paired_evaluation_manifest_sha256": paired_digest,
            "paired_review_manifest_sha256": paired_review_digest,
            "factuality_gate_sha256": gate_artifact.gate_sha256,
            "factuality_gate_passed": gate_artifact.passed,
            "abstained_case_count": sum(1 for item in report.cases if item.abstained),
        }
        result = cls(payload, gate_artifact, _digest(payload))
        if not result.verify():
            raise ValueError("created factuality evaluation bundle failed self-verification")
        return result

    def verify(self) -> bool:
        try:
            required = {
                "schema", "schema_version", "dataset_fingerprint_sha256",
                "evaluation_run_sha256", "evaluation_plan_sha256", "code_revision",
                "runtime_manifest_sha256", "paired_evaluation_manifest_sha256",
                "paired_review_manifest_sha256", "factuality_gate_sha256",
                "factuality_gate_passed", "abstained_case_count",
            }
            if set(self.manifest) != required:
                return False
            if self.manifest.get("schema") != "selfmemo.factuality-evaluation-bundle":
                return False
            if self.manifest.get("schema_version") != 1:
                return False
            for field in (
                "dataset_fingerprint_sha256", "evaluation_run_sha256",
                "evaluation_plan_sha256", "factuality_gate_sha256",
            ):
                value = self.manifest.get(field)
                if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                    return False
            runtime = self.manifest.get("runtime_manifest_sha256")
            if runtime is not None and (
                not isinstance(runtime, str) or len(runtime) != 64
                or any(c not in "0123456789abcdef" for c in runtime)
            ):
                return False
            paired = self.manifest.get("paired_evaluation_manifest_sha256")
            paired_review = self.manifest.get("paired_review_manifest_sha256")
            if (paired is None) != (paired_review is None):
                return False
            for value in (paired, paired_review):
                if value is not None and (
                    not isinstance(value, str) or len(value) != 64
                    or any(c not in "0123456789abcdef" for c in value)
                ):
                    return False
            revision = self.manifest.get("code_revision")
            if not isinstance(revision, str) or not revision or any(c not in "0123456789abcdef" for c in revision):
                return False
            abstentions = self.manifest.get("abstained_case_count")
            if isinstance(abstentions, bool) or not isinstance(abstentions, int) or abstentions < 0:
                return False
            if not isinstance(self.manifest.get("factuality_gate_passed"), bool):
                return False
            return (
                self.gate_artifact.verify()
                and self.gate_artifact.gate_sha256 == self.manifest.get("factuality_gate_sha256")
                and self.gate_artifact.passed == self.manifest.get("factuality_gate_passed")
                and self.gate_artifact.evaluation_run_sha256 == self.manifest.get("evaluation_run_sha256")
                and self.gate_artifact.evaluation_plan_sha256 == self.manifest.get("evaluation_plan_sha256")
                and self.gate_artifact.dataset_fingerprint_sha256 == self.manifest.get("dataset_fingerprint_sha256")
                and self.gate_artifact.runtime_manifest_sha256 == self.manifest.get("runtime_manifest_sha256")
                and _digest(self.manifest) == self.bundle_sha256
            )
        except (TypeError, ValueError, OverflowError):
            return False

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "selfmemo.factuality-evaluation-bundle",
            "schema_version": 1,
            "manifest": json.loads(_canonical(self.manifest)),
            "gate_artifact": json.loads(_canonical(self.gate_artifact.to_dict())),
            "integrity": {"bundle_sha256": self.bundle_sha256},
        }

    def to_json(self, *, indent: int = 2) -> str:
        if isinstance(indent, bool) or not isinstance(indent, int) or indent < 0:
            raise ValueError("indent must be a non-negative integer")
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True,
                          indent=indent, allow_nan=False)
