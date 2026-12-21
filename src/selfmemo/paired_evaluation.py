"""Deterministic paired-output and reviewed-ledger bindings for holdout evaluation."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import re
from typing import Mapping

from .generation_learning import FactualityDataset
from .holdout_evaluation import HoldoutEvaluationManifest
from .reproducible_evaluation import dataset_fingerprint
from .review_workflow import ReviewedAssessmentWorkflow
from .runtime_manifest import ModelRuntimeManifest
from .training_artifact_manifest import TrainingArtifactManifest
from .training_data import ReviewedTrainingDataset


_SHA256 = re.compile(r"[0-9a-f]{64}")
_REVISION = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")


def _canonical(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def _digest(value: object) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _response_hash(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty response string")
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _response_pairs(
    dataset: FactualityDataset,
    baseline: Mapping[str, str],
    augmented: Mapping[str, str],
) -> list[dict[str, str]]:
    if not isinstance(baseline, Mapping) or not isinstance(augmented, Mapping):
        raise TypeError("baseline and augmented responses must be mappings")
    expected = {case.id for case in dataset.cases}
    if set(baseline) != expected or set(augmented) != expected:
        raise ValueError("each response mapping must contain exactly one entry per holdout case")
    return [
        {
            "case_id": case.id,
            "baseline_response_sha256": _response_hash(
                baseline[case.id], f"baseline response for {case.id!r}"
            ),
            "augmented_response_sha256": _response_hash(
                augmented[case.id], f"augmented response for {case.id!r}"
            ),
        }
        for case in sorted(dataset.cases, key=lambda item: item.id)
    ]


@dataclass(frozen=True, slots=True)
class PairedEvaluationArtifact:
    """Content-addressed baseline/adapter output identities for a fixed holdout."""

    manifest: Mapping[str, object]
    manifest_sha256: str

    @classmethod
    def create(
        cls,
        training_dataset: ReviewedTrainingDataset,
        dataset: FactualityDataset,
        holdout_manifest: HoldoutEvaluationManifest,
        training_artifact: TrainingArtifactManifest,
        evaluation_runtime: ModelRuntimeManifest,
        baseline_responses: Mapping[str, str],
        augmented_responses: Mapping[str, str],
    ) -> "PairedEvaluationArtifact":
        if not isinstance(dataset, FactualityDataset):
            raise TypeError("dataset must be a FactualityDataset")
        if not isinstance(holdout_manifest, HoldoutEvaluationManifest) or not holdout_manifest.verify():
            raise ValueError("a valid holdout evaluation manifest is required")
        if not holdout_manifest.verify_datasets(
            training_dataset, dataset, training_artifact, evaluation_runtime
        ):
            raise ValueError("holdout manifest does not bind the supplied evaluation inputs")
        pairs = _response_pairs(dataset, baseline_responses, augmented_responses)
        payload: dict[str, object] = {
            "schema": "selfmemo.paired-evaluation-artifact",
            "schema_version": 1,
            "dataset_fingerprint_sha256": dataset_fingerprint(dataset),
            "holdout_manifest_sha256": holdout_manifest.manifest_sha256,
            "training_artifact_manifest_sha256": training_artifact.manifest_sha256,
            "evaluation_runtime_manifest_sha256": evaluation_runtime.manifest_sha256,
            "code_revision": holdout_manifest.manifest["code_revision"],
            "case_count": len(dataset.cases),
            "response_pairs": pairs,
        }
        result = cls(payload, _digest(payload))
        if not result.verify():
            raise ValueError("created paired evaluation artifact failed self-verification")
        return result

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "PairedEvaluationArtifact":
        if not isinstance(payload, Mapping) or set(payload) != {
            "schema", "schema_version", "manifest", "integrity"
        }:
            raise ValueError("paired evaluation envelope has unexpected fields")
        if payload.get("schema") != "selfmemo.paired-evaluation-artifact" or payload.get("schema_version") != 1:
            raise ValueError("unsupported paired evaluation schema")
        manifest, integrity = payload.get("manifest"), payload.get("integrity")
        if not isinstance(manifest, Mapping) or not isinstance(integrity, Mapping):
            raise ValueError("paired evaluation envelope is incomplete")
        if set(integrity) != {"manifest_sha256"}:
            raise ValueError("paired evaluation integrity has unexpected fields")
        digest = integrity.get("manifest_sha256")
        if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
            raise ValueError("manifest_sha256 must be a lowercase SHA-256 digest")
        result = cls(dict(manifest), digest)
        if not result.verify():
            raise ValueError("paired evaluation artifact failed verification")
        return result

    def verify(self) -> bool:
        try:
            if set(self.manifest) != {
                "schema", "schema_version", "dataset_fingerprint_sha256",
                "holdout_manifest_sha256", "training_artifact_manifest_sha256",
                "evaluation_runtime_manifest_sha256", "code_revision",
                "case_count", "response_pairs",
            }:
                return False
            if self.manifest.get("schema") != "selfmemo.paired-evaluation-artifact":
                return False
            if self.manifest.get("schema_version") != 1:
                return False
            for field in (
                "dataset_fingerprint_sha256", "holdout_manifest_sha256",
                "training_artifact_manifest_sha256", "evaluation_runtime_manifest_sha256",
            ):
                value = self.manifest.get(field)
                if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
                    return False
            revision = self.manifest.get("code_revision")
            if not isinstance(revision, str) or _REVISION.fullmatch(revision) is None:
                return False
            count = self.manifest.get("case_count")
            pairs = self.manifest.get("response_pairs")
            if isinstance(count, bool) or not isinstance(count, int) or count < 1:
                return False
            if not isinstance(pairs, list) or len(pairs) != count:
                return False
            ids: list[str] = []
            for pair in pairs:
                if not isinstance(pair, Mapping) or set(pair) != {
                    "case_id", "baseline_response_sha256", "augmented_response_sha256"
                }:
                    return False
                case_id = pair.get("case_id")
                if not isinstance(case_id, str) or not case_id.strip():
                    return False
                ids.append(case_id)
                for field in ("baseline_response_sha256", "augmented_response_sha256"):
                    value = pair.get(field)
                    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
                        return False
            if ids != sorted(set(ids)):
                return False
            return _digest(self.manifest) == self.manifest_sha256
        except (TypeError, ValueError, OverflowError):
            return False

    def verify_inputs(
        self,
        training_dataset: ReviewedTrainingDataset,
        dataset: FactualityDataset,
        holdout_manifest: HoldoutEvaluationManifest,
        training_artifact: TrainingArtifactManifest,
        evaluation_runtime: ModelRuntimeManifest,
        baseline_responses: Mapping[str, str],
        augmented_responses: Mapping[str, str],
    ) -> bool:
        if not self.verify():
            return False
        try:
            if not holdout_manifest.verify_datasets(
                training_dataset, dataset, training_artifact, evaluation_runtime
            ):
                return False
            pairs = _response_pairs(dataset, baseline_responses, augmented_responses)
            return (
                self.manifest.get("dataset_fingerprint_sha256") == dataset_fingerprint(dataset)
                and self.manifest.get("holdout_manifest_sha256") == holdout_manifest.manifest_sha256
                and self.manifest.get("training_artifact_manifest_sha256") == training_artifact.manifest_sha256
                and self.manifest.get("evaluation_runtime_manifest_sha256") == evaluation_runtime.manifest_sha256
                and self.manifest.get("code_revision") == holdout_manifest.manifest.get("code_revision")
                and self.manifest.get("response_pairs") == pairs
            )
        except (AttributeError, TypeError, ValueError):
            return False

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "selfmemo.paired-evaluation-artifact",
            "schema_version": 1,
            "manifest": json.loads(_canonical(self.manifest)),
            "integrity": {"manifest_sha256": self.manifest_sha256},
        }

    def to_json(self, *, indent: int = 2) -> str:
        if isinstance(indent, bool) or not isinstance(indent, int) or indent < 0:
            raise ValueError("indent must be a non-negative integer")
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True,
                          indent=indent, allow_nan=False)


@dataclass(frozen=True, slots=True)
class PairedReviewManifest:
    """Immutable snapshot binding every paired response hash to its ledger review."""

    manifest: Mapping[str, object]
    manifest_sha256: str

    @classmethod
    def create(
        cls,
        artifact: PairedEvaluationArtifact,
        baseline_responses: Mapping[str, str],
        augmented_responses: Mapping[str, str],
        workflow: ReviewedAssessmentWorkflow,
        *,
        required_role: str | None = None,
    ) -> "PairedReviewManifest":
        if not isinstance(artifact, PairedEvaluationArtifact) or not artifact.verify():
            raise ValueError("a valid paired evaluation artifact is required")
        if not isinstance(workflow, ReviewedAssessmentWorkflow):
            raise TypeError("workflow must be a ReviewedAssessmentWorkflow")
        pairs = artifact.manifest["response_pairs"]
        records = []
        missing = []
        for pair in pairs:
            case_id = pair["case_id"]
            for mode, responses, field in (
                ("baseline", baseline_responses, "baseline_response_sha256"),
                ("augmented", augmented_responses, "augmented_response_sha256"),
            ):
                response_hash = pair[field]
                response = responses.get(case_id) if isinstance(responses, Mapping) else None
                if _response_hash(response, f"{mode} response for {case_id!r}") != response_hash:
                    raise ValueError("responses do not match the paired evaluation artifact")
                record = workflow.store.get(case_id, response)
                if record is None:
                    missing.append({"case_id": case_id, "mode": mode,
                                    "response_sha256": response_hash})
                    continue
                registered_role = workflow.reviewer_roles.get(record.assessed_by)
                if registered_role is None or registered_role != record.assessor_role:
                    raise ValueError("review ledger contains an unregistered or role-mismatched reviewer")
                if required_role is not None and registered_role != required_role:
                    raise ValueError("review ledger contains a reviewer without the required role")
                records.append({
                    "case_id": case_id,
                    "mode": mode,
                    "response_sha256": response_hash,
                    "assessed_by": record.assessed_by,
                    "assessor_role": record.assessor_role,
                    "record_sha256": _digest({
                        "case_id": record.case_id,
                        "response_sha256": record.response_sha256,
                        "assessed_by": record.assessed_by,
                        "assessor_role": record.assessor_role,
                        "rationale": record.rationale,
                        "assessment": asdict(record.assessment),
                        "created_at": record.created_at,
                    }),
                })
        if missing:
            raise ValueError(f"review ledger is incomplete: {len(missing)} paired responses are unreviewed")
        payload: dict[str, object] = {
            "schema": "selfmemo.paired-review-manifest",
            "schema_version": 1,
            "paired_evaluation_manifest_sha256": artifact.manifest_sha256,
            "review_count": len(records),
            "reviews": sorted(records, key=lambda item: (item["case_id"], item["mode"])),
            "reviewer_identity_note": (
                "Reviewer IDs and roles are asserted ledger metadata; this manifest "
                "does not authenticate identity, qualification, or independence."
            ),
        }
        result = cls(payload, _digest(payload))
        if not result.verify():
            raise ValueError("created paired review manifest failed self-verification")
        return result

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "PairedReviewManifest":
        if not isinstance(payload, Mapping) or set(payload) != {
            "schema", "schema_version", "manifest", "integrity"
        }:
            raise ValueError("paired review envelope has unexpected fields")
        if payload.get("schema") != "selfmemo.paired-review-manifest" or payload.get("schema_version") != 1:
            raise ValueError("unsupported paired review schema")
        manifest, integrity = payload.get("manifest"), payload.get("integrity")
        if not isinstance(manifest, Mapping) or not isinstance(integrity, Mapping):
            raise ValueError("paired review envelope is incomplete")
        if set(integrity) != {"manifest_sha256"}:
            raise ValueError("paired review integrity has unexpected fields")
        digest = integrity.get("manifest_sha256")
        if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
            raise ValueError("manifest_sha256 must be a lowercase SHA-256 digest")
        result = cls(dict(manifest), digest)
        if not result.verify():
            raise ValueError("paired review manifest failed verification")
        return result

    def verify(self) -> bool:
        try:
            if set(self.manifest) != {
                "schema", "schema_version", "paired_evaluation_manifest_sha256",
                "review_count", "reviews", "reviewer_identity_note",
            }:
                return False
            if self.manifest.get("schema") != "selfmemo.paired-review-manifest" or self.manifest.get("schema_version") != 1:
                return False
            digest = self.manifest.get("paired_evaluation_manifest_sha256")
            reviews = self.manifest.get("reviews")
            count = self.manifest.get("review_count")
            if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
                return False
            if isinstance(count, bool) or not isinstance(count, int) or count < 1 or not isinstance(reviews, list) or count != len(reviews):
                return False
            keys = []
            for item in reviews:
                if not isinstance(item, Mapping) or set(item) != {
                    "case_id", "mode", "response_sha256", "assessed_by",
                    "assessor_role", "record_sha256",
                }:
                    return False
                if item.get("mode") not in {"baseline", "augmented"}:
                    return False
                for field in ("case_id", "assessed_by", "assessor_role"):
                    if not isinstance(item.get(field), str) or not item[field].strip():
                        return False
                for field in ("response_sha256", "record_sha256"):
                    value = item.get(field)
                    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
                        return False
                keys.append((item["case_id"], item["mode"]))
            if keys != sorted(set(keys)):
                return False
            note = self.manifest.get("reviewer_identity_note")
            return isinstance(note, str) and bool(note.strip()) and _digest(self.manifest) == self.manifest_sha256
        except (TypeError, ValueError, OverflowError):
            return False

    def verify_artifact(self, artifact: PairedEvaluationArtifact) -> bool:
        if not self.verify() or not isinstance(artifact, PairedEvaluationArtifact) or not artifact.verify():
            return False
        if self.manifest.get("paired_evaluation_manifest_sha256") != artifact.manifest_sha256:
            return False
        expected = set()
        for pair in artifact.manifest["response_pairs"]:
            expected.add((pair["case_id"], "baseline", pair["baseline_response_sha256"]))
            expected.add((pair["case_id"], "augmented", pair["augmented_response_sha256"]))
        actual = {
            (item["case_id"], item["mode"], item["response_sha256"])
            for item in self.manifest["reviews"]
        }
        return actual == expected

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "selfmemo.paired-review-manifest",
            "schema_version": 1,
            "manifest": json.loads(_canonical(self.manifest)),
            "integrity": {"manifest_sha256": self.manifest_sha256},
        }

    def to_json(self, *, indent: int = 2) -> str:
        if isinstance(indent, bool) or not isinstance(indent, int) or indent < 0:
            raise ValueError("indent must be a non-negative integer")
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True,
                          indent=indent, allow_nan=False)
