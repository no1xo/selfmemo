"""Leakage-resistant holdout evaluation bindings for trained adapters.

This module creates an immutable evaluation plan that binds a reviewed
training corpus, a disjoint factuality holdout, the exact adapter artifact,
and the evaluation runtime/configuration. It does not run inference or score
model outputs; independent factuality assessment remains a separate gate.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from typing import Mapping

from .generation_learning import FactualityDataset
from .reproducible_evaluation import dataset_fingerprint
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


def _training_case_ids(dataset: ReviewedTrainingDataset) -> set[str]:
    return (
        {item.case_id for item in dataset.examples}
        | {item.case_id for item in dataset.preference_pairs}
    )


@dataclass(frozen=True, slots=True)
class HoldoutEvaluationManifest:
    """Content-addressed proof of dataset separation and evaluation inputs."""

    manifest: Mapping[str, object]
    manifest_sha256: str

    @classmethod
    def create(
        cls,
        training_dataset: ReviewedTrainingDataset,
        holdout_dataset: FactualityDataset,
        training_artifact: TrainingArtifactManifest,
        evaluation_runtime: ModelRuntimeManifest,
        *,
        code_revision: str,
        evaluation_config: Mapping[str, object],
    ) -> "HoldoutEvaluationManifest":
        if not isinstance(training_dataset, ReviewedTrainingDataset) or not training_dataset.verify():
            raise ValueError("training_dataset must be an intact reviewed training corpus")
        if not isinstance(holdout_dataset, FactualityDataset):
            raise TypeError("holdout_dataset must be a FactualityDataset")
        if not holdout_dataset.cases:
            raise ValueError("holdout_dataset must contain at least one case")
        if not isinstance(training_artifact, TrainingArtifactManifest) or not training_artifact.verify():
            raise ValueError("training_artifact must be an intact training artifact manifest")
        if not isinstance(evaluation_runtime, ModelRuntimeManifest) or not evaluation_runtime.verify():
            raise ValueError("evaluation_runtime must be an intact model/runtime manifest")
        if not isinstance(code_revision, str) or _REVISION.fullmatch(code_revision) is None:
            raise ValueError("code_revision must be a full 40- or 64-character hexadecimal revision")
        if not isinstance(evaluation_config, Mapping):
            raise TypeError("evaluation_config must be a mapping")
        config = dict(evaluation_config)
        _canonical(config)

        training_ids = _training_case_ids(training_dataset)
        holdout_ids = {case.id for case in holdout_dataset.cases}
        overlap = training_ids & holdout_ids
        if overlap:
            raise ValueError(
                "holdout contains case IDs present in the training corpus: "
                + ", ".join(sorted(overlap)[:5])
            )

        training_binding = training_artifact.manifest.get("dataset")
        if not isinstance(training_binding, Mapping):
            raise ValueError("training artifact has no dataset binding")
        if training_binding.get("sha256") != training_dataset.dataset_sha256:
            raise ValueError("training artifact does not bind the supplied training dataset")

        payload: dict[str, object] = {
            "schema": "selfmemo.holdout-evaluation-manifest",
            "schema_version": 1,
            "training_dataset_sha256": training_dataset.dataset_sha256,
            "training_case_ids_sha256": _digest(sorted(training_ids)),
            "holdout_dataset": {
                "name": holdout_dataset.name,
                "fingerprint_sha256": dataset_fingerprint(holdout_dataset),
                "case_count": len(holdout_dataset.cases),
                "case_ids_sha256": _digest(sorted(holdout_ids)),
                "source_uri": holdout_dataset.source_uri,
                "source_license": holdout_dataset.source_license,
                "source_revision": holdout_dataset.source_revision,
                "source_sha256": holdout_dataset.source_sha256,
            },
            "training_artifact_manifest_sha256": training_artifact.manifest_sha256,
            "evaluation_runtime_manifest_sha256": evaluation_runtime.manifest_sha256,
            "code_revision": code_revision,
            "evaluation_config": config,
        }
        result = cls(payload, _digest(payload))
        if not result.verify():
            raise ValueError("created holdout evaluation manifest failed self-verification")
        return result

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "HoldoutEvaluationManifest":
        if not isinstance(payload, Mapping) or set(payload) != {
            "schema", "schema_version", "manifest", "integrity"
        }:
            raise ValueError("holdout manifest envelope has unexpected fields")
        if payload.get("schema") != "selfmemo.holdout-evaluation-manifest" or payload.get("schema_version") != 1:
            raise ValueError("unsupported holdout manifest schema")
        manifest, integrity = payload.get("manifest"), payload.get("integrity")
        if not isinstance(manifest, Mapping) or not isinstance(integrity, Mapping) or set(integrity) != {"manifest_sha256"}:
            raise ValueError("holdout manifest is missing integrity metadata")
        digest = integrity.get("manifest_sha256")
        if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
            raise ValueError("manifest_sha256 must be a lowercase SHA-256 digest")
        result = cls(dict(manifest), digest)
        if not result.verify():
            raise ValueError("holdout manifest digest or schema is invalid")
        return result

    def verify(self) -> bool:
        try:
            if set(self.manifest) != {
                "schema", "schema_version", "training_dataset_sha256",
                "training_case_ids_sha256", "holdout_dataset",
                "training_artifact_manifest_sha256",
                "evaluation_runtime_manifest_sha256", "code_revision",
                "evaluation_config",
            }:
                return False
            if self.manifest.get("schema") != "selfmemo.holdout-evaluation-manifest" or self.manifest.get("schema_version") != 1:
                return False
            for key in (
                "training_dataset_sha256", "training_case_ids_sha256",
                "training_artifact_manifest_sha256",
                "evaluation_runtime_manifest_sha256",
            ):
                value = self.manifest.get(key)
                if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
                    return False
            revision = self.manifest.get("code_revision")
            if not isinstance(revision, str) or _REVISION.fullmatch(revision) is None:
                return False
            holdout = self.manifest.get("holdout_dataset")
            if not isinstance(holdout, Mapping) or set(holdout) != {
                "name", "fingerprint_sha256", "case_count", "case_ids_sha256",
                "source_uri", "source_license", "source_revision", "source_sha256",
            }:
                return False
            if not isinstance(holdout.get("name"), str) or not holdout["name"].strip():
                return False
            for key in ("fingerprint_sha256", "case_ids_sha256"):
                if not isinstance(holdout.get(key), str) or _SHA256.fullmatch(holdout[key]) is None:
                    return False
            count = holdout.get("case_count")
            if isinstance(count, bool) or not isinstance(count, int) or count < 1:
                return False
            source_digest = holdout.get("source_sha256")
            if source_digest is not None and (
                not isinstance(source_digest, str) or _SHA256.fullmatch(source_digest) is None
            ):
                return False
            for key in ("source_uri", "source_license", "source_revision"):
                value = holdout.get(key)
                if value is not None and (not isinstance(value, str) or not value.strip()):
                    return False
            config = self.manifest.get("evaluation_config")
            if not isinstance(config, Mapping):
                return False
            _canonical(config)
            return _digest(self.manifest) == self.manifest_sha256
        except (TypeError, ValueError):
            return False

    def verify_datasets(
        self,
        training_dataset: ReviewedTrainingDataset,
        holdout_dataset: FactualityDataset,
        training_artifact: TrainingArtifactManifest,
        evaluation_runtime: ModelRuntimeManifest,
    ) -> bool:
        if not self.verify():
            return False
        if (
            not isinstance(training_dataset, ReviewedTrainingDataset)
            or not isinstance(holdout_dataset, FactualityDataset)
            or not isinstance(training_artifact, TrainingArtifactManifest)
            or not isinstance(evaluation_runtime, ModelRuntimeManifest)
        ):
            return False
        try:
            if not training_dataset.verify() or not training_artifact.verify() or not evaluation_runtime.verify():
                return False
            training_ids = _training_case_ids(training_dataset)
            holdout_ids = {case.id for case in holdout_dataset.cases}
            if training_ids & holdout_ids:
                return False
            holdout = self.manifest["holdout_dataset"]
            training_binding = training_artifact.manifest["dataset"]
            return (
                self.manifest["training_dataset_sha256"] == training_dataset.dataset_sha256
                and self.manifest["training_case_ids_sha256"] == _digest(sorted(training_ids))
                and training_binding["sha256"] == training_dataset.dataset_sha256
                and self.manifest["training_artifact_manifest_sha256"] == training_artifact.manifest_sha256
                and self.manifest["evaluation_runtime_manifest_sha256"] == evaluation_runtime.manifest_sha256
                and holdout["fingerprint_sha256"] == dataset_fingerprint(holdout_dataset)
                and holdout["case_count"] == len(holdout_dataset.cases)
                and holdout["case_ids_sha256"] == _digest(sorted(holdout_ids))
            )
        except (KeyError, TypeError, ValueError):
            return False

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "selfmemo.holdout-evaluation-manifest",
            "schema_version": 1,
            "manifest": dict(self.manifest),
            "integrity": {"manifest_sha256": self.manifest_sha256},
        }

    def to_json(self, *, indent: int = 2) -> str:
        if isinstance(indent, bool) or not isinstance(indent, int) or indent < 0:
            raise ValueError("indent must be a non-negative integer")
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True,
                          indent=indent, allow_nan=False)
