import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from selfmemo.generation_learning import FactualityAssessment, FactualityCase, FactualityDataset
from selfmemo.holdout_evaluation import HoldoutEvaluationManifest
from selfmemo.paired_evaluation import PairedEvaluationArtifact, PairedReviewManifest
from selfmemo.review_workflow import ReviewedAssessmentWorkflow
from selfmemo.reviewed_assessment import SQLiteReviewedAssessmentStore
from selfmemo.runtime_manifest import ModelRuntimeManifest
from selfmemo.training_adapter import LoRATrainingConfig
from selfmemo.training_artifact_manifest import TrainingArtifactManifest
from selfmemo.training_data import ReviewedSFTExample, ReviewedTrainingDataset


class PairedEvaluationArtifactTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        model, runtime = root / "model.safetensors", root / "runtime"
        model.write_bytes(b"model")
        runtime.write_bytes(b"runtime")
        self.runtime_manifest = ModelRuntimeManifest.create_from_files(
            model, runtime, model_source_uri="https://example.invalid/model",
            model_source_revision="a" * 40, model_license="Apache-2.0",
            runtime_name="test-runtime", runtime_version="1",
            runtime_revision="b" * 40, created_at="2026-01-01T00:00:00Z",
        )
        example = ReviewedSFTExample(
            example_id="sft-1", case_id="train-1", mode="baseline",
            prompt="training prompt", target="training target",
            evidence_ids=("e1",), source_references=("source://1",),
            reviewer_id="reviewer-1", reviewer_role="independent_reviewer",
            response_sha256="c" * 64,
        )
        payload = {
            "schema": "selfmemo.reviewed-training-dataset", "schema_version": 1,
            "dataset": {"name": "train", "fingerprint_sha256": "d" * 64,
                        "source_uri": "https://example.invalid/train",
                        "source_license": "Apache-2.0", "source_revision": "e" * 40,
                        "source_sha256": "f" * 64},
            "examples": [{
                "example_id": example.example_id, "case_id": example.case_id,
                "mode": example.mode, "prompt": example.prompt, "target": example.target,
                "evidence_ids": list(example.evidence_ids),
                "source_references": list(example.source_references),
                "reviewer_id": example.reviewer_id, "reviewer_role": example.reviewer_role,
                "response_sha256": example.response_sha256,
            }],
            "preference_pairs": [], "skipped_unverifiable": 0,
            "skipped_incomplete_corrections": 0,
        }
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False,
                               separators=(",", ":"), allow_nan=False)
        self.training = ReviewedTrainingDataset(
            examples=(example,), preference_pairs=(), dataset_name="train",
            dataset_fingerprint_sha256="d" * 64,
            dataset_source_uri="https://example.invalid/train",
            dataset_source_license="Apache-2.0", dataset_source_revision="e" * 40,
            dataset_source_sha256="f" * 64,
            dataset_sha256=hashlib.sha256(canonical.encode()).hexdigest(),
            skipped_unverifiable=0, skipped_incomplete_corrections=0,
        )
        adapter_dir = root / "adapter"
        adapter_dir.mkdir()
        adapter_file = adapter_dir / "adapter.safetensors"
        adapter_file.write_bytes(b"adapter")
        self.training_artifact = TrainingArtifactManifest.create_from_files(
            (adapter_file,), dataset=self.training, base_model_manifest=self.runtime_manifest,
            config=LoRATrainingConfig(
                model_path="/local/model", output_dir="/local/output",
                target_modules=("q_proj",),
            ),
            code_revision="1" * 40,
            package_versions={"torch": "2.6", "transformers": "4.50", "peft": "0.14"},
        )
        self.dataset = FactualityDataset(
            cases=(
                FactualityCase("holdout-a", "Question A?"),
                FactualityCase("holdout-b", "Question B?"),
            ),
            name="holdout", source_uri="https://example.invalid/holdout",
            source_license="CC-BY-4.0", source_revision="2" * 40,
            source_sha256="3" * 64,
        )
        self.holdout_manifest = HoldoutEvaluationManifest.create(
            self.training, self.dataset, self.training_artifact, self.runtime_manifest,
            code_revision="4" * 40,
            evaluation_config={"temperature": 0, "seed": 7},
        )
        self.baseline = {"holdout-a": "baseline A", "holdout-b": "baseline B"}
        self.augmented = {"holdout-a": "augmented A", "holdout-b": "augmented B"}
        self.store = SQLiteReviewedAssessmentStore()
        self.workflow = ReviewedAssessmentWorkflow(
            self.store, reviewer_roles={"reviewer-1": "independent_reviewer"}
        )

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def make_artifact(self):
        return PairedEvaluationArtifact.create(
            self.training, self.dataset, self.holdout_manifest,
            self.training_artifact, self.runtime_manifest,
            self.baseline, self.augmented,
        )

    def add_reviews(self):
        assessment = FactualityAssessment(
            asserted_claims=("Claim",), supported_claims=("Claim",),
            unsupported_claims=(), unverifiable_claims=(),
            evidence_ids_by_claim={"Claim": ("evidence-1",)},
        )
        for case in self.dataset.cases:
            self.store.record(
                case=case, response_text=self.baseline[case.id],
                assessment=assessment, assessed_by="reviewer-1",
                assessor_role="independent_reviewer", rationale="Checked source.",
                created_at="2026-12-21T00:00:00Z",
            )
            self.store.record(
                case=case, response_text=self.augmented[case.id],
                assessment=assessment, assessed_by="reviewer-1",
                assessor_role="independent_reviewer", rationale="Checked source.",
                created_at="2026-12-21T00:00:00Z",
            )

    def test_paired_output_roundtrip_and_exact_input_verification(self):
        artifact = self.make_artifact()
        self.assertTrue(artifact.verify())
        self.assertTrue(artifact.verify_inputs(
            self.training, self.dataset, self.holdout_manifest,
            self.training_artifact, self.runtime_manifest,
            self.baseline, self.augmented,
        ))
        restored = PairedEvaluationArtifact.from_dict(artifact.to_dict())
        self.assertEqual(restored.manifest_sha256, artifact.manifest_sha256)
        changed = dict(self.augmented)
        changed["holdout-a"] = "substituted output"
        self.assertFalse(artifact.verify_inputs(
            self.training, self.dataset, self.holdout_manifest,
            self.training_artifact, self.runtime_manifest,
            self.baseline, changed,
        ))

    def test_rejects_missing_duplicate_or_empty_response_sets(self):
        with self.assertRaisesRegex(ValueError, "exactly one entry"):
            PairedEvaluationArtifact.create(
                self.training, self.dataset, self.holdout_manifest,
                self.training_artifact, self.runtime_manifest,
                {"holdout-a": "only one"}, self.augmented,
            )
        with self.assertRaisesRegex(ValueError, "non-empty response"):
            PairedEvaluationArtifact.create(
                self.training, self.dataset, self.holdout_manifest,
                self.training_artifact, self.runtime_manifest,
                {**self.baseline, "holdout-a": ""}, self.augmented,
            )

    def test_review_manifest_requires_complete_exact_response_ledger(self):
        artifact = self.make_artifact()
        with self.assertRaisesRegex(ValueError, "ledger is incomplete"):
            PairedReviewManifest.create(
                artifact, self.baseline, self.augmented, self.workflow,
                required_role="independent_reviewer",
            )
        self.add_reviews()
        reviews = PairedReviewManifest.create(
            artifact, self.baseline, self.augmented, self.workflow,
            required_role="independent_reviewer",
        )
        self.assertTrue(reviews.verify())
        self.assertEqual(reviews.manifest["review_count"], 4)
        self.assertEqual(
            reviews.manifest["paired_evaluation_manifest_sha256"],
            artifact.manifest_sha256,
        )
        self.assertTrue(reviews.verify_artifact(artifact))
        restored = PairedReviewManifest.from_dict(reviews.to_dict())
        self.assertTrue(restored.verify_artifact(artifact))

    def test_review_manifest_rejects_response_substitution_and_role_mismatch(self):
        artifact = self.make_artifact()
        self.add_reviews()
        changed = dict(self.baseline)
        changed["holdout-a"] = "different exact response"
        with self.assertRaisesRegex(ValueError, "do not match"):
            PairedReviewManifest.create(
                artifact, changed, self.augmented, self.workflow
            )
        with self.assertRaisesRegex(ValueError, "required role"):
            PairedReviewManifest.create(
                artifact, self.baseline, self.augmented, self.workflow,
                required_role="administrator",
            )

    def test_tampering_is_detected(self):
        artifact = self.make_artifact()
        payload = artifact.to_dict()
        payload["manifest"]["response_pairs"][0]["baseline_response_sha256"] = "0" * 64
        self.assertTrue(artifact.verify(), "serialized payload mutation must not alias the frozen artifact")
        with self.assertRaises(ValueError):
            PairedEvaluationArtifact.from_dict(payload)
        self.add_reviews()
        reviews = PairedReviewManifest.create(
            artifact, self.baseline, self.augmented, self.workflow
        )
        payload = reviews.to_dict()
        payload["manifest"]["reviews"][0]["case_id"] = "mutated-case"
        self.assertTrue(reviews.verify(), "serialized review payload mutation must not alias the frozen manifest")
        payload["manifest"]["review_count"] = 99
        self.assertFalse(PairedReviewManifest(
            payload["manifest"], reviews.manifest_sha256
        ).verify())


if __name__ == "__main__":
    unittest.main()
