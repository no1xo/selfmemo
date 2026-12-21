import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from selfmemo.generation_learning import FactualityCase, FactualityDataset
from selfmemo.holdout_evaluation import HoldoutEvaluationManifest
from selfmemo.runtime_manifest import ModelRuntimeManifest
from selfmemo.training_adapter import LoRATrainingConfig
from selfmemo.training_artifact_manifest import TrainingArtifactManifest
from selfmemo.training_data import ReviewedSFTExample, ReviewedTrainingDataset


class HoldoutEvaluationManifestTests(unittest.TestCase):
    def _fixtures(self, root: Path, *, overlap: bool = False):
        model = root / "model.safetensors"
        model.write_bytes(b"model")
        runtime = root / "runtime"
        runtime.write_bytes(b"runtime")
        base = ModelRuntimeManifest.create_from_files(
            model, runtime, model_source_uri="https://example.invalid/model",
            model_source_revision="a" * 40, model_license="Apache-2.0",
            runtime_name="test-runtime", runtime_version="1",
            runtime_revision="b" * 40, created_at="2026-01-01T00:00:00Z",
        )
        example = ReviewedSFTExample(
            example_id="sft-1", case_id="case-shared" if overlap else "train-1",
            mode="baseline", prompt="p", target="t", evidence_ids=("e1",),
            source_references=("https://example.invalid/source",),
            reviewer_id="reviewer", reviewer_role="expert",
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
        training = ReviewedTrainingDataset(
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
        training_config = LoRATrainingConfig(
            model_path="/local/model", output_dir="/local/output",
            target_modules=("q_proj",),
        )
        adapter_manifest = TrainingArtifactManifest.create_from_files(
            (adapter_file,), dataset=training, base_model_manifest=base,
            config=training_config, code_revision="1" * 40,
            package_versions={"torch": "2.6", "transformers": "4.50", "peft": "0.14"},
        )
        holdout_id = "case-shared" if overlap else "holdout-1"
        holdout = FactualityDataset(
            cases=(FactualityCase(id=holdout_id, prompt="holdout question",
                                  expected_claims=("known fact",)),),
            name="holdout", source_uri="https://example.invalid/holdout",
            source_license="CC-BY-4.0", source_revision="2" * 40,
            source_sha256="3" * 64,
        )
        return training, holdout, adapter_manifest, base

    def test_create_roundtrip_and_verify_dataset_bindings(self):
        with tempfile.TemporaryDirectory() as directory:
            training, holdout, adapter, runtime = self._fixtures(Path(directory))
            manifest = HoldoutEvaluationManifest.create(
                training, holdout, adapter, runtime, code_revision="4" * 40,
                evaluation_config={"temperature": 0, "max_tokens": 128, "seed": 7},
            )
            self.assertTrue(manifest.verify())
            self.assertTrue(manifest.verify_datasets(training, holdout, adapter, runtime))
            restored = HoldoutEvaluationManifest.from_dict(manifest.to_dict())
            self.assertEqual(restored.manifest_sha256, manifest.manifest_sha256)

    def test_rejects_case_id_overlap_with_training_corpus(self):
        with tempfile.TemporaryDirectory() as directory:
            training, holdout, adapter, runtime = self._fixtures(Path(directory), overlap=True)
            with self.assertRaisesRegex(ValueError, "holdout contains case IDs"):
                HoldoutEvaluationManifest.create(
                    training, holdout, adapter, runtime, code_revision="4" * 40,
                    evaluation_config={"temperature": 0},
                )

    def test_verification_detects_dataset_substitution(self):
        with tempfile.TemporaryDirectory() as directory:
            training, holdout, adapter, runtime = self._fixtures(Path(directory))
            manifest = HoldoutEvaluationManifest.create(
                training, holdout, adapter, runtime, code_revision="4" * 40,
                evaluation_config={"temperature": 0},
            )
            altered = FactualityDataset(
                cases=(FactualityCase(id="different", prompt="different prompt"),),
                name="holdout",
            )
            self.assertFalse(manifest.verify_datasets(training, altered, adapter, runtime))

    def test_rejects_tampered_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            training, holdout, adapter, runtime = self._fixtures(Path(directory))
            manifest = HoldoutEvaluationManifest.create(
                training, holdout, adapter, runtime, code_revision="4" * 40,
                evaluation_config={"temperature": 0},
            )
            payload = manifest.to_dict()
            payload["manifest"]["evaluation_config"]["temperature"] = 1
            with self.assertRaises(ValueError):
                HoldoutEvaluationManifest.from_dict(payload)

    def test_rejects_empty_holdout(self):
        with tempfile.TemporaryDirectory() as directory:
            training, _, adapter, runtime = self._fixtures(Path(directory))
            with self.assertRaisesRegex(ValueError, "at least one case"):
                HoldoutEvaluationManifest.create(
                    training, FactualityDataset(cases=()), adapter, runtime,
                    code_revision="4" * 40, evaluation_config={"temperature": 0},
                )

    def test_rejects_invalid_revision_and_non_json_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            training, holdout, adapter, runtime = self._fixtures(Path(directory))
            with self.assertRaises(ValueError):
                HoldoutEvaluationManifest.create(
                    training, holdout, adapter, runtime, code_revision="short",
                    evaluation_config={"temperature": 0},
                )
            with self.assertRaises(ValueError):
                HoldoutEvaluationManifest.create(
                    training, holdout, adapter, runtime, code_revision="4" * 40,
                    evaluation_config={"temperature": float("nan")},
                )


if __name__ == "__main__":
    unittest.main()
