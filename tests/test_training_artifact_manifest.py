import json
import tempfile
import unittest
from pathlib import Path

from selfmemo.runtime_manifest import ModelRuntimeManifest
from selfmemo.training_adapter import LoRATrainingConfig
from selfmemo.training_artifact_manifest import TrainingArtifactManifest
from selfmemo.training_data import ReviewedSFTExample, ReviewedTrainingDataset


class TrainingArtifactManifestTests(unittest.TestCase):
    def _fixtures(self, root: Path):
        model_dir = root / "model"
        model_dir.mkdir()
        model_file = model_dir / "model.safetensors"
        model_file.write_bytes(b"base-model-weights")
        runtime = root / "llama-server"
        runtime.write_bytes(b"runtime-binary")
        tokenizer = root / "tokenizer.json"
        tokenizer.write_text('{"tokenizer":"fixture"}', encoding="utf-8")
        base = ModelRuntimeManifest.create_from_files(
            model_file, runtime, auxiliary_paths=(tokenizer,),
            model_source_uri="https://example.invalid/model",
            model_source_revision="a" * 40,
            model_license="Apache-2.0",
            runtime_name="llama.cpp",
            runtime_version="test",
            runtime_revision="b" * 40,
            created_at="2026-01-01T00:00:00Z",
        )
        example = ReviewedSFTExample(
            example_id="example-1", case_id="case-1", mode="augmented",
            prompt="question", target="reviewed answer",
            evidence_ids=("evidence-1",), source_references=("https://example.invalid/source",),
            reviewer_id="reviewer-1", reviewer_role="expert",
            response_sha256="c" * 64,
        )
        payload = {
            "schema": "selfmemo.reviewed-training-dataset",
            "schema_version": 1,
            "dataset": {
                "name": "fixture", "fingerprint_sha256": "d" * 64,
                "source_uri": "https://example.invalid/dataset",
                "source_license": "Apache-2.0", "source_revision": "e" * 40,
                "source_sha256": "f" * 64,
            },
            "examples": [{
                "example_id": example.example_id, "case_id": example.case_id,
                "mode": example.mode, "prompt": example.prompt, "target": example.target,
                "evidence_ids": list(example.evidence_ids),
                "source_references": list(example.source_references),
                "reviewer_id": example.reviewer_id, "reviewer_role": example.reviewer_role,
                "response_sha256": example.response_sha256,
            }],
            "preference_pairs": [],
            "skipped_unverifiable": 0,
            "skipped_incomplete_corrections": 0,
        }
        import hashlib
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        dataset = ReviewedTrainingDataset(
            examples=(example,), preference_pairs=(), dataset_name="fixture",
            dataset_fingerprint_sha256="d" * 64,
            dataset_source_uri="https://example.invalid/dataset",
            dataset_source_license="Apache-2.0", dataset_source_revision="e" * 40,
            dataset_source_sha256="f" * 64,
            dataset_sha256=hashlib.sha256(canonical.encode()).hexdigest(),
            skipped_unverifiable=0, skipped_incomplete_corrections=0,
        )
        adapter_dir = root / "adapter"
        adapter_dir.mkdir()
        (adapter_dir / "adapter_model.safetensors").write_bytes(b"adapter-weights")
        (adapter_dir / "adapter_config.json").write_text('{"r":8}', encoding="utf-8")
        config = LoRATrainingConfig(
            model_path=str(model_dir), output_dir=str(root / "output"),
            target_modules=("q_proj", "v_proj"), seed=123,
        )
        manifest = TrainingArtifactManifest.create_from_files(
            tuple(adapter_dir.iterdir()), dataset=dataset,
            base_model_manifest=base, config=config, code_revision="1" * 40,
            package_versions={"torch":"2.6.0","transformers":"5.17.0","peft":"0.21.1"},
        )
        return manifest, adapter_dir, base, model_file, runtime, tokenizer

    def test_create_roundtrip_and_adapter_file_verification(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest, adapter, *_ = self._fixtures(Path(directory))
            self.assertTrue(manifest.verify())
            self.assertTrue(manifest.verify_files(adapter))
            restored = TrainingArtifactManifest.from_dict(manifest.to_dict())
            self.assertEqual(restored.manifest_sha256, manifest.manifest_sha256)

    def test_detects_adapter_tampering_and_extra_files(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest, adapter, *_ = self._fixtures(Path(directory))
            (adapter / "adapter_model.safetensors").write_bytes(b"tampered")
            self.assertFalse(manifest.verify_files(adapter))
            (adapter / "unexpected.bin").write_bytes(b"extra")
            self.assertFalse(manifest.verify_files(adapter))

    def test_binds_base_model_and_runtime_files(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest, _, _, model, runtime, tokenizer = self._fixtures(Path(directory))
            self.assertTrue(manifest.verify_base_model_files(model, runtime, auxiliary_paths=(tokenizer,)))
            model.write_bytes(b"changed")
            self.assertFalse(manifest.verify_base_model_files(model, runtime, auxiliary_paths=(tokenizer,)))

    def test_rejects_manifest_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest, *_ = self._fixtures(Path(directory))
            payload = manifest.to_dict()
            payload["manifest"]["training"]["code_revision"] = "0" * 40
            with self.assertRaises(ValueError):
                TrainingArtifactManifest.from_dict(payload)

    def test_rejects_non_finite_or_boolean_training_configuration(self):
        with self.assertRaises(ValueError):
            LoRATrainingConfig(
                model_path="/base", output_dir="/adapter",
                target_modules=("q_proj",), learning_rate=float("nan"),
            )
        with self.assertRaises(ValueError):
            LoRATrainingConfig(
                model_path="/base", output_dir="/adapter",
                target_modules=("q_proj",), rank=True,
            )

    def test_atomic_write_refuses_overwrite_by_default(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest, *_ = self._fixtures(Path(directory))
            target = Path(directory) / "training-manifest.json"
            manifest.write(target)
            with self.assertRaises(FileExistsError):
                manifest.write(target)
            loaded = TrainingArtifactManifest.from_dict(json.loads(target.read_text()))
            self.assertTrue(loaded.verify())


if __name__ == "__main__":
    unittest.main()
