import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_local_factuality_evaluation as runner

from selfmemo import (
    FactualityCase,
    FactualityDataset,
    FactualityEvaluationPlan,
    FactualityGateCriteria,
    GenerationConfig,
)


class LocalFactualityRunnerTests(unittest.TestCase):
    def test_endpoint_must_be_loopback_http(self):
        self.assertEqual(
            runner._validate_loopback_url("http://127.0.0.1:8080/"),
            "http://127.0.0.1:8080",
        )
        self.assertEqual(
            runner._validate_loopback_url("http://localhost:8080"),
            "http://localhost:8080",
        )
        self.assertEqual(
            runner._validate_loopback_url("http://[::1]:8080"),
            "http://[::1]:8080",
        )
        for value in (
            "https://127.0.0.1:8080",
            "http://example.com:8080",
            "http://192.0.2.1:8080",
            "http://user:pass@127.0.0.1:8080",
            "http://127.0.0.1:8080/?token=secret",
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                runner._validate_loopback_url(value)

    def test_write_once_is_idempotent_and_refuses_changed_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "capture.json"
            runner._write_once(path, '{"schema": 1}')
            runner._write_once(path, '{"schema": 1}\n')
            self.assertEqual(path.read_text(encoding="utf-8"), '{"schema": 1}\n')
            with self.assertRaises(FileExistsError):
                runner._write_once(path, '{"schema": 2}')

    def test_byte_artifacts_preserve_exact_trailing_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.csv"
            source = b"question,answer\\r\\nrow,answer\\r\\n\\r\\n"
            runner._write_bytes_once(path, source)
            self.assertEqual(path.read_bytes(), source)
            runner._write_bytes_once(path, source)
            with self.assertRaises(FileExistsError):
                runner._write_bytes_once(path, source.rstrip())
    def test_context_store_digest_includes_uncheckpointed_wal(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "learning.db"
            database.write_bytes(b"sqlite-main-db")
            before = runner._sqlite_store_digest(database)
            Path(str(database) + "-wal").write_bytes(b"uncheckpointed-commit")
            after = runner._sqlite_store_digest(database)
            self.assertNotEqual(before, after)
    def test_evaluation_plan_round_trip_binds_dataset_runtime_and_settings(self):
        dataset = FactualityDataset(
            (FactualityCase("case-1", "Is this statement true?"),),
            name="runner-plan-fixture",
            source_uri="fixture://runner",
            source_license="CC0-1.0",
            source_revision="fixture-v1",
            source_sha256="a" * 64,
        )
        generation = GenerationConfig(
            temperature=0.0, top_p=1.0, max_tokens=64, seed=7
        )
        criteria = FactualityGateCriteria(maximum_abstention_rate=0.5)
        runtime = SimpleNamespace(manifest_sha256="b" * 64)
        config = {
            "code_revision": "c" * 40,
            "generation_config_object": generation,
            "criteria_object": criteria,
        }
        plan = runner._plan_for_capture(dataset, config, runtime)
        payload = runner._plan_payload(plan)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evaluation_plan.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            loaded = runner._load_plan(path, dataset, config, runtime)
        self.assertTrue(loaded.verify())
        self.assertEqual(loaded.plan_sha256, plan.plan_sha256)

        payload["criteria"]["maximum_abstention_rate"] = 0.1
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evaluation_plan.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                runner._load_plan(path, dataset, config, runtime)

    def test_context_and_reviewer_configuration_are_bound(self):
        config = {
            "claim_confidences": {"claim-1": 0.9},
            "reviewer_roles": {"reviewer-1": "independent_reviewer"},
            "confidence_scope": "global",
            "minimum_calibration_observations": 20,
            "minimum_confidence_lower_bound": 0.8,
            "token_budget": 8192,
            "max_rules": 5,
            "max_claims": 10,
            "llama_cpp_base_url": "http://127.0.0.1:8080",
            "llama_cpp_model": "local-model",
        }
        original_context = runner._context_config_digest(config)
        original_roles = runner._reviewer_roles_digest(config)
        original_provider = runner._provider_config_digest(config)
        changed = dict(config, token_budget=4096)
        self.assertNotEqual(original_context, runner._context_config_digest(changed))
        changed_roles = dict(config, reviewer_roles={"reviewer-2": "independent_reviewer"})
        self.assertNotEqual(original_roles, runner._reviewer_roles_digest(changed_roles))
        changed_provider = dict(config, llama_cpp_model="different-model")
        self.assertNotEqual(original_provider, runner._provider_config_digest(changed_provider))
    def test_config_resolves_paths_and_builds_typed_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "config.json"
            payload = {
                "dataset_artifact_dir": "dataset",
                "runtime_manifest_path": "runtime.json",
                "model_paths": ["model.gguf"],
                "runtime_binary_path": "llama-server",
                "llama_cpp_base_url": "http://127.0.0.1:8080",
                "llama_cpp_model": "local-model",
                "learning_db": "learning.db",
                "knowledge_db": "knowledge.db",
                "confidence_db": "confidence.db",
                "review_db": "reviews.db",
                "output_dir": "output",
                "code_revision": "e" * 40,
                "generation_config": {"temperature": 0.0, "max_tokens": 64},
                "criteria": {"maximum_abstention_rate": 0.5},
                "reviewer_roles": {"reviewer-1": "independent_reviewer"},
                "claim_confidences": {"claim-1": 0.95},
            }
            path.write_text(json.dumps(payload), encoding="utf-8")
            config = runner.load_config(path)
            self.assertEqual(config["model_paths"], [(root / "model.gguf").resolve()])
            self.assertEqual(config["generation_config_object"].max_tokens, 64)
            self.assertEqual(config["criteria_object"].maximum_abstention_rate, 0.5)
            payload["token_budget"] = None
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "token_budget"):
                runner.load_config(path)
    def test_config_rejects_non_loopback_before_any_model_call(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            payload = {
                "dataset_artifact_dir": "dataset",
                "runtime_manifest_path": "runtime.json",
                "model_paths": ["model.gguf"],
                "runtime_binary_path": "llama-server",
                "llama_cpp_base_url": "http://example.com:8080",
                "llama_cpp_model": "local-model",
                "learning_db": "learning.db",
                "knowledge_db": "knowledge.db",
                "confidence_db": "confidence.db",
                "review_db": "reviews.db",
                "output_dir": "output",
                "code_revision": "d" * 40,
                "generation_config": {"temperature": 0.0},
                "criteria": {"maximum_abstention_rate": 0.5},
                "reviewer_roles": {"reviewer-1": "independent_reviewer"},
                "claim_confidences": {"claim-1": 0.95},
            }
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "loopback"):
                runner.load_config(path)


if __name__ == "__main__":
    unittest.main()
