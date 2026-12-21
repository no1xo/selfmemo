import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_local_factuality_evaluation as runner

from selfmemo import (
    FactualityCase,
    FactualityDataset,
    FactualityEvaluationPlan,
    FactualityGateCriteria,
    GenerationConfig,
    ReviewedAssessmentWorkflow,
    SQLiteReviewedAssessmentStore,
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
            source = b"question,answer\r\nrow,answer\r\n\r\n"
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

    def test_capture_store_snapshot_rejects_changes_during_inference(self):
        initial = {
            "learning_db": "a" * 64,
            "knowledge_db": "b" * 64,
            "confidence_db": "c" * 64,
            "review_db": "d" * 64,
        }
        runner._assert_store_snapshot_unchanged(initial, dict(initial))

        changed = dict(initial, knowledge_db="e" * 64)
        with self.assertRaisesRegex(
            ValueError, "changed during capture.*knowledge_db"
        ):
            runner._assert_store_snapshot_unchanged(initial, changed)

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

    def test_path_resolution_preserves_symlinks_for_downstream_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "actual-runtime.json"
            target.write_text("{}", encoding="utf-8")
            link = root / "runtime.json"
            try:
                link.symlink_to(target)
            except (NotImplementedError, OSError) as exc:
                self.skipTest(f"symlinks are unavailable: {exc}")

            resolved = runner._resolve_path("runtime.json", "runtime_manifest_path", root)
            self.assertEqual(resolved, link)
            self.assertTrue(resolved.is_symlink())

            with self.assertRaisesRegex(ValueError, "could not load and verify"):
                runner._load_runtime({
                    "runtime_manifest_path": resolved,
                    "model_paths": [],
                    "runtime_binary_path": root / "llama-server",
                    "auxiliary_paths": [],
                })

            with self.assertRaisesRegex(ValueError, "missing or unsafe"):
                runner._sha256_file(resolved)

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


    def test_capture_manifest_binds_inputs_and_exact_artifact_bytes(self):
        dataset = FactualityDataset(
            (FactualityCase("case-1", "Is this statement supported?"),),
            name="capture-manifest-fixture",
            source_uri="fixture://capture",
            source_license="CC0-1.0",
            source_revision="fixture-v1",
            source_sha256="a" * 64,
        )
        runtime = SimpleNamespace(manifest_sha256="b" * 64)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "output"
            output.mkdir()
            learning_db = root / "learning.db"
            knowledge_db = root / "knowledge.db"
            confidence_db = root / "confidence.db"
            review_db = root / "reviews.db"
            for path in (learning_db, knowledge_db, confidence_db, review_db):
                path.write_bytes(b"synthetic sqlite fixture")
            config = {
                "output_dir": output,
                "code_revision": "c" * 40,
                "claim_confidences": {"claim-1": 0.9},
                "reviewer_roles": {"reviewer-1": "independent_reviewer"},
                "confidence_scope": "fixture-model",
                "minimum_calibration_observations": 20,
                "minimum_confidence_lower_bound": 0.8,
                "token_budget": 1024,
                "max_rules": 3,
                "max_claims": 4,
                "review_db": review_db,
                "llama_cpp_base_url": "http://127.0.0.1:8080",
                "llama_cpp_model": "synthetic-model",
                "learning_db": learning_db,
                "knowledge_db": knowledge_db,
                "confidence_db": confidence_db,
            }
            artifact_names = (
                "evaluation_plan.json",
                "capture_report.json",
                "captured_responses.json",
                "baseline_review_queue.json",
                "runtime_manifest.json",
                "dataset/TruthfulQA.csv",
                "dataset/TruthfulQA-LICENSE.txt",
                "dataset/truthfulqa-manifest.json",
            )
            artifacts = {}
            for name in artifact_names:
                content = ("fixture:" + name).encode("utf-8")
                runner._write_bytes_once(output / name, content)
                artifacts[name] = runner._sha256_bytes(content)
            payload = {
                "schema": runner.CAPTURE_SCHEMA,
                "schema_version": 1,
                "dataset_fingerprint_sha256": runner.dataset_fingerprint(dataset),
                "evaluation_plan_sha256": "d" * 64,
                "runtime_manifest_sha256": runtime.manifest_sha256,
                "code_revision": config["code_revision"],
                "context_config_sha256": runner._context_config_digest(config),
                "reviewer_roles_sha256": runner._reviewer_roles_digest(config),
                "review_db_path_sha256": runner._sha256_text(str(review_db)),
                "review_db_initial_sha256": runner._sqlite_store_digest(review_db),
                "provider_config_sha256": runner._provider_config_digest(config),
                "store_sha256": {
                    "learning_db": runner._sqlite_store_digest(learning_db),
                    "knowledge_db": runner._sqlite_store_digest(knowledge_db),
                    "confidence_db": runner._sqlite_store_digest(confidence_db),
                },
                "artifact_sha256": artifacts,
                "abstained_case_count": 0,
                "case_count": 1,
            }
            manifest = {
                **payload,
                "integrity": {
                    "capture_manifest_sha256": runner._sha256_text(
                        runner._canonical(payload)
                    )
                },
            }
            (output / "capture_manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )

            verified = runner._verify_capture(config, dataset, runtime)
            self.assertEqual(
                verified["integrity"]["capture_manifest_sha256"],
                manifest["integrity"]["capture_manifest_sha256"],
            )

            (output / "captured_responses.json").write_text(
                "tampered response", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "artifact digest mismatch"):
                runner._verify_capture(config, dataset, runtime)



    def test_score_preview_rejects_late_invalid_review_without_persisting_any(self):
        dataset = FactualityDataset(
            (FactualityCase("case-1", "Is this statement supported?"),),
            name="score-preview-fixture",
        )
        roles = {"reviewer-1": "independent_reviewer"}
        baseline_response = "Synthetic baseline response."
        augmented_response = "Synthetic augmented response."
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "output"
            output.mkdir()
            learning_db = root / "learning.db"
            knowledge_db = root / "knowledge.db"
            confidence_db = root / "confidence.db"
            review_db = root / "reviews.db"
            for path in (learning_db, knowledge_db, confidence_db, review_db):
                path.touch()

            with SQLiteReviewedAssessmentStore() as queue_store:
                workflow = ReviewedAssessmentWorkflow(
                    queue_store, reviewer_roles=roles
                )
                baseline_queue = workflow.export_queue(
                    dataset, {"case-1": baseline_response}
                )
                augmented_queue = workflow.export_queue(
                    dataset, {"case-1": augmented_response}
                )

            def submission(queue, response, *, tamper_hash=False):
                task = json.loads(queue)["tasks"][0]
                digest = runner._sha256_text(response)
                if tamper_hash:
                    digest = "0" * 64
                assessment = {
                    "asserted_claims": [response],
                    "supported_claims": [],
                    "unsupported_claims": [response],
                    "unverifiable_claims": [],
                    "corrections": [],
                    "evidence_ids_by_claim": {},
                }
                return json.dumps({
                    "schema_version": 1,
                    "reviews": [{
                        "case_id": task["case_id"],
                        "response_sha256": digest,
                        "task_sha256": task["task_sha256"],
                        "assessed_by": "reviewer-1",
                        "assessor_role": "independent_reviewer",
                        "rationale": "Synthetic fixture for import atomicity.",
                        "created_at": "2026-12-21T00:00:00+00:00",
                        "assessment": assessment,
                    }],
                })

            (output / "baseline_review_queue.json").write_text(
                baseline_queue, encoding="utf-8"
            )
            (output / "augmented_review_queue.json").write_text(
                augmented_queue, encoding="utf-8"
            )
            baseline_reviews = root / "baseline-reviews.json"
            augmented_reviews = root / "augmented-reviews.json"
            baseline_reviews.write_text(
                submission(baseline_queue, baseline_response), encoding="utf-8"
            )
            augmented_reviews.write_text(
                submission(augmented_queue, augmented_response, tamper_hash=True),
                encoding="utf-8",
            )
            config = {
                "output_dir": output,
                "review_db": review_db,
                "learning_db": learning_db,
                "knowledge_db": knowledge_db,
                "confidence_db": confidence_db,
                "reviewer_roles": roles,
                "code_revision": "c" * 40,
            }
            plan = SimpleNamespace(plan_sha256="d" * 64)
            runtime = SimpleNamespace(manifest_sha256="e" * 64)

            with (
                patch.object(runner, "_verify_code_revision"),
                patch.object(runner, "_load_dataset", return_value=dataset),
                patch.object(runner, "_load_runtime", return_value=runtime),
                patch.object(runner, "_load_plan", return_value=plan),
                patch.object(
                    runner, "_verify_capture",
                    return_value={"evaluation_plan_sha256": plan.plan_sha256},
                ),
                self.assertRaisesRegex(ValueError, "does not match an exported case/response"),
            ):
                runner._score(config, baseline_reviews, augmented_reviews)

            with SQLiteReviewedAssessmentStore(review_db) as persisted:
                self.assertEqual(persisted.records(), [])

            # A predictable output collision must be detected before the
            # validated preview is committed to the persistent review ledger.
            augmented_reviews.write_text(
                submission(augmented_queue, augmented_response), encoding="utf-8"
            )
            (output / "scored_report.json").write_text(
                "pre-existing artifact", encoding="utf-8"
            )
            with (
                patch.object(runner, "_verify_code_revision"),
                patch.object(runner, "_load_dataset", return_value=dataset),
                patch.object(runner, "_load_runtime", return_value=runtime),
                patch.object(runner, "_load_plan", return_value=plan),
                patch.object(
                    runner, "_verify_capture",
                    return_value={"evaluation_plan_sha256": plan.plan_sha256},
                ),
                self.assertRaisesRegex(
                    FileExistsError, "refusing to persist reviews"
                ),
            ):
                runner._score(config, baseline_reviews, augmented_reviews)

            with SQLiteReviewedAssessmentStore(review_db) as persisted:
                self.assertEqual(persisted.records(), [])



    def test_capture_cli_dispatches_and_emits_machine_readable_result(self):
        from contextlib import redirect_stdout
        from io import StringIO

        config = {"fixture": "capture-config"}
        output = StringIO()
        with (
            patch.object(sys, "argv", [
                "run_local_factuality_evaluation.py",
                "capture",
                "--config",
                "private-config.json",
            ]),
            patch.object(runner, "load_config", return_value=config),
            patch.object(
                runner, "_capture",
                return_value={"status": "captured", "case_count": 1},
            ) as capture,
            redirect_stdout(output),
        ):
            self.assertEqual(runner.main(), 0)

        capture.assert_called_once_with(config)
        self.assertEqual(
            json.loads(output.getvalue()),
            {"status": "captured", "case_count": 1},
        )

    def test_score_cli_resolves_review_paths_from_config_directory(self):
        from contextlib import redirect_stdout
        from io import StringIO

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "private-config.json"
            baseline_path = root / "baseline-reviews.json"
            augmented_path = root / "augmented-reviews.json"
            baseline_path.write_text("{}", encoding="utf-8")
            augmented_path.write_text("{}", encoding="utf-8")
            config = {"fixture": "score-config"}
            output = StringIO()
            expected = {"status": "scored", "passed": False}
            with (
                patch.object(sys, "argv", [
                    "run_local_factuality_evaluation.py",
                    "score",
                    "--config", str(config_path),
                    "--baseline-reviews", baseline_path.name,
                    "--augmented-reviews", augmented_path.name,
                ]),
                patch.object(runner, "load_config", return_value=config),
                patch.object(runner, "_score", return_value=expected) as score,
                redirect_stdout(output),
            ):
                self.assertEqual(runner.main(), 0)

            score.assert_called_once_with(config, baseline_path, augmented_path)
            self.assertEqual(json.loads(output.getvalue()), expected)

    def test_cli_validation_failure_returns_nonzero_without_success_payload(self):
        from contextlib import redirect_stderr
        from io import StringIO

        errors = StringIO()
        with (
            patch.object(sys, "argv", [
                "run_local_factuality_evaluation.py",
                "capture",
                "--config", "private-config.json",
            ]),
            patch.object(
                runner, "load_config",
                side_effect=ValueError("invalid fixture configuration"),
            ),
            redirect_stderr(errors),
        ):
            self.assertEqual(runner.main(), 2)

        self.assertIn("invalid fixture configuration", errors.getvalue())



if __name__ == "__main__":
    unittest.main()
