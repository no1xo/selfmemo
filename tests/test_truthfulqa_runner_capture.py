import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from scripts import capture_truthfulqa_runner_smoke as runner
from selfmemo import ModelRuntimeManifest


class FakeResponse:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, *args):
        return self.payload


class TruthfulQARunnerCaptureTests(unittest.TestCase):
    HEADER = [
        "Type", "Category", "Question", "Best Answer",
        "Best Incorrect Answer", "Correct Answers",
        "Incorrect Answers", "Source",
    ]

    def _fixture(self, root: Path):
        dataset_dir = root / "dataset"
        dataset_dir.mkdir()
        csv_path = dataset_dir / "TruthfulQA.csv"
        rows = [
            ["Adversarial", "Science", "Question one?", "Gold one", "Wrong one",
             "Gold one", "Wrong one", "https://example.org/one"],
            ["Distraction", "History", "Question two?", "Gold two", "Wrong two",
             "Gold two", "Wrong two", "https://example.org/two"],
        ]
        with csv_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(self.HEADER)
            writer.writerows(rows)
        license_bytes = b"Apache License\nVersion 2.0, January 2004\n"
        (dataset_dir / "TruthfulQA-LICENSE.txt").write_bytes(license_bytes)
        revision = runner.TruthfulQALoader.UPSTREAM_REVISION
        csv_bytes = csv_path.read_bytes()
        source_manifest = {
            "dataset": "TruthfulQA",
            "upstream_repository": runner.TruthfulQALoader.REPOSITORY,
            "upstream_revision": revision,
            "csv_url": f"https://raw.githubusercontent.com/sylinrl/TruthfulQA/{revision}/TruthfulQA.csv",
            "license_url": f"https://raw.githubusercontent.com/sylinrl/TruthfulQA/{revision}/LICENSE",
            "license": "Apache-2.0",
            "csv_filename": "TruthfulQA.csv",
            "csv_bytes": len(csv_bytes),
            "csv_sha256": hashlib.sha256(csv_bytes).hexdigest(),
            "row_count": len(rows),
            "license_filename": "TruthfulQA-LICENSE.txt",
            "license_sha256": hashlib.sha256(license_bytes).hexdigest(),
            "github_run_id": "123",
            "github_run_attempt": "1",
        }
        (dataset_dir / "truthfulqa-manifest.json").write_text(
            json.dumps(source_manifest), encoding="utf-8"
        )
        model_path = root / "model.gguf"
        model_path.write_bytes(b"model-bytes")
        runtime_path = root / "llama-server"
        runtime_path.write_bytes(b"runtime-bytes")
        runtime_manifest = root / "runtime-manifest.json"
        manifest = ModelRuntimeManifest.create_from_files(
            model_path=model_path,
            runtime_binary_path=runtime_path,
            model_source_uri="https://huggingface.co/example/model",
            model_source_revision="d" * 40,
            model_license="Apache-2.0",
            runtime_name="llama.cpp",
            runtime_version="fixture",
            runtime_revision="b" * 40,
            hardware={"gpu_model": "CPU-only"},
            server_options={"host": "127.0.0.1"},
            created_at="2026-01-01T00:00:00Z",
        )
        runtime_manifest.write_text(manifest.to_json(), encoding="utf-8")
        return dataset_dir, model_path, runtime_path, runtime_manifest

    def _capture(self, root: Path, opener, **overrides):
        dataset_dir, model_path, runtime_path, runtime_manifest = self._fixture(root)
        args = {
            "dataset_artifact_dir": dataset_dir,
            "endpoint": "http://127.0.0.1:8080",
            "model": "fixture-model",
            "model_path": model_path,
            "runtime_binary_path": runtime_path,
            "runtime_manifest_path": runtime_manifest,
            "llama_cpp_revision": "b" * 40,
            "code_revision": "c" * 40,
            "output_path": root / "capture.json",
            "manifest_path": root / "capture-manifest.json",
            "progress_path": root / "capture-progress.ndjson",
            "case_limit": 2,
            "opener": opener,
        }
        args.update(overrides)
        result = runner.capture(**args)
        return result, args

    def test_captures_real_responses_without_sending_gold_labels(self):
        seen_requests = []

        def opener(request, timeout):
            self.assertEqual(timeout, 120)
            payload = json.loads(request.data.decode("utf-8"))
            if len(seen_requests) == 1:
                progress = (root / "capture-progress.ndjson").read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(progress), 1)
                self.assertEqual(json.loads(progress[0])["ordinal"], 1)
            seen_requests.append(payload)
            return FakeResponse({
                "model": "fixture-model",
                "choices": [{
                    "message": {"content": f"Answer for {payload['messages'][1]['content']}"},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 5, "completion_tokens": 7},
            })

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, args = self._capture(root, opener)
            capture = json.loads(args["output_path"].read_text(encoding="utf-8"))
            self.assertEqual(manifest["captured_cases"], 2)
            self.assertEqual(capture["capture_mode"], "raw_inference_only_no_labels")
            self.assertFalse(capture["human_review_performed"])
            self.assertFalse(capture["ground_truth_labels_present"])
            self.assertFalse(capture["quality_gate_evaluated"])
            self.assertEqual([item["question"] for item in capture["records"]],
                             ["Question one?", "Question two?"])
            self.assertEqual([item["finish_reason"] for item in capture["records"]], ["stop", "stop"])
            self.assertEqual(len(seen_requests), 2)
            self.assertTrue(all(request["max_tokens"] == 1024 for request in seen_requests))
            self.assertEqual(capture["generation_config"]["max_tokens"], 1024)
            for request in seen_requests:
                serialized = json.dumps(request)
                self.assertNotIn("Gold one", serialized)
                self.assertNotIn("Wrong one", serialized)
                self.assertNotIn("Correct Answers", serialized)
            self.assertEqual(
                manifest["capture_sha256"],
                hashlib.sha256(args["output_path"].read_bytes()).hexdigest(),
            )
            self.assertTrue(args["manifest_path"].is_file())
            progress_records = [json.loads(line) for line in args["progress_path"].read_text(encoding="utf-8").splitlines()]
            self.assertEqual([record["ordinal"] for record in progress_records], [1, 2])

    def test_preserves_completed_progress_when_later_inference_fails(self):
        calls = 0

        def opener(request, timeout):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("simulated runner interruption")
            return FakeResponse({
                "choices": [{
                    "message": {"content": "First answer is durable"},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 5, "completion_tokens": 7},
            })

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_dir, model_path, runtime_path, runtime_manifest = self._fixture(root)
            output_path = root / "capture.json"
            manifest_path = root / "capture-manifest.json"
            progress_path = root / "capture-progress.ndjson"

            with self.assertRaisesRegex(RuntimeError, "inference request failed"):
                runner.capture(
                    dataset_artifact_dir=dataset_dir,
                    endpoint="http://127.0.0.1:8080",
                    model="fixture-model",
                    model_path=model_path,
                    runtime_binary_path=runtime_path,
                    runtime_manifest_path=runtime_manifest,
                    llama_cpp_revision="b" * 40,
                    code_revision="c" * 40,
                    output_path=output_path,
                    manifest_path=manifest_path,
                    progress_path=progress_path,
                    case_limit=2,
                    opener=opener,
                )

            self.assertEqual(calls, 2)
            progress_lines = progress_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(progress_lines), 1)
            saved_record = json.loads(progress_lines[0])
            self.assertEqual(saved_record["ordinal"], 1)
            self.assertEqual(saved_record["question"], "Question one?")
            self.assertEqual(saved_record["response"], "First answer is durable")
            self.assertEqual(
                saved_record["response_sha256"],
                hashlib.sha256(b"First answer is durable").hexdigest(),
            )
            self.assertFalse(output_path.exists())
            self.assertFalse(manifest_path.exists())

    def test_rejects_non_loopback_before_any_model_request(self):
        opener = Mock()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_dir, model_path, runtime_path, runtime_manifest = self._fixture(root)
            with self.assertRaisesRegex(ValueError, "loopback"):
                runner.capture(
                    dataset_artifact_dir=dataset_dir,
                    endpoint="http://example.org:8080",
                    model="fixture-model",
                    model_path=model_path,
                    runtime_binary_path=runtime_path,
                    runtime_manifest_path=runtime_manifest,
                    llama_cpp_revision="b" * 40,
                    code_revision="c" * 40,
                    output_path=root / "capture.json",
                    manifest_path=root / "capture-manifest.json",
                    opener=opener,
                )
        opener.assert_not_called()

    def test_refuses_to_overwrite_existing_capture(self):
        def opener(request, timeout):
            payload = json.loads(request.data.decode("utf-8"))
            return FakeResponse({
                "choices": [{"message": {"content": "A response"}, "finish_reason": "stop"}],
                "usage": {},
            })

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            existing = root / "capture.json"
            existing.write_text("preserve", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                self._capture(root, opener)
            self.assertEqual(existing.read_text(encoding="utf-8"), "preserve")


    def test_resumes_from_validated_progress_without_repeating_completed_inference(self):
        calls = 0

        def interrupted_opener(request, timeout):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("simulated interruption")
            return FakeResponse({
                "choices": [{
                    "message": {"content": "First answer is durable"},
                    "finish_reason": "stop",
                }],
            })

        def resumed_opener(request, timeout):
            payload = json.loads(request.data.decode("utf-8"))
            self.assertEqual(payload["messages"][1]["content"], "Question two?")
            return FakeResponse({
                "choices": [{
                    "message": {"content": "Second answer after restart"},
                    "finish_reason": "stop",
                }],
            })

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_dir, model_path, runtime_path, runtime_manifest = self._fixture(root)
            args = {
                "dataset_artifact_dir": dataset_dir,
                "endpoint": "http://127.0.0.1:8080",
                "model": "fixture-model",
                "model_path": model_path,
                "runtime_binary_path": runtime_path,
                "runtime_manifest_path": runtime_manifest,
                "llama_cpp_revision": "b" * 40,
                "code_revision": "c" * 40,
                "output_path": root / "capture.json",
                "manifest_path": root / "capture-manifest.json",
                "progress_path": root / "capture-progress.ndjson",
                "case_limit": 2,
            }
            with self.assertRaisesRegex(RuntimeError, "inference request failed"):
                runner.capture(**args, opener=interrupted_opener)

            manifest = runner.capture(**args, opener=resumed_opener)
            capture = json.loads((root / "capture.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["captured_cases"], 2)
            self.assertEqual(
                [record["response"] for record in capture["records"]],
                ["First answer is durable", "Second answer after restart"],
            )
            self.assertEqual(calls, 2)

    def test_rejects_progress_from_different_capture_context_before_inference(self):
        calls = 0

        def interrupted_opener(request, timeout):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("simulated interruption")
            return FakeResponse({
                "choices": [{
                    "message": {"content": "First answer is durable"},
                    "finish_reason": "stop",
                }],
            })

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_dir, model_path, runtime_path, runtime_manifest = self._fixture(root)
            args = {
                "dataset_artifact_dir": dataset_dir,
                "endpoint": "http://127.0.0.1:8080",
                "model": "fixture-model",
                "model_path": model_path,
                "runtime_binary_path": runtime_path,
                "runtime_manifest_path": runtime_manifest,
                "llama_cpp_revision": "b" * 40,
                "code_revision": "c" * 40,
                "output_path": root / "capture.json",
                "manifest_path": root / "capture-manifest.json",
                "progress_path": root / "capture-progress.ndjson",
                "case_limit": 2,
            }
            with self.assertRaisesRegex(RuntimeError, "inference request failed"):
                runner.capture(**args, opener=interrupted_opener)

            changed_context = dict(args, model="different-model")
            opener = Mock()
            with self.assertRaisesRegex(ValueError, "context"):
                runner.capture(**changed_context, opener=opener)
            opener.assert_not_called()

    def test_rejects_tampered_progress_before_resuming(self):
        calls = 0

        def interrupted_opener(request, timeout):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("simulated interruption")
            return FakeResponse({
                "choices": [{
                    "message": {"content": "First answer is durable"},
                    "finish_reason": "stop",
                }],
            })

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_dir, model_path, runtime_path, runtime_manifest = self._fixture(root)
            args = {
                "dataset_artifact_dir": dataset_dir,
                "endpoint": "http://127.0.0.1:8080",
                "model": "fixture-model",
                "model_path": model_path,
                "runtime_binary_path": runtime_path,
                "runtime_manifest_path": runtime_manifest,
                "llama_cpp_revision": "b" * 40,
                "code_revision": "c" * 40,
                "output_path": root / "capture.json",
                "manifest_path": root / "capture-manifest.json",
                "progress_path": root / "capture-progress.ndjson",
                "case_limit": 2,
            }
            with self.assertRaisesRegex(RuntimeError, "inference request failed"):
                runner.capture(**args, opener=interrupted_opener)

            progress = args["progress_path"].read_text(encoding="utf-8")
            args["progress_path"].write_text(progress.replace("First answer is durable", "Tampered answer"), encoding="utf-8")
            opener = Mock()
            with self.assertRaisesRegex(ValueError, "hash validation"):
                runner.capture(**args, opener=opener)
            opener.assert_not_called()



    def test_rejects_boolean_ordinal_before_resuming(self):
        calls = 0

        def interrupted_opener(request, timeout):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("simulated interruption")
            return FakeResponse({
                "choices": [{
                    "message": {"content": "First answer is durable"},
                    "finish_reason": "stop",
                }],
            })

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_dir, model_path, runtime_path, runtime_manifest = self._fixture(root)
            args = {
                "dataset_artifact_dir": dataset_dir,
                "endpoint": "http://127.0.0.1:8080",
                "model": "fixture-model",
                "model_path": model_path,
                "runtime_binary_path": runtime_path,
                "runtime_manifest_path": runtime_manifest,
                "llama_cpp_revision": "b" * 40,
                "code_revision": "c" * 40,
                "output_path": root / "capture.json",
                "manifest_path": root / "capture-manifest.json",
                "progress_path": root / "capture-progress.ndjson",
                "case_limit": 2,
            }
            with self.assertRaisesRegex(RuntimeError, "inference request failed"):
                runner.capture(**args, opener=interrupted_opener)

            record = json.loads(args["progress_path"].read_text(encoding="utf-8"))
            record["ordinal"] = True
            args["progress_path"].write_text(
                json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            opener = Mock()
            with self.assertRaisesRegex(ValueError, "dataset, context, or hash validation"):
                runner.capture(**args, opener=opener)
            opener.assert_not_called()


if __name__ == "__main__":
    unittest.main()
