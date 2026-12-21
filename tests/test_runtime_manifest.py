import json
import tempfile
import unittest
from pathlib import Path

from selfmemo.runtime_manifest import ModelRuntimeManifest


class ModelRuntimeManifestTests(unittest.TestCase):
    def create_manifest(self, directory):
        model = Path(directory) / "model.gguf"
        runtime = Path(directory) / "llama-server"
        model.write_bytes(b"verified model fixture")
        runtime.write_bytes(b"verified runtime fixture")
        manifest = ModelRuntimeManifest.create_from_files(
            model,
            runtime,
            model_source_uri="https://models.example.invalid/model",
            model_source_revision="a" * 40,
            model_license="fixture-license",
            runtime_name="llama.cpp",
            runtime_version="1.2.0",
            runtime_revision="b" * 40,
            hardware={"system": "test", "logical_cpu_count": 4},
            server_options={"threads": 4, "context_length": 2048},
            created_at="2026-12-21T00:00:00+00:00",
        )
        return model, runtime, manifest

    def test_manifest_is_deterministic_and_omits_absolute_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            model, runtime, manifest = self.create_manifest(directory)
            payload = manifest.to_dict()
            self.assertTrue(manifest.verify())
            self.assertTrue(manifest.verify_files(model, runtime))
            self.assertEqual(payload["manifest"]["model"]["filename"], "model.gguf")
            self.assertNotIn(directory, manifest.to_json())
            restored = ModelRuntimeManifest.from_dict(json.loads(manifest.to_json()))
            self.assertEqual(restored.manifest_sha256, manifest.manifest_sha256)

    def test_verify_files_detects_model_or_runtime_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            model, runtime, manifest = self.create_manifest(directory)
            model.write_bytes(b"tampered model")
            self.assertFalse(manifest.verify_files(model, runtime))
            model.write_bytes(b"verified model fixture")
            runtime.write_bytes(b"tampered runtime")
            self.assertFalse(manifest.verify_files(model, runtime))

    def test_manifest_rejects_secret_bearing_server_options(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.gguf"
            runtime = Path(directory) / "llama-server"
            model.write_bytes(b"model")
            runtime.write_bytes(b"runtime")
            with self.assertRaisesRegex(ValueError, "secret-bearing"):
                ModelRuntimeManifest.create_from_files(
                    model,
                    runtime,
                    model_source_uri="https://models.example.invalid/model",
                    model_source_revision="a" * 40,
                    model_license="fixture-license",
                    runtime_name="llama.cpp",
                    runtime_version="1.2.0",
                    runtime_revision="b" * 40,
                    server_options={"api_key": "must-not-be-recorded"},
                )

    def test_manifest_rejects_absolute_paths_in_server_options(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.gguf"
            runtime = Path(directory) / "llama-server"
            model.write_bytes(b"model")
            runtime.write_bytes(b"runtime")
            with self.assertRaisesRegex(ValueError, "absolute local path"):
                ModelRuntimeManifest.create_from_files(
                    model,
                    runtime,
                    model_source_uri="https://models.example.invalid/model",
                    model_source_revision="a" * 40,
                    model_license="fixture-license",
                    runtime_name="llama.cpp",
                    runtime_version="1.2.0",
                    runtime_revision="b" * 40,
                    server_options={"model_path": str(model)},
                )

    def test_manifest_rejects_absolute_paths_and_secrets_in_hardware_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.gguf"
            runtime = Path(directory) / "llama-server"
            model.write_bytes(b"model")
            runtime.write_bytes(b"runtime")
            with self.assertRaisesRegex(ValueError, "absolute local path"):
                ModelRuntimeManifest.create_from_files(
                    model, runtime,
                    model_source_uri="https://models.example.invalid/model",
                    model_source_revision="a" * 40,
                    model_license="fixture-license",
                    runtime_name="llama.cpp",
                    runtime_version="1.2.0",
                    runtime_revision="b" * 40,
                    hardware={"device_path": str(model)},
                )
            with self.assertRaisesRegex(ValueError, "secret-bearing"):
                ModelRuntimeManifest.create_from_files(
                    model, runtime,
                    model_source_uri="https://models.example.invalid/model",
                    model_source_revision="a" * 40,
                    model_license="fixture-license",
                    runtime_name="llama.cpp",
                    runtime_version="1.2.0",
                    runtime_revision="b" * 40,
                    hardware={"api-key": "must-not-be-recorded"},
                )

    def test_manifest_rejects_credentialed_or_local_source_uris(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.gguf"
            runtime = Path(directory) / "llama-server"
            model.write_bytes(b"model")
            runtime.write_bytes(b"runtime")
            for uri in ("file:///tmp/model.gguf", "https://user:password@example.invalid/model"):
                with self.subTest(uri=uri):
                    with self.assertRaisesRegex(ValueError, "HTTP\\(S\\) URL"):
                        ModelRuntimeManifest.create_from_files(
                            model, runtime,
                            model_source_uri=uri,
                            model_source_revision="a" * 40,
                            model_license="fixture-license",
                            runtime_name="llama.cpp",
                            runtime_version="1.2.0",
                            runtime_revision="b" * 40,
                        )

    def test_manifest_allows_non_secret_tokenizer_and_generation_options(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.gguf"
            runtime = Path(directory) / "llama-server"
            model.write_bytes(b"model")
            runtime.write_bytes(b"runtime")
            manifest = ModelRuntimeManifest.create_from_files(
                model, runtime,
                model_source_uri="https://models.example.invalid/model",
                model_source_revision="a" * 40,
                model_license="fixture-license",
                runtime_name="llama.cpp",
                runtime_version="1.2.0",
                runtime_revision="b" * 40,
                server_options={"max_tokens": 128, "tokenizer": "llama"},
            )
            self.assertTrue(manifest.verify())

    def test_manifest_rejects_additional_secret_key_variants(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.gguf"
            runtime = Path(directory) / "llama-server"
            model.write_bytes(b"model")
            runtime.write_bytes(b"runtime")
            for options in ({"client_secret": "x"}, {"client_token": "x"}, {"private-key": "x"}, {"credential_file": "x"}):
                with self.subTest(options=options):
                    with self.assertRaisesRegex(ValueError, "secret-bearing"):
                        ModelRuntimeManifest.create_from_files(
                            model, runtime,
                            model_source_uri="https://models.example.invalid/model",
                            model_source_revision="a" * 40,
                            model_license="fixture-license",
                            runtime_name="llama.cpp",
                            runtime_version="1.2.0",
                            runtime_revision="b" * 40,
                            server_options=options,
                        )

    def test_rejects_unpinned_model_and_runtime_revisions(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.gguf"
            runtime = Path(directory) / "llama-server"
            model.write_bytes(b"model")
            runtime.write_bytes(b"runtime")
            with self.assertRaisesRegex(ValueError, "model_source_revision"):
                ModelRuntimeManifest.create_from_files(
                    model, runtime,
                    model_source_uri="https://models.example.invalid/model",
                    model_source_revision="main",
                    model_license="fixture-license",
                    runtime_name="llama.cpp",
                    runtime_version="1.2.0",
                    runtime_revision="b" * 40,
                )
            with self.assertRaisesRegex(ValueError, "model_source_revision"):
                ModelRuntimeManifest.create_from_files(
                    model, runtime,
                    model_source_uri="https://models.example.invalid/model",
                    model_source_revision="abcdef0",
                    model_license="fixture-license",
                    runtime_name="llama.cpp",
                    runtime_version="1.2.0",
                    runtime_revision="b" * 40,
                )
            with self.assertRaisesRegex(ValueError, "runtime_revision"):
                ModelRuntimeManifest.create_from_files(
                    model, runtime,
                    model_source_uri="https://models.example.invalid/model",
                    model_source_revision="a" * 40,
                    model_license="fixture-license",
                    runtime_name="llama.cpp",
                    runtime_version="1.2.0",
                    runtime_revision="unknown",
                )

    def test_verify_rejects_naive_manifest_timestamp(self):
        with tempfile.TemporaryDirectory() as directory:
            model, runtime, manifest = self.create_manifest(directory)
            payload = manifest.to_dict()
            payload["manifest"]["created_at"] = "2026-12-21T00:00:00"
            import hashlib
            import json
            canonical = json.dumps(payload["manifest"], ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
            payload["integrity"]["manifest_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                ModelRuntimeManifest.from_dict(payload)

    def test_from_dict_rejects_tampered_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            _, _, manifest = self.create_manifest(directory)
            payload = manifest.to_dict()
            payload["manifest"]["model"]["sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                ModelRuntimeManifest.from_dict(payload)


    def test_manifest_rejects_home_relative_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.gguf"
            runtime = Path(directory) / "llama-server"
            model.write_bytes(b"model")
            runtime.write_bytes(b"runtime")
            for path_value in ("~/private/model.gguf", "~\\\\private\\\\model.gguf"):
                with self.subTest(path_value=path_value):
                    with self.assertRaisesRegex(ValueError, "absolute local path"):
                        ModelRuntimeManifest.create_from_files(
                            model, runtime,
                            model_source_uri="https://models.example.invalid/model",
                            model_source_revision="a" * 40,
                            model_license="fixture-license",
                            runtime_name="llama.cpp",
                            runtime_version="1.2.0",
                            runtime_revision="b" * 40,
                            server_options={"config_path": path_value},
                        )

    def test_from_dict_rejects_credentialed_source_uri_even_with_valid_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            _, _, manifest = self.create_manifest(directory)
            payload = manifest.to_dict()
            payload["manifest"]["model"]["source_uri"] = "https://user:password@example.invalid/model"
            canonical = json.dumps(
                payload["manifest"], ensure_ascii=False, sort_keys=True,
                separators=(",", ":"), allow_nan=False,
            )
            import hashlib
            payload["integrity"]["manifest_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                ModelRuntimeManifest.from_dict(payload)



if __name__ == "__main__":
    unittest.main()
