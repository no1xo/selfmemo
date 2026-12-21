from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from selfmemo import ModelRuntimeManifest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
CLI_PATH = REPOSITORY_ROOT / "scripts" / "create_runtime_manifest.py"


class RuntimeManifestCliTests(unittest.TestCase):
    def _workspace(self, *, runtime_version: str | None = "llama.cpp 1.2.0 fixture"):
        temporary = tempfile.TemporaryDirectory()
        root = Path(temporary.name)
        model_one = root / "model-00001-of-00002.gguf"
        model_two = root / "model-00002-of-00002.gguf"
        auxiliary = root / "lookup-cache.gguf"
        runtime = root / "llama-server"
        model_one.write_bytes(b"model shard one")
        model_two.write_bytes(b"model shard two")
        auxiliary.write_bytes(b"lookup cache")
        runtime.write_bytes(b"runtime binary")
        config = {
            "model_paths": [str(model_one), str(model_two)],
            "auxiliary_paths": [str(auxiliary)],
            "runtime_binary_path": str(runtime),
            "model_source_uri": "https://models.example.invalid/repository",
            "model_source_revision": "a" * 40,
            "model_license": "fixture-license",
            "runtime_name": "llama.cpp",
            "runtime_version": runtime_version,
            "runtime_revision": "b" * 40,
            "hardware": {"gpu_model": "CPU-only", "vram_bytes": 0},
            "server_options": {
                "threads": 4,
                "max_tokens": 128,
                "lookup_cache_static": auxiliary.name,
            },
        }
        config_path = root / "manifest-input.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        output_path = root / "runtime-manifest.json"
        return temporary, root, config, config_path, output_path, model_one, model_two, auxiliary, runtime

    def _run_cli(self, config_path: Path, output_path: Path, *extra: str):
        return subprocess.run(
            [sys.executable, str(CLI_PATH), "--config", str(config_path), "--output", str(output_path), *extra],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

    def test_cli_generates_and_reverifies_multifile_manifest_without_path_leaks(self):
        temporary, root, config, config_path, output_path, model_one, model_two, auxiliary, runtime = self._workspace()
        with temporary:
            result = self._run_cli(config_path, output_path)
            self.assertEqual(result.returncode, 0, result.stderr)
            summary = json.loads(result.stdout)
            self.assertEqual(summary["status"], "verified")
            self.assertEqual(summary["schema_version"], 2)
            self.assertEqual(summary["model_file_count"], 2)
            self.assertEqual(summary["auxiliary_file_count"], 1)
            manifest_text = output_path.read_text(encoding="utf-8")
            self.assertNotIn(str(root), manifest_text)
            manifest = ModelRuntimeManifest.from_dict(json.loads(manifest_text))
            self.assertTrue(manifest.verify_files(
                [model_one, model_two], runtime, auxiliary_paths=[auxiliary]
            ))

    def test_cli_resolves_relative_paths_from_config_directory(self):
        temporary, _root, config, config_path, output_path, model_one, model_two, auxiliary, runtime = self._workspace()
        with temporary:
            config["model_paths"] = [model_one.name, model_two.name]
            config["auxiliary_paths"] = [auxiliary.name]
            config["runtime_binary_path"] = runtime.name
            config_path.write_text(json.dumps(config), encoding="utf-8")
            result = self._run_cli(config_path, output_path)
            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = ModelRuntimeManifest.from_dict(json.loads(output_path.read_text(encoding="utf-8")))
            self.assertTrue(manifest.verify_files([model_one, model_two], runtime, auxiliary_paths=[auxiliary]))

    def test_cli_detects_runtime_version_from_binary(self):
        temporary, root, config, config_path, output_path, *_rest = self._workspace(runtime_version=None)
        runtime = Path(config["runtime_binary_path"])
        with temporary:
            runtime.write_text("#!/usr/bin/env python3\nprint('llama.cpp version 1.2.0 fixture-build')\n", encoding="utf-8")
            runtime.chmod(runtime.stat().st_mode | 0o111)
            config_path.write_text(json.dumps(config), encoding="utf-8")
            result = self._run_cli(config_path, output_path)
            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertIn("llama.cpp version 1.2.0 fixture-build", manifest["manifest"]["runtime"]["version"])

    def test_cli_resolves_full_runtime_revision_from_local_git_checkout(self):
        temporary, root, config, config_path, output_path, *_rest = self._workspace()
        source = root / "llama.cpp"
        source.mkdir()
        with temporary:
            subprocess.run(["git", "init", "-q", str(source)], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(source), "config", "user.name", "CI Fixture"], check=True)
            subprocess.run(["git", "-C", str(source), "config", "user.email", "ci@example.invalid"], check=True)
            (source / "README.md").write_text("fixture", encoding="utf-8")
            subprocess.run(["git", "-C", str(source), "add", "README.md"], check=True)
            subprocess.run(["git", "-C", str(source), "commit", "-q", "-m", "fixture"], check=True)
            expected_revision = subprocess.run(
                ["git", "-C", str(source), "rev-parse", "HEAD"],
                check=True, capture_output=True, text=True,
            ).stdout.strip()
            config["runtime_revision"] = None
            config["runtime_source_path"] = str(source)
            config_path.write_text(json.dumps(config), encoding="utf-8")
            result = self._run_cli(config_path, output_path)
            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["manifest"]["runtime"]["revision"], expected_revision)
            self.assertNotIn(str(source), output_path.read_text(encoding="utf-8"))

    def test_cli_refuses_to_overwrite_existing_output_without_force(self):
        temporary, _root, _config, config_path, output_path, *_rest = self._workspace()
        with temporary:
            output_path.write_text("preserve-existing", encoding="utf-8")
            result = self._run_cli(config_path, output_path)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(output_path.read_text(encoding="utf-8"), "preserve-existing")

    def test_cli_force_replaces_existing_output_only_after_verification(self):
        temporary, _root, _config, config_path, output_path, *_rest = self._workspace()
        with temporary:
            output_path.write_text("old", encoding="utf-8")
            result = self._run_cli(config_path, output_path, "--force")
            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = ModelRuntimeManifest.from_dict(json.loads(output_path.read_text(encoding="utf-8")))
            self.assertTrue(manifest.verify())

    def test_cli_rejects_unknown_config_keys(self):
        temporary, _root, config, config_path, output_path, *_rest = self._workspace()
        with temporary:
            config["unexpected"] = "must fail"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            result = self._run_cli(config_path, output_path)
            self.assertEqual(result.returncode, 2)
            self.assertFalse(output_path.exists())

    def test_cli_rejects_missing_full_runtime_revision(self):
        temporary, _root, config, config_path, output_path, *_rest = self._workspace()
        with temporary:
            config["runtime_revision"] = None
            config_path.write_text(json.dumps(config), encoding="utf-8")
            result = self._run_cli(config_path, output_path)
            self.assertEqual(result.returncode, 2)
            self.assertFalse(output_path.exists())


if __name__ == "__main__":
    unittest.main()
