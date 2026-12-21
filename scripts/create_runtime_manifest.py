#!/usr/bin/env python3
"""Create and locally verify a schema-v2 selfmemo model/runtime manifest."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Mapping

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from selfmemo import ModelRuntimeManifest, capture_host_metadata  # noqa: E402


REQUIRED_KEYS = {
    "model_paths",
    "runtime_binary_path",
    "model_source_uri",
    "model_source_revision",
    "model_license",
    "runtime_name",
}
OPTIONAL_KEYS = {
    "auxiliary_paths",
    "runtime_version",
    "runtime_revision",
    "runtime_source_path",
    "hardware",
    "server_options",
    "created_at",
}
FULL_REVISION = re.compile(r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})")


def _required_text(config: Mapping[str, object], key: str) -> str:
    value = config.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string")
    return value.strip()


def _path_list(config: Mapping[str, object], key: str, *, required: bool) -> list[str]:
    value = config.get(key)
    if value is None and not required:
        return []
    if not isinstance(value, list) or (required and not value):
        raise ValueError(f"{key} must be a {'non-empty ' if required else ''}JSON array of file paths")
    if any(not isinstance(item, str) or not item.strip() for item in value):
        raise ValueError(f"{key} must contain only non-empty path strings")
    return [item.strip() for item in value]


def _resolve_runtime_revision(config: Mapping[str, object]) -> str:
    configured = config.get("runtime_revision")
    source_path = config.get("runtime_source_path")
    detected = None
    if source_path is not None:
        if not isinstance(source_path, str) or not source_path.strip():
            raise ValueError("runtime_source_path must be a non-empty path string")
        result = subprocess.run(
            ["git", "-C", source_path, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if result.returncode != 0:
            raise ValueError("could not resolve runtime_source_path to a Git commit")
        detected = result.stdout.strip()
        if FULL_REVISION.fullmatch(detected) is None:
            raise ValueError("runtime_source_path did not return a full 40/64-character Git revision")
    if configured is not None:
        if not isinstance(configured, str) or FULL_REVISION.fullmatch(configured.strip()) is None:
            raise ValueError("runtime_revision must be a full 40/64-character hexadecimal revision")
        configured = configured.strip()
    if configured and detected and configured.lower() != detected.lower():
        raise ValueError("runtime_revision does not match runtime_source_path HEAD")
    revision = configured or detected
    if revision is None:
        raise ValueError("provide runtime_revision or runtime_source_path")
    return revision


def _resolve_runtime_version(config: Mapping[str, object], runtime_binary: str) -> str:
    configured = config.get("runtime_version")
    if configured is not None:
        if not isinstance(configured, str) or not configured.strip():
            raise ValueError("runtime_version must be a non-empty string or null")
        return configured.strip()
    result = subprocess.run(
        [runtime_binary, "--version"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    output = "\n".join(part.strip() for part in (result.stdout, result.stderr) if part.strip())
    if result.returncode != 0 or not output:
        raise ValueError("runtime binary --version failed; provide runtime_version explicitly")
    return output[:4096]


def load_config(path: Path) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("could not read manifest input JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError("manifest input must be a JSON object")
    unknown = set(payload) - REQUIRED_KEYS - OPTIONAL_KEYS
    missing = REQUIRED_KEYS - set(payload)
    if unknown:
        raise ValueError(f"manifest input contains unsupported keys: {sorted(unknown)}")
    if missing:
        raise ValueError(f"manifest input is missing required keys: {sorted(missing)}")
    return payload


def _resolve_local_paths(config: Mapping[str, object], config_path: Path) -> dict[str, object]:
    resolved = dict(config)
    base = config_path.resolve().parent
    for key in ("model_paths", "auxiliary_paths"):
        values = resolved.get(key)
        if values is None:
            continue
        if not isinstance(values, list):
            raise ValueError(f"{key} must be a JSON array of file paths")
        resolved[key] = [
            str((base / Path(value).expanduser()).resolve())
            if not Path(value).expanduser().is_absolute()
            else str(Path(value).expanduser())
            for value in values
        ]
    for key in ("runtime_binary_path", "runtime_source_path"):
        value = resolved.get(key)
        if isinstance(value, str) and value.strip():
            path = Path(value).expanduser()
            resolved[key] = str(path.resolve() if path.is_absolute() else (base / path).resolve())
    return resolved


def create_manifest(config: Mapping[str, object]) -> ModelRuntimeManifest:
    model_paths = _path_list(config, "model_paths", required=True)
    auxiliary_paths = _path_list(config, "auxiliary_paths", required=False)
    runtime_binary = _required_text(config, "runtime_binary_path")
    runtime_revision = _resolve_runtime_revision(config)
    runtime_version = _resolve_runtime_version(config, runtime_binary)

    hardware_config = config.get("hardware", {})
    if not isinstance(hardware_config, Mapping):
        raise ValueError("hardware must be a JSON object")
    server_options = config.get("server_options", {})
    if not isinstance(server_options, Mapping):
        raise ValueError("server_options must be a JSON object")
    hardware = {**capture_host_metadata(), **dict(hardware_config)}

    return ModelRuntimeManifest.create_from_files(
        model_path=model_paths,
        runtime_binary_path=runtime_binary,
        auxiliary_paths=auxiliary_paths,
        model_source_uri=_required_text(config, "model_source_uri"),
        model_source_revision=_required_text(config, "model_source_revision"),
        model_license=_required_text(config, "model_license"),
        runtime_name=_required_text(config, "runtime_name"),
        runtime_version=runtime_version,
        runtime_revision=runtime_revision,
        hardware=hardware,
        server_options=dict(server_options),
        created_at=config.get("created_at"),
    )


def run(config_path: Path, output_path: Path, *, force: bool = False) -> dict[str, object]:
    if config_path.resolve() == output_path.resolve():
        raise ValueError("config and output paths must be different")
    if output_path.exists() and not force:
        raise FileExistsError("output already exists; pass --force to replace it")
    config = _resolve_local_paths(load_config(config_path), config_path)
    manifest = create_manifest(config)
    model_paths = _path_list(config, "model_paths", required=True)
    auxiliary_paths = _path_list(config, "auxiliary_paths", required=False)
    runtime_binary = _required_text(config, "runtime_binary_path")
    if not manifest.verify_files(model_paths, runtime_binary, auxiliary_paths=auxiliary_paths):
        raise ValueError("generated manifest did not verify against the exact local file set")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(output_path.name + ".tmp")
    try:
        temporary_path.write_text(manifest.to_json() + "\n", encoding="utf-8")
        reloaded = ModelRuntimeManifest.from_dict(json.loads(temporary_path.read_text(encoding="utf-8")))
        if not reloaded.verify_files(model_paths, runtime_binary, auxiliary_paths=auxiliary_paths):
            raise ValueError("written manifest failed read-back verification")
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    model_files = reloaded.manifest["model"]["files"]
    auxiliary_files = reloaded.manifest["auxiliary_artifacts"]
    return {
        "status": "verified",
        "schema_version": reloaded.manifest["schema_version"],
        "model_file_count": len(model_files),
        "auxiliary_file_count": len(auxiliary_files),
        "runtime_binary_sha256": reloaded.manifest["runtime"]["binary_sha256"],
        "manifest_sha256": reloaded.manifest_sha256,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="local JSON input; absolute paths are not copied into the manifest")
    parser.add_argument("--output", type=Path, default=Path("runtime-manifest.json"))
    parser.add_argument("--force", action="store_true", help="replace an existing output file")
    args = parser.parse_args()
    try:
        summary = run(args.config, args.output, force=args.force)
    except (FileExistsError, OSError, TypeError, ValueError, subprocess.TimeoutExpired) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
