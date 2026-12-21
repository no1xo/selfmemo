"""Content-addressed model, auxiliary-artifact, and runtime provenance."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
from typing import Mapping
from urllib.parse import urlsplit


_SCHEMA = "selfmemo.model-runtime-manifest"
_SCHEMA_VERSION = 2
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_REVISION_RE = re.compile(r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})")


def _canonical(value: object) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False,
    )


def _digest(value: object) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _valid_source_uri(value: object) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        parsed = urlsplit(value)
        return (
            parsed.scheme in {"https", "http"}
            and bool(parsed.hostname)
            and parsed.username is None
            and parsed.password is None
            and not parsed.query
            and not parsed.fragment
        )
    except ValueError:
        return False


def _reject_secret_fields(value: object, path: str = "server_options") -> None:
    forbidden_fragments = (
        "password", "secret", "credential", "authorization",
        "api_key", "apikey", "private_key", "access_key",
    )
    if isinstance(value, Mapping):
        for key, child in value.items():
            normalized = re.sub(r"[^a-z0-9]+", "_", key.lower()) if isinstance(key, str) else ""
            parts = set(normalized.split("_"))
            if (
                any(fragment in normalized for fragment in forbidden_fragments)
                or "token" in parts
                or ("access" in parts and "tokens" in parts)
            ):
                raise ValueError(f"{path} contains a secret-bearing field")
            _reject_secret_fields(child, f"{path}.{key}")
    elif isinstance(value, str):
        normalized_path = value.replace("\\", "/")
        if (
            Path(value).is_absolute()
            or value.startswith("\\\\")
            or re.match(r"^[A-Za-z]:[\\/]", value)
            or normalized_path.startswith("~/")
        ):
            raise ValueError(f"{path} contains an absolute local path")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _reject_secret_fields(child, f"{path}[{index}]")


def _normalise_paths(
    value: str | Path | Sequence[str | Path] | None,
    name: str,
    *,
    allow_empty: bool = False,
) -> list[Path]:
    if value is None:
        values: list[str | Path] = []
    elif isinstance(value, (str, Path)):
        values = [value]
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        values = list(value)
    else:
        raise TypeError(f"{name} must be a path or a sequence of paths")
    if not values:
        if allow_empty:
            return []
        raise ValueError(f"{name} must contain at least one file")
    paths = [Path(item) for item in values]
    for path in paths:
        if not path.is_file() or path.stat().st_size <= 0:
            raise ValueError(f"{name} must identify non-empty files")
    names = [path.name for path in paths]
    if len(names) != len(set(names)):
        raise ValueError(f"{name} must not contain duplicate basenames")
    return sorted(paths, key=lambda path: path.name)


def _file_record(path: Path) -> dict[str, object]:
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    after = path.stat()
    before_identity = (
        before.st_dev, before.st_ino, before.st_size,
        before.st_mtime_ns, before.st_ctime_ns,
    )
    after_identity = (
        after.st_dev, after.st_ino, after.st_size,
        after.st_mtime_ns, after.st_ctime_ns,
    )
    if before_identity != after_identity:
        raise ValueError(f"file changed while hashing: {path.name}")
    return {
        "filename": path.name,
        "size_bytes": after.st_size,
        "sha256": digest.hexdigest(),
    }


def _valid_file_records(value: object) -> list[dict[str, object]] | None:
    if not isinstance(value, list) or not value:
        return None
    records: list[dict[str, object]] = []
    names: set[str] = set()
    expected_keys = {"filename", "size_bytes", "sha256"}
    for item in value:
        if not isinstance(item, Mapping) or set(item.keys()) != expected_keys:
            return None
        filename = item.get("filename")
        size = item.get("size_bytes")
        digest = item.get("sha256")
        if (
            not isinstance(filename, str)
            or not filename
            or Path(filename).name != filename
            or "/" in filename
            or "\\" in filename
            or filename in names
            or isinstance(size, bool)
            or not isinstance(size, int)
            or size <= 0
            or not isinstance(digest, str)
            or _SHA256_RE.fullmatch(digest) is None
        ):
            return None
        names.add(filename)
        records.append({
            "filename": filename,
            "size_bytes": size,
            "sha256": digest,
        })
    if records != sorted(records, key=lambda item: str(item["filename"])):
        return None
    return records


def capture_host_metadata() -> dict[str, object]:
    """Capture portable host facts; GPU details must be supplied by the caller."""
    ram_total_bytes = None
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    ram_total_bytes = int(parts[1]) * 1024
                break
    return {
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "logical_cpu_count": os.cpu_count(),
        "ram_total_bytes": ram_total_bytes,
    }


@dataclass(frozen=True, slots=True)
class ModelRuntimeManifest:
    """Verified sidecar binding model shards, auxiliary files, and runtime.

    Absolute local paths are intentionally excluded. The manifest is a
    content-addressed record, not a digital signature or proof of source claims.
    """

    manifest: Mapping[str, object]
    manifest_sha256: str

    @classmethod
    def create_from_files(
        cls,
        model_path: str | Path | Sequence[str | Path],
        runtime_binary_path: str | Path,
        *,
        auxiliary_paths: Sequence[str | Path] = (),
        model_source_uri: str,
        model_source_revision: str,
        model_license: str,
        runtime_name: str,
        runtime_version: str,
        runtime_revision: str,
        hardware: Mapping[str, object] | None = None,
        server_options: Mapping[str, object] | None = None,
        created_at: str | None = None,
    ) -> "ModelRuntimeManifest":
        model_paths = _normalise_paths(model_path, "model_path")
        extra_paths = _normalise_paths(auxiliary_paths, "auxiliary_paths", allow_empty=True)
        runtime_path = Path(runtime_binary_path)
        if not runtime_path.is_file() or runtime_path.stat().st_size <= 0:
            raise ValueError("runtime_binary_path must identify a non-empty runtime file")
        all_names = [path.name for path in model_paths + extra_paths]
        if len(all_names) != len(set(all_names)):
            raise ValueError("model_path and auxiliary_paths must not share basenames")

        model_uri = model_source_uri.strip() if isinstance(model_source_uri, str) else model_source_uri
        if not _valid_source_uri(model_uri):
            raise ValueError("model_source_uri must be an HTTP(S) URL without credentials, query, or fragment")
        model_revision = model_source_revision.strip() if isinstance(model_source_revision, str) else model_source_revision
        if not isinstance(model_revision, str) or _REVISION_RE.fullmatch(model_revision) is None:
            raise ValueError("model_source_revision must be a full 40- or 64-character hexadecimal revision")
        license_name = model_license.strip() if isinstance(model_license, str) else model_license
        if not isinstance(license_name, str) or not license_name:
            raise ValueError("model_license must be a non-empty string")
        runtime_id = runtime_name.strip() if isinstance(runtime_name, str) else runtime_name
        runtime_ver = runtime_version.strip() if isinstance(runtime_version, str) else runtime_version
        runtime_rev = runtime_revision.strip() if isinstance(runtime_revision, str) else runtime_revision
        if not isinstance(runtime_id, str) or not runtime_id:
            raise ValueError("runtime_name must be a non-empty string")
        if not isinstance(runtime_ver, str) or not runtime_ver:
            raise ValueError("runtime_version must be a non-empty string")
        if not isinstance(runtime_rev, str) or _REVISION_RE.fullmatch(runtime_rev) is None:
            raise ValueError("runtime_revision must be a full 40- or 64-character hexadecimal revision")
        if hardware is not None and not isinstance(hardware, Mapping):
            raise TypeError("hardware must be a mapping")
        if server_options is not None and not isinstance(server_options, Mapping):
            raise TypeError("server_options must be a mapping")
        host = dict(hardware) if hardware is not None else capture_host_metadata()
        options = dict(server_options or {})
        _canonical(host)
        _canonical(options)
        _reject_secret_fields(host, path="hardware")
        _reject_secret_fields(options)

        if created_at is None:
            timestamp = datetime.now(timezone.utc).isoformat()
        else:
            parsed = datetime.fromisoformat(str(created_at).replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                raise ValueError("created_at must include a timezone")
            timestamp = parsed.astimezone(timezone.utc).isoformat()

        model_records = [_file_record(path) for path in model_paths]
        auxiliary_records = [_file_record(path) for path in extra_paths]
        primary = model_records[0]
        runtime_record = _file_record(runtime_path)
        manifest: dict[str, object] = {
            "schema": _SCHEMA,
            "schema_version": _SCHEMA_VERSION,
            "model": {
                **primary,
                "files": model_records,
                "total_size_bytes": sum(int(item["size_bytes"]) for item in model_records),
                "files_sha256": _digest(model_records),
                "source_uri": model_uri,
                "source_revision": model_revision,
                "license": license_name,
            },
            "auxiliary_artifacts": auxiliary_records,
            "auxiliary_total_size_bytes": sum(int(item["size_bytes"]) for item in auxiliary_records),
            "auxiliary_artifacts_sha256": _digest(auxiliary_records),
            "runtime": {
                "name": runtime_id,
                "version": runtime_ver,
                "revision": runtime_rev,
                "binary_filename": runtime_record["filename"],
                "binary_size_bytes": runtime_record["size_bytes"],
                "binary_sha256": runtime_record["sha256"],
            },
            "hardware": host,
            "server_options": options,
            "created_at": timestamp,
        }
        result = cls(manifest=manifest, manifest_sha256=_digest(manifest))
        if not result.verify():
            raise ValueError("created model runtime manifest failed self-verification")
        return result

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "ModelRuntimeManifest":
        if not isinstance(payload, Mapping):
            raise TypeError("payload must be a mapping")
        if set(payload.keys()) != {"schema", "schema_version", "manifest", "integrity"}:
            raise ValueError("model runtime manifest envelope has unexpected fields")
        version = payload.get("schema_version")
        if (
            payload.get("schema") != _SCHEMA
            or isinstance(version, bool)
            or version not in {1, _SCHEMA_VERSION}
        ):
            raise ValueError("unsupported model runtime manifest schema")
        manifest = payload.get("manifest")
        integrity = payload.get("integrity")
        if not isinstance(manifest, Mapping) or not isinstance(integrity, Mapping):
            raise ValueError("model runtime manifest is missing its manifest or integrity object")
        if set(integrity.keys()) != {"manifest_sha256"}:
            raise ValueError("manifest integrity object has unexpected fields")
        if manifest.get("schema") != _SCHEMA or manifest.get("schema_version") != version:
            raise ValueError("manifest schema does not match its envelope")
        digest = integrity.get("manifest_sha256")
        if not isinstance(digest, str) or _SHA256_RE.fullmatch(digest) is None:
            raise ValueError("manifest_sha256 must be a lowercase SHA-256 digest")
        result = cls(manifest=dict(manifest), manifest_sha256=digest)
        if not result.verify():
            raise ValueError("model runtime manifest digest mismatch")
        return result

    def verify(self) -> bool:
        """Verify schema, artifact metadata safety, and canonical manifest digest."""
        if not isinstance(self.manifest_sha256, str) or _SHA256_RE.fullmatch(self.manifest_sha256) is None:
            return False
        try:
            version = self.manifest.get("schema_version")
            if (
                self.manifest.get("schema") != _SCHEMA
                or isinstance(version, bool)
                or version not in {1, _SCHEMA_VERSION}
            ):
                return False
            if version == 1:
                expected_manifest_keys = {"schema", "schema_version", "model", "runtime", "hardware", "server_options", "created_at"}
                expected_model_keys = {"filename", "size_bytes", "sha256", "source_uri", "source_revision", "license"}
            else:
                expected_manifest_keys = {
                    "schema", "schema_version", "model", "auxiliary_artifacts",
                    "auxiliary_total_size_bytes", "auxiliary_artifacts_sha256",
                    "runtime", "hardware", "server_options", "created_at",
                }
                expected_model_keys = {
                    "filename", "size_bytes", "sha256", "files", "total_size_bytes",
                    "files_sha256", "source_uri", "source_revision", "license",
                }
            if set(self.manifest.keys()) != expected_manifest_keys:
                return False
            model = self.manifest.get("model")
            runtime = self.manifest.get("runtime")
            if not isinstance(model, Mapping) or set(model.keys()) != expected_model_keys:
                return False
            if not isinstance(runtime, Mapping) or set(runtime.keys()) != {
                "name", "version", "revision", "binary_filename",
                "binary_size_bytes", "binary_sha256",
            }:
                return False
            for metadata, digest_key, size_key, filename_key in (
                (model, "sha256", "size_bytes", "filename"),
                (runtime, "binary_sha256", "binary_size_bytes", "binary_filename"),
            ):
                digest = metadata.get(digest_key)
                size = metadata.get(size_key)
                filename = metadata.get(filename_key)
                if (
                    not isinstance(digest, str)
                    or _SHA256_RE.fullmatch(digest) is None
                    or isinstance(size, bool)
                    or not isinstance(size, int)
                    or size <= 0
                    or not isinstance(filename, str)
                    or not filename
                    or Path(filename).name != filename
                    or "/" in filename
                    or "\\" in filename
                ):
                    return False
            if not _valid_source_uri(model.get("source_uri")):
                return False
            if not isinstance(model.get("license"), str) or not model["license"].strip():
                return False
            model_revision = model.get("source_revision")
            runtime_revision = runtime.get("revision")
            if not isinstance(model_revision, str) or _REVISION_RE.fullmatch(model_revision) is None:
                return False
            if not isinstance(runtime_revision, str) or _REVISION_RE.fullmatch(runtime_revision) is None:
                return False
            for field in ("name", "version"):
                if not isinstance(runtime.get(field), str) or not runtime[field].strip():
                    return False
            hardware = self.manifest.get("hardware")
            options = self.manifest.get("server_options")
            if not isinstance(hardware, Mapping) or not isinstance(options, Mapping):
                return False
            _reject_secret_fields(hardware, path="hardware")
            _reject_secret_fields(options)

            if version == 1:
                if "files" in model or "auxiliary_artifacts" in self.manifest:
                    return False
            else:
                model_files = _valid_file_records(model.get("files"))
                if model_files is None or model_files[0] != {
                    "filename": model.get("filename"),
                    "size_bytes": model.get("size_bytes"),
                    "sha256": model.get("sha256"),
                }:
                    return False
                if (
                    isinstance(model.get("total_size_bytes"), bool)
                    or model.get("total_size_bytes") != sum(int(item["size_bytes"]) for item in model_files)
                    or model.get("files_sha256") != _digest(model_files)
                ):
                    return False
                auxiliary = self.manifest.get("auxiliary_artifacts")
                if not isinstance(auxiliary, list):
                    return False
                if auxiliary:
                    valid_auxiliary = _valid_file_records(auxiliary)
                    if valid_auxiliary is None:
                        return False
                else:
                    valid_auxiliary = []
                if set(item["filename"] for item in model_files) & set(item["filename"] for item in valid_auxiliary):
                    return False
                if (
                    isinstance(self.manifest.get("auxiliary_total_size_bytes"), bool)
                    or self.manifest.get("auxiliary_total_size_bytes") != sum(int(item["size_bytes"]) for item in valid_auxiliary)
                    or self.manifest.get("auxiliary_artifacts_sha256") != _digest(valid_auxiliary)
                ):
                    return False

            created_at = self.manifest.get("created_at")
            if not isinstance(created_at, str):
                return False
            parsed_created_at = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
            if parsed_created_at.tzinfo is None:
                return False
            return _digest(dict(self.manifest)) == self.manifest_sha256
        except (TypeError, ValueError):
            return False

    def verify_files(
        self,
        model_path: str | Path | Sequence[str | Path],
        runtime_binary_path: str | Path,
        *,
        auxiliary_paths: Sequence[str | Path] = (),
    ) -> bool:
        if not self.verify():
            return False
        runtime_path = Path(runtime_binary_path)
        runtime_meta = self.manifest.get("runtime")
        model_meta = self.manifest.get("model")
        if not isinstance(runtime_meta, Mapping) or not isinstance(model_meta, Mapping):
            return False
        try:
            runtime_record = _file_record(runtime_path)
            if (
                runtime_record["filename"] != runtime_meta.get("binary_filename")
                or runtime_record["size_bytes"] != runtime_meta.get("binary_size_bytes")
                or runtime_record["sha256"] != runtime_meta.get("binary_sha256")
            ):
                return False
            version = self.manifest.get("schema_version")
            if version == 1:
                model_paths = _normalise_paths(model_path, "model_path")
                if len(model_paths) != 1 or auxiliary_paths:
                    return False
                model_record = _file_record(model_paths[0])
                return (
                    model_record["filename"] == model_meta.get("filename")
                    and model_record["size_bytes"] == model_meta.get("size_bytes")
                    and model_record["sha256"] == model_meta.get("sha256")
                )

            model_paths = _normalise_paths(model_path, "model_path")
            extra_paths = _normalise_paths(auxiliary_paths, "auxiliary_paths", allow_empty=True)
            all_names = [path.name for path in model_paths + extra_paths]
            if len(all_names) != len(set(all_names)):
                return False
            model_records = [_file_record(path) for path in model_paths]
            auxiliary_records = [_file_record(path) for path in extra_paths]
            return (
                model_records == model_meta.get("files")
                and auxiliary_records == self.manifest.get("auxiliary_artifacts")
            )
        except (OSError, TypeError, ValueError):
            return False

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _SCHEMA,
            "schema_version": self.manifest.get("schema_version"),
            "manifest": dict(self.manifest),
            "integrity": {"manifest_sha256": self.manifest_sha256},
        }

    def to_json(self, *, indent: int = 2) -> str:
        if isinstance(indent, bool) or not isinstance(indent, int) or indent < 0:
            raise ValueError("indent must be a non-negative integer")
        return json.dumps(
            self.to_dict(), ensure_ascii=False, sort_keys=True,
            indent=indent, allow_nan=False,
        )
