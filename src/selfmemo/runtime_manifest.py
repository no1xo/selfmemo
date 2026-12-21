"""Content-addressed model and runtime provenance for factuality evaluation."""
from __future__ import annotations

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


def _canonical(value: object) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False,
    )


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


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
        )
    except ValueError:
        return False


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


@dataclass(frozen=True, slots=True)
class ModelRuntimeManifest:
    """Verified sidecar binding exact model/runtime files to host and server settings.

    Absolute local paths are intentionally excluded. The manifest is a
    content-addressed record, not a digital signature or proof of source claims.
    """

    manifest: Mapping[str, object]
    manifest_sha256: str

    @classmethod
    def create_from_files(
        cls,
        model_path: str | Path,
        runtime_binary_path: str | Path,
        *,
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
        model = Path(model_path)
        runtime = Path(runtime_binary_path)
        if not model.is_file() or model.stat().st_size <= 0:
            raise ValueError("model_path must identify a non-empty model file")
        if not runtime.is_file() or runtime.stat().st_size <= 0:
            raise ValueError("runtime_binary_path must identify a non-empty runtime file")

        model_uri = _text(model_source_uri, "model_source_uri")
        if not _valid_source_uri(model_uri):
            raise ValueError("model_source_uri must be an HTTP(S) URL without embedded credentials")
        model_revision = _text(model_source_revision, "model_source_revision")
        if re.fullmatch(r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})", model_revision) is None:
            raise ValueError("model_source_revision must be a full 40- or 64-character hexadecimal revision")
        license_name = _text(model_license, "model_license")
        runtime_id = _text(runtime_name, "runtime_name")
        runtime_ver = _text(runtime_version, "runtime_version")
        runtime_rev = _text(runtime_revision, "runtime_revision")
        if re.fullmatch(r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})", runtime_rev) is None:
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
            parsed = datetime.fromisoformat(_text(created_at, "created_at").replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                raise ValueError("created_at must include a timezone")
            timestamp = parsed.astimezone(timezone.utc).isoformat()

        manifest: dict[str, object] = {
            "schema": "selfmemo.model-runtime-manifest",
            "schema_version": 1,
            "model": {
                "filename": model.name,
                "size_bytes": model.stat().st_size,
                "sha256": _file_sha256(model),
                "source_uri": model_uri,
                "source_revision": model_revision,
                "license": license_name,
            },
            "runtime": {
                "name": runtime_id,
                "version": runtime_ver,
                "revision": runtime_rev,
                "binary_filename": runtime.name,
                "binary_size_bytes": runtime.stat().st_size,
                "binary_sha256": _file_sha256(runtime),
            },
            "hardware": host,
            "server_options": options,
            "created_at": timestamp,
        }
        digest = hashlib.sha256(_canonical(manifest).encode("utf-8")).hexdigest()
        return cls(manifest=manifest, manifest_sha256=digest)

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "ModelRuntimeManifest":
        if not isinstance(payload, Mapping):
            raise TypeError("payload must be a mapping")
        if payload.get("schema") != "selfmemo.model-runtime-manifest" or isinstance(payload.get("schema_version"), bool) or payload.get("schema_version") != 1:
            raise ValueError("unsupported model runtime manifest schema")
        manifest = payload.get("manifest")
        integrity = payload.get("integrity")
        if not isinstance(manifest, Mapping) or not isinstance(integrity, Mapping):
            raise ValueError("model runtime manifest is missing its manifest or integrity object")
        digest = integrity.get("manifest_sha256")
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError("manifest_sha256 must be a lowercase SHA-256 digest")
        result = cls(manifest=dict(manifest), manifest_sha256=digest)
        if not result.verify():
            raise ValueError("model runtime manifest digest mismatch")
        return result

    def verify(self) -> bool:
        """Verify schema, metadata safety, and canonical manifest digest."""
        if not isinstance(self.manifest_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", self.manifest_sha256) is None:
            return False
        try:
            model = self.manifest.get("model")
            runtime = self.manifest.get("runtime")
            if self.manifest.get("schema") != "selfmemo.model-runtime-manifest" or isinstance(self.manifest.get("schema_version"), bool) or self.manifest.get("schema_version") != 1:
                return False
            if not isinstance(model, Mapping) or not isinstance(runtime, Mapping):
                return False
            for metadata, digest_key, size_key, filename_key in (
                (model, "sha256", "size_bytes", "filename"),
                (runtime, "binary_sha256", "binary_size_bytes", "binary_filename"),
            ):
                digest = metadata.get(digest_key)
                size = metadata.get(size_key)
                filename = metadata.get(filename_key)
                if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
                    return False
                if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
                    return False
                if not isinstance(filename, str) or not filename or Path(filename).name != filename or "/" in filename or "\\" in filename:
                    return False
            if not _valid_source_uri(model.get("source_uri")):
                return False
            if not isinstance(model.get("license"), str) or not model["license"].strip():
                return False
            for field in ("name", "version"):
                if not isinstance(runtime.get(field), str) or not runtime[field].strip():
                    return False
            model_revision = model.get("source_revision")
            runtime_revision = runtime.get("revision")
            if not isinstance(model_revision, str) or re.fullmatch(r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})", model_revision) is None:
                return False
            if not isinstance(runtime_revision, str) or re.fullmatch(r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})", runtime_revision) is None:
                return False
            if not isinstance(self.manifest.get("hardware"), Mapping) or not isinstance(self.manifest.get("server_options"), Mapping):
                return False
            _reject_secret_fields(self.manifest.get("hardware"), path="hardware")
            _reject_secret_fields(self.manifest.get("server_options"))
            created_at = self.manifest.get("created_at")
            if not isinstance(created_at, str):
                return False
            parsed_created_at = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
            if parsed_created_at.tzinfo is None:
                return False
            return hashlib.sha256(_canonical(dict(self.manifest)).encode("utf-8")).hexdigest() == self.manifest_sha256
        except (TypeError, ValueError):
            return False

    def verify_files(
        self,
        model_path: str | Path,
        runtime_binary_path: str | Path,
    ) -> bool:
        if not self.verify():
            return False
        model = Path(model_path)
        runtime = Path(runtime_binary_path)
        model_meta = self.manifest.get("model")
        runtime_meta = self.manifest.get("runtime")
        if not isinstance(model_meta, Mapping) or not isinstance(runtime_meta, Mapping):
            return False
        try:
            return (
                model.is_file()
                and runtime.is_file()
                and model.name == model_meta.get("filename")
                and model.stat().st_size == model_meta.get("size_bytes")
                and _file_sha256(model) == model_meta.get("sha256")
                and runtime.name == runtime_meta.get("binary_filename")
                and runtime.stat().st_size == runtime_meta.get("binary_size_bytes")
                and _file_sha256(runtime) == runtime_meta.get("binary_sha256")
            )
        except OSError:
            return False

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "selfmemo.model-runtime-manifest",
            "schema_version": 1,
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
