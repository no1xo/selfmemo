"""Reproducible, content-addressed manifests for trained PEFT adapters."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Mapping, Sequence

from .runtime_manifest import ModelRuntimeManifest
from .training_adapter import LoRATrainingConfig
from .training_data import ReviewedTrainingDataset


_SCHEMA = "selfmemo.training-artifact-manifest"
_SCHEMA_VERSION = 1
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_REVISION_RE = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")
_REQUIRED_PACKAGES = {"torch", "transformers", "peft"}


def _canonical(value: object) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False,
    )


def _digest(value: object) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _file_records(paths: Sequence[str | Path]) -> list[dict[str, object]]:
    if not paths:
        raise ValueError("adapter_path must contain at least one file")
    normalized = [Path(item) for item in paths]
    if any(path.is_symlink() or not path.is_file() or path.stat().st_size <= 0 for path in normalized):
        raise ValueError("adapter artifacts must be existing non-empty files")
    names = [path.name for path in normalized]
    if len(names) != len(set(names)):
        raise ValueError("adapter artifact basenames must be unique")
    records = []
    for path in sorted(normalized, key=lambda item: item.name):
        before = path.stat()
        hasher = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                hasher.update(chunk)
        after = path.stat()
        identity_before = (
            before.st_dev, before.st_ino, before.st_size,
            before.st_mtime_ns, before.st_ctime_ns,
        )
        identity_after = (
            after.st_dev, after.st_ino, after.st_size,
            after.st_mtime_ns, after.st_ctime_ns,
        )
        if identity_before != identity_after:
            raise ValueError(f"adapter artifact changed while hashing: {path.name}")
        records.append({
            "filename": path.name,
            "size_bytes": after.st_size,
            "sha256": hasher.hexdigest(),
        })
    return records


def _valid_records(value: object) -> bool:
    if not isinstance(value, list) or not value:
        return False
    names: set[str] = set()
    for item in value:
        if not isinstance(item, Mapping) or set(item) != {
            "filename", "size_bytes", "sha256"
        }:
            return False
        name, size, digest = (
            item.get("filename"), item.get("size_bytes"), item.get("sha256")
        )
        if (
            not isinstance(name, str) or not name or Path(name).name != name
            or "/" in name or "\\" in name or name in names
            or isinstance(size, bool) or not isinstance(size, int) or size <= 0
            or not isinstance(digest, str) or _SHA256_RE.fullmatch(digest) is None
        ):
            return False
        names.add(name)
    return value == sorted(value, key=lambda item: str(item["filename"]))


@dataclass(frozen=True, slots=True)
class TrainingArtifactManifest:
    """Immutable digest binding dataset, base runtime, training config and adapter.

    The manifest is an integrity record, not a digital signature, source
    attestation, reviewer identity proof, or factuality guarantee.
    """

    manifest: Mapping[str, object]
    manifest_sha256: str

    @classmethod
    def create_from_files(
        cls,
        adapter_paths: Sequence[str | Path],
        *,
        dataset: ReviewedTrainingDataset,
        base_model_manifest: ModelRuntimeManifest,
        config: LoRATrainingConfig,
        code_revision: str,
        package_versions: Mapping[str, str],
    ) -> "TrainingArtifactManifest":
        if not isinstance(dataset, ReviewedTrainingDataset) or not dataset.verify():
            raise ValueError("dataset must be an intact ReviewedTrainingDataset")
        if not isinstance(base_model_manifest, ModelRuntimeManifest) or not base_model_manifest.verify():
            raise ValueError("base_model_manifest must be intact and supported")
        if not isinstance(config, LoRATrainingConfig):
            raise TypeError("config must be a LoRATrainingConfig")
        if not isinstance(code_revision, str) or _REVISION_RE.fullmatch(code_revision) is None:
            raise ValueError("code_revision must be a full 40- or 64-character hexadecimal revision")
        if not isinstance(package_versions, Mapping):
            raise TypeError("package_versions must be a mapping")
        versions = dict(package_versions)
        if not _REQUIRED_PACKAGES.issubset(versions):
            raise ValueError("package_versions must include torch, transformers, and peft")
        if config.use_4bit and "bitsandbytes" not in versions:
            raise ValueError("QLoRA package_versions must include bitsandbytes")
        if any(
            not isinstance(key, str) or not key.strip()
            or not isinstance(value, str) or not value.strip()
            for key, value in versions.items()
        ):
            raise ValueError("package version names and values must be non-empty strings")
        records = _file_records(adapter_paths)
        training_config = asdict(config)
        training_config["target_modules"] = list(config.target_modules)
        training_config.pop("model_path")
        training_config.pop("output_dir")
        base_payload = base_model_manifest.to_dict()
        manifest: dict[str, object] = {
            "schema": _SCHEMA,
            "schema_version": _SCHEMA_VERSION,
            "dataset": {
                "name": dataset.dataset_name,
                "schema_version": dataset.schema_version,
                "sha256": dataset.dataset_sha256,
                "fingerprint_sha256": dataset.dataset_fingerprint_sha256,
                "source_uri": dataset.dataset_source_uri,
                "source_license": dataset.dataset_source_license,
                "source_revision": dataset.dataset_source_revision,
                "source_sha256": dataset.dataset_source_sha256,
                "sft_example_count": len(dataset.examples),
                "preference_pair_count": len(dataset.preference_pairs),
            },
            "base_model_manifest": base_payload,
            "training": {
                "config": training_config,
                "code_revision": code_revision.lower(),
                "python_version": f"{os.sys.version_info.major}.{os.sys.version_info.minor}.{os.sys.version_info.micro}",
                "package_versions": dict(sorted(versions.items())),
            },
            "adapter": {
                "files": records,
                "total_size_bytes": sum(int(item["size_bytes"]) for item in records),
                "files_sha256": _digest(records),
            },
        }
        result = cls(manifest=manifest, manifest_sha256=_digest(manifest))
        if not result.verify():
            raise ValueError("created training artifact manifest failed self-verification")
        return result

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "TrainingArtifactManifest":
        if not isinstance(payload, Mapping) or set(payload) != {
            "schema", "schema_version", "manifest", "integrity"
        }:
            raise ValueError("training manifest envelope has unexpected fields")
        if payload.get("schema") != _SCHEMA or payload.get("schema_version") != _SCHEMA_VERSION:
            raise ValueError("unsupported training artifact manifest schema")
        manifest, integrity = payload.get("manifest"), payload.get("integrity")
        if not isinstance(manifest, Mapping) or not isinstance(integrity, Mapping):
            raise ValueError("training manifest is missing manifest or integrity metadata")
        if set(integrity) != {"manifest_sha256"}:
            raise ValueError("training manifest integrity object has unexpected fields")
        digest = integrity.get("manifest_sha256")
        if not isinstance(digest, str) or _SHA256_RE.fullmatch(digest) is None:
            raise ValueError("manifest_sha256 must be a lowercase SHA-256 digest")
        result = cls(dict(manifest), digest)
        if not result.verify():
            raise ValueError("training artifact manifest failed verification")
        return result

    def verify(self) -> bool:
        if not isinstance(self.manifest_sha256, str) or _SHA256_RE.fullmatch(self.manifest_sha256) is None:
            return False
        try:
            if set(self.manifest) != {
                "schema", "schema_version", "dataset", "base_model_manifest",
                "training", "adapter",
            }:
                return False
            if self.manifest.get("schema") != _SCHEMA or self.manifest.get("schema_version") != _SCHEMA_VERSION:
                return False
            dataset = self.manifest.get("dataset")
            training = self.manifest.get("training")
            adapter = self.manifest.get("adapter")
            if not isinstance(dataset, Mapping) or set(dataset) != {
                "name", "schema_version", "sha256", "fingerprint_sha256",
                "source_uri", "source_license", "source_revision", "source_sha256",
                "sft_example_count", "preference_pair_count",
            }:
                return False
            if not isinstance(training, Mapping) or set(training) != {
                "config", "code_revision", "python_version", "package_versions",
            }:
                return False
            if not isinstance(adapter, Mapping) or set(adapter) != {
                "files", "total_size_bytes", "files_sha256",
            }:
                return False
            for field in ("sha256", "fingerprint_sha256"):
                if not isinstance(dataset.get(field), str) or _SHA256_RE.fullmatch(dataset[field]) is None:
                    return False
            for field in ("source_sha256",):
                value = dataset.get(field)
                if value is not None and (
                    not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None
                ):
                    return False
            for field in ("name",):
                if not isinstance(dataset.get(field), str) or not dataset[field].strip():
                    return False
            if isinstance(dataset.get("schema_version"), bool) or dataset.get("schema_version") != 1:
                return False
            for field in ("sft_example_count", "preference_pair_count"):
                value = dataset.get(field)
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    return False
            revision = training.get("code_revision")
            if not isinstance(revision, str) or _REVISION_RE.fullmatch(revision) is None:
                return False
            if not isinstance(training.get("python_version"), str) or not training["python_version"]:
                return False
            versions = training.get("package_versions")
            if not isinstance(versions, Mapping) or not _REQUIRED_PACKAGES.issubset(versions):
                return False
            if any(not isinstance(k, str) or not isinstance(v, str) or not v for k, v in versions.items()):
                return False
            config = training.get("config")
            if not isinstance(config, Mapping) or set(config) != {
                "target_modules", "max_seq_length", "rank", "alpha", "dropout",
                "batch_size", "gradient_accumulation_steps", "epochs",
                "learning_rate", "seed", "use_4bit",
            }:
                return False
            if not isinstance(config.get("target_modules"), list) or not config["target_modules"]:
                return False
            if any(not isinstance(item, str) or not item for item in config["target_modules"]):
                return False
            if config["use_4bit"] and "bitsandbytes" not in versions:
                return False
            try:
                LoRATrainingConfig(
                    model_path="local-base",
                    output_dir="local-adapter",
                    target_modules=tuple(config["target_modules"]),
                    **{key: value for key, value in config.items() if key != "target_modules"},
                )
            except (TypeError, ValueError):
                return False
            base_payload = self.manifest.get("base_model_manifest")
            if not isinstance(base_payload, Mapping):
                return False
            ModelRuntimeManifest.from_dict(base_payload)
            files = adapter.get("files")
            if not _valid_records(files):
                return False
            total = sum(int(item["size_bytes"]) for item in files)
            if isinstance(adapter.get("total_size_bytes"), bool) or adapter.get("total_size_bytes") != total:
                return False
            if adapter.get("files_sha256") != _digest(files):
                return False
            return _digest(self.manifest) == self.manifest_sha256
        except (KeyError, TypeError, ValueError, OverflowError):
            return False

    def verify_files(self, adapter_directory: str | Path) -> bool:
        if not self.verify():
            return False
        root = Path(adapter_directory)
        if root.is_symlink() or not root.is_dir():
            return False
        try:
            expected = self.manifest["adapter"]["files"]
            actual_paths = sorted(
                (item for item in root.iterdir() if item.is_file()),
                key=lambda item: item.name,
            )
            actual = _file_records(actual_paths)
            return actual == expected
        except (OSError, TypeError, ValueError):
            return False

    def verify_base_model_files(
        self,
        model_path: str | Path | Sequence[str | Path],
        runtime_binary_path: str | Path,
        *,
        auxiliary_paths: Sequence[str | Path] = (),
    ) -> bool:
        if not self.verify():
            return False
        try:
            base = ModelRuntimeManifest.from_dict(self.manifest["base_model_manifest"])
            return base.verify_files(
                model_path, runtime_binary_path, auxiliary_paths=auxiliary_paths
            )
        except (KeyError, TypeError, ValueError):
            return False

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _SCHEMA,
            "schema_version": _SCHEMA_VERSION,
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

    def write(self, path: str | Path, *, overwrite: bool = False) -> Path:
        destination = Path(path)
        if destination.exists() and not overwrite:
            raise FileExistsError(destination)
        if not self.verify():
            raise ValueError("refusing to write an invalid training manifest")
        destination.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.", suffix=".tmp",
            dir=str(destination.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
                stream.write(self.to_json())
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            if overwrite:
                os.replace(temporary_name, destination)
            else:
                # A same-filesystem hard link publishes atomically without a
                # check-then-replace race that could overwrite another writer.
                os.link(temporary_name, destination)
                os.unlink(temporary_name)
        except Exception:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
            raise
        return destination
