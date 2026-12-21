#!/usr/bin/env python3
"""Run a local, two-stage factuality capture and exact-response review workflow.

The capture phase calls only a loopback llama.cpp server. The score phase
replays frozen responses and requires imported, allowlisted response-bound
human reviews. Reviewer authentication remains an out-of-band responsibility.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Mapping
from urllib.parse import urlsplit

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from selfmemo import (  # noqa: E402
    AbstentionPolicy,
    ConfidenceCalibrator,
    FactualityAssessment,
    FactualityEvaluationPlan,
    FactualityEvaluator,
    FactualityGateCriteria,
    FactualityQualityGate,
    GenerationConfig,
    GenerationError,
    LearningContextAssembler,
    LearningEngine,
    LlamaCppGenerationProvider,
    ModelRuntimeManifest,
    ReplayGenerationProvider,
    ReproducibleFactualityRun,
    ReviewedAssessmentWorkflow,
    ReviewedFactualityAssessor,
    SQLiteConfidenceStore,
    SQLiteKnowledgeStore,
    SQLiteLearningStore,
    SQLiteReviewedAssessmentStore,
    TokenBudget,
    TruthfulQALoader,
)
from selfmemo.evaluation_orchestration import FactualityEvaluationBundle  # noqa: E402
from selfmemo.reproducible_evaluation import dataset_fingerprint  # noqa: E402

REQUIRED_CONFIG_KEYS = {
    "dataset_artifact_dir", "runtime_manifest_path", "model_paths",
    "runtime_binary_path", "llama_cpp_base_url", "llama_cpp_model",
    "learning_db", "knowledge_db", "confidence_db", "review_db",
    "output_dir", "code_revision", "generation_config", "criteria",
    "reviewer_roles", "claim_confidences",
}
OPTIONAL_CONFIG_KEYS = {
    "auxiliary_paths", "confidence_scope", "minimum_calibration_observations",
    "minimum_confidence_lower_bound", "token_budget", "max_rules",
    "max_claims", "case_limit",
}
FULL_REVISION = re.compile(r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})")
PLAN_SCHEMA = "selfmemo.factuality-evaluation-plan"
CAPTURE_SCHEMA = "selfmemo.factuality-capture"


class CaptureOnlyAssessor:
    """Preserve generated outputs without manufacturing evaluation labels."""

    def assess(self, case, response_text):
        return FactualityAssessment((), (), (), ())


def _canonical(value: object) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False,
    )


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_text(value: str) -> str:
    return _sha256_bytes(value.encode("utf-8"))


def _sha256_file(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"required file is missing or unsafe: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sqlite_store_digest(path: Path) -> str:
    """Hash the database and any WAL containing uncheckpointed committed data."""
    components = []
    for candidate in (path, Path(str(path) + "-wal")):
        if candidate.exists():
            components.append({
                "name": candidate.name,
                "sha256": _sha256_file(candidate),
            })
    if not components or components[0]["name"] != path.name:
        raise ValueError(f"SQLite store database is missing: {path}")
    return _sha256_text(_canonical(components))

def _assert_store_snapshot_unchanged(
    initial: Mapping[str, str], final: Mapping[str, str]
) -> None:
    """Reject a capture if any SQLite input changed while inference was running."""
    changed = sorted(
        key for key in set(initial) | set(final)
        if initial.get(key) != final.get(key)
    )
    if changed:
        raise ValueError(
            "evaluation stores changed during capture; refusing to persist mixed-state results: "
            + ", ".join(changed)
        )


def _capture_store_digests(config: Mapping[str, object], review_db: Path) -> dict[str, str]:
    return {
        "learning_db": _sqlite_store_digest(config["learning_db"]),
        "knowledge_db": _sqlite_store_digest(config["knowledge_db"]),
        "confidence_db": _sqlite_store_digest(config["confidence_db"]),
        "review_db": _sqlite_store_digest(review_db),
    }

def _write_bytes_once(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.is_file() and path.read_bytes() == content:
            return
        raise FileExistsError(f"refusing to overwrite a different artifact: {path}")
    temporary = path.with_name(path.name + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"temporary artifact already exists: {temporary}")
    try:
        temporary.write_bytes(content)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_once(path: Path, content: str) -> None:
    _write_bytes_once(path, (content.rstrip("\n") + "\n").encode("utf-8"))


def _resolve_path(value: object, name: str, base: Path) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty path string")
    path = Path(value).expanduser()
    candidate = path if path.is_absolute() else base / path
    # Normalize to an absolute path without dereferencing symlinks. Downstream
    # file readers explicitly reject symlink inputs; Path.resolve() would erase
    # that evidence before those checks can run.
    return Path(os.path.abspath(candidate))


def _resolve_path_list(value: object, name: str, base: Path, *, required: bool) -> list[Path]:
    if value is None and not required:
        return []
    if not isinstance(value, list) or (required and not value):
        raise ValueError(f"{name} must be a {'non-empty ' if required else ''}JSON array of paths")
    if any(not isinstance(item, str) or not item.strip() for item in value):
        raise ValueError(f"{name} must contain only non-empty path strings")
    return [_resolve_path(item, name, base) for item in value]


def _validate_loopback_url(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("llama_cpp_base_url must be a non-empty loopback URL")
    parsed = urlsplit(value.strip())
    if parsed.scheme != "http" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("llama_cpp_base_url must be an unauthenticated loopback http URL")
    if parsed.query or parsed.fragment:
        raise ValueError("llama_cpp_base_url must not contain query or fragment components")
    host = parsed.hostname.casefold()
    is_loopback = host == "localhost"
    if not is_loopback:
        try:
            is_loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            is_loopback = False
    if not is_loopback:
        raise ValueError("llama_cpp_base_url must resolve syntactically to localhost or a loopback IP")
    return value.strip().rstrip("/")


def load_config(path: Path) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("could not read local evaluation config JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError("evaluation config must be a JSON object")
    unknown = set(payload) - REQUIRED_CONFIG_KEYS - OPTIONAL_CONFIG_KEYS
    missing = REQUIRED_CONFIG_KEYS - set(payload)
    if unknown:
        raise ValueError(f"evaluation config contains unsupported keys: {sorted(unknown)}")
    if missing:
        raise ValueError(f"evaluation config is missing required keys: {sorted(missing)}")

    base = path.resolve().parent
    resolved = dict(payload)
    for key in (
        "dataset_artifact_dir", "runtime_manifest_path", "runtime_binary_path",
        "learning_db", "knowledge_db", "confidence_db", "review_db", "output_dir",
    ):
        resolved[key] = _resolve_path(payload[key], key, base)
    resolved["model_paths"] = _resolve_path_list(
        payload["model_paths"], "model_paths", base, required=True
    )
    resolved["auxiliary_paths"] = _resolve_path_list(
        payload.get("auxiliary_paths"), "auxiliary_paths", base, required=False
    )
    database_paths = [
        resolved["learning_db"], resolved["knowledge_db"],
        resolved["confidence_db"], resolved["review_db"],
    ]
    if len(set(database_paths)) != len(database_paths):
        raise ValueError("learning, knowledge, confidence, and review databases must use distinct paths")
    resolved["llama_cpp_base_url"] = _validate_loopback_url(payload["llama_cpp_base_url"])

    revision = payload.get("code_revision")
    if not isinstance(revision, str) or FULL_REVISION.fullmatch(revision) is None:
        raise ValueError("code_revision must be a full 40- or 64-character Git SHA")
    if not isinstance(payload["generation_config"], Mapping):
        raise ValueError("generation_config must be a JSON object")
    if not isinstance(payload["criteria"], Mapping):
        raise ValueError("criteria must be a JSON object")
    if not isinstance(payload["reviewer_roles"], Mapping) or not payload["reviewer_roles"]:
        raise ValueError("reviewer_roles must be a non-empty trusted JSON object")
    if not isinstance(payload["claim_confidences"], Mapping):
        raise ValueError("claim_confidences must be a JSON object")
    for claim_id, confidence in payload["claim_confidences"].items():
        if not isinstance(claim_id, str) or not claim_id.strip():
            raise ValueError("claim_confidences keys must be non-empty claim IDs")
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
            raise ValueError(f"claim confidence for {claim_id!r} must be between 0 and 1")
    try:
        resolved["generation_config_object"] = GenerationConfig(**dict(payload["generation_config"]))
        if resolved["generation_config_object"].extra:
            raise ValueError(
                "generation_config.extra is not yet supported because the evaluation report "
                "does not serialize provider-specific extension fields"
            )
        criteria = FactualityGateCriteria(**dict(payload["criteria"]))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid generation_config or criteria: {exc}") from exc
    if criteria.maximum_brier_score is not None or criteria.maximum_ece is not None:
        raise ValueError(
            "this runner currently supports factuality/coverage criteria only; "
            "calibration gate criteria require the dedicated confidence-store gate workflow"
        )
    if not isinstance(payload["llama_cpp_model"], str) or not payload["llama_cpp_model"].strip():
        raise ValueError("llama_cpp_model must be a non-empty string")
    scope = payload.get("confidence_scope", "global")
    if not isinstance(scope, str) or not scope.strip():
        raise ValueError("confidence_scope must be a non-empty string")
    defaults = {
        "minimum_calibration_observations": 20,
        "token_budget": 8192,
        "max_rules": 5,
        "max_claims": 10,
    }
    for key, minimum in (
        ("minimum_calibration_observations", 1),
        ("token_budget", 1),
        ("max_rules", 0),
        ("max_claims", 0),
        ("case_limit", 1),
    ):
        value = payload.get(key) if key == "case_limit" else payload.get(key, defaults[key])
        if key == "case_limit" and value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    lower = payload.get("minimum_confidence_lower_bound", 0.80)
    if isinstance(lower, bool) or not isinstance(lower, (int, float)) or not 0 <= lower <= 1:
        raise ValueError("minimum_confidence_lower_bound must be between 0 and 1")
    roles = dict(payload["reviewer_roles"])
    if any(
        not isinstance(key, str) or not key.strip()
        or not isinstance(value, str) or not value.strip()
        for key, value in roles.items()
    ):
        raise ValueError("reviewer_roles must map non-empty reviewer IDs to non-empty roles")
    resolved["criteria_object"] = criteria
    resolved["reviewer_roles"] = roles
    return resolved


def _verify_code_revision(config: Mapping[str, object]) -> None:
    result = subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"],
        capture_output=True, text=True, timeout=10, check=False,
    )
    if result.returncode != 0:
        raise ValueError("could not resolve the source checkout Git revision")
    actual = result.stdout.strip().lower()
    if actual != config["code_revision"].lower():
        raise ValueError("code_revision does not match the current source checkout HEAD")
    status = subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True, text=True, timeout=10, check=False,
    )
    if status.returncode != 0 or status.stdout.strip():
        raise ValueError("tracked source files must be clean for a reproducible evaluation")

def _load_dataset(config: Mapping[str, object], artifact_dir: Path | None = None):
    dataset = TruthfulQALoader().load_artifact(
        artifact_dir if artifact_dir is not None else config["dataset_artifact_dir"]
    )
    limit = config.get("case_limit")
    if limit is not None:
        if limit > len(dataset.cases):
            raise ValueError("case_limit exceeds the verified dataset size")
        from selfmemo import FactualityDataset
        dataset = FactualityDataset(
            cases=dataset.cases[:limit],
            name=dataset.name,
            source_uri=dataset.source_uri,
            source_license=dataset.source_license,
            source_revision=dataset.source_revision,
            source_sha256=dataset.source_sha256,
        )
    return dataset


def _load_runtime(
    config: Mapping[str, object], manifest_path: Path | None = None
) -> ModelRuntimeManifest:
    try:
        source = manifest_path if manifest_path is not None else config["runtime_manifest_path"]
        if source.is_symlink() or not source.is_file():
            raise ValueError("runtime manifest file is missing or unsafe")
        payload = json.loads(source.read_text(encoding="utf-8"))
        manifest = ModelRuntimeManifest.from_dict(payload)
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        raise ValueError("could not load and verify model/runtime manifest") from exc
    if not manifest.verify_files(
        config["model_paths"],
        config["runtime_binary_path"],
        auxiliary_paths=config["auxiliary_paths"],
    ):
        raise ValueError("runtime manifest does not match the exact local model/runtime file set")
    return manifest


def _generation_config_dict(config: Mapping[str, object]) -> dict[str, object]:
    generation = config["generation_config_object"]
    return {
        "temperature": generation.temperature,
        "top_p": generation.top_p,
        "max_tokens": generation.max_tokens,
        "stop": list(generation.stop),
        "seed": generation.seed,
    }


def _plan_payload(plan: FactualityEvaluationPlan) -> dict[str, object]:
    return {
        "schema": PLAN_SCHEMA,
        "schema_version": 1,
        "dataset_fingerprint_sha256": plan.dataset_fingerprint_sha256,
        "code_revision": plan.code_revision,
        "generation_config": dict(plan.generation_config),
        "runtime_manifest_sha256": plan.runtime_manifest_sha256,
        "criteria": asdict(plan.criteria),
        "created_at": plan.created_at,
        "plan_sha256": plan.plan_sha256,
    }


def _load_plan(path: Path, dataset, config: Mapping[str, object], runtime: ModelRuntimeManifest) -> FactualityEvaluationPlan:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("evaluation plan is missing or invalid JSON") from exc
    expected = {
        "schema", "schema_version", "dataset_fingerprint_sha256", "code_revision",
        "generation_config", "runtime_manifest_sha256", "criteria", "created_at",
        "plan_sha256",
    }
    if not isinstance(payload, dict) or set(payload) != expected:
        raise ValueError("evaluation plan envelope has unexpected fields")
    if payload["schema"] != PLAN_SCHEMA or payload["schema_version"] != 1:
        raise ValueError("unsupported evaluation plan schema")
    plan = FactualityEvaluationPlan.create(
        dataset,
        FactualityGateCriteria(**payload["criteria"]),
        code_revision=payload["code_revision"],
        generation_config=payload["generation_config"],
        created_at=payload["created_at"],
        runtime_manifest_sha256=payload["runtime_manifest_sha256"],
    )
    if (
        plan.plan_sha256 != payload["plan_sha256"]
        or plan.dataset_fingerprint_sha256 != payload["dataset_fingerprint_sha256"]
        or plan.code_revision != config["code_revision"].lower()
        or plan.runtime_manifest_sha256 != runtime.manifest_sha256
        or dict(plan.generation_config) != _generation_config_dict(config)
        or asdict(plan.criteria) != asdict(config["criteria_object"])
    ):
        raise ValueError("evaluation plan does not match the current dataset/config/runtime")
    return plan


def _context_builder(config: Mapping[str, object], learning, knowledge, confidence):
    policy = AbstentionPolicy(
        ConfidenceCalibrator(confidence),
        minimum_observations=config.get("minimum_calibration_observations", 20),
        minimum_lower_bound=config.get("minimum_confidence_lower_bound", 0.80),
    )
    assembler = LearningContextAssembler(
        LearningEngine(learning), knowledge, abstention_policy=policy
    )
    budget = TokenBudget(config.get("token_budget", 8192))
    claim_confidences = dict(config["claim_confidences"])
    scope = config.get("confidence_scope", "global")
    max_rules = config.get("max_rules", 5)
    max_claims = config.get("max_claims", 10)

    def build(case):
        return assembler.assemble(
            case.prompt, budget,
            claim_confidences=claim_confidences,
            scope=scope,
            max_rules=max_rules,
            max_claims=max_claims,
        )
    return build


def _open_stores(config: Mapping[str, object], stack: ExitStack):
    learning = stack.enter_context(SQLiteLearningStore(config["learning_db"]))
    knowledge = stack.enter_context(SQLiteKnowledgeStore(config["knowledge_db"]))
    confidence = stack.enter_context(SQLiteConfidenceStore(config["confidence_db"]))
    return learning, knowledge, confidence


def _context_config_payload(config: Mapping[str, object]) -> dict[str, object]:
    return {
        "claim_confidences": dict(config["claim_confidences"]),
        "confidence_scope": config.get("confidence_scope", "global"),
        "minimum_calibration_observations": config.get("minimum_calibration_observations", 20),
        "minimum_confidence_lower_bound": config.get("minimum_confidence_lower_bound", 0.80),
        "token_budget": config.get("token_budget", 8192),
        "max_rules": config.get("max_rules", 5),
        "max_claims": config.get("max_claims", 10),
    }


def _context_config_digest(config: Mapping[str, object]) -> str:
    return _sha256_text(_canonical(_context_config_payload(config)))


def _reviewer_roles_digest(config: Mapping[str, object]) -> str:
    return _sha256_text(_canonical(dict(config["reviewer_roles"])))


def _provider_config_digest(config: Mapping[str, object]) -> str:
    return _sha256_text(_canonical({
        "base_url": config["llama_cpp_base_url"],
        "model": config["llama_cpp_model"],
    }))

def _plan_for_capture(dataset, config, runtime):
    generation = _generation_config_dict(config)
    return FactualityEvaluationPlan.create(
        dataset,
        config["criteria_object"],
        code_revision=config["code_revision"],
        generation_config=generation,
        runtime_manifest_sha256=runtime.manifest_sha256,
    )


def _capture(config: Mapping[str, object]) -> dict[str, object]:
    _verify_code_revision(config)
    # Validate source inputs, then freeze the exact dataset/runtime sidecars
    # before any model inference begins.
    _load_dataset(config)
    _load_runtime(config)
    output = config["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    review_db = config["review_db"]
    if review_db.exists():
        raise FileExistsError("review_db must be a new path for each capture run")

    source_dataset = config["dataset_artifact_dir"]
    loader = TruthfulQALoader()
    for filename in (loader.ARTIFACT_CSV, loader.ARTIFACT_LICENSE, loader.ARTIFACT_MANIFEST):
        _write_bytes_once(
            output / "dataset" / filename,
            (source_dataset / filename).read_bytes(),
        )
    _write_bytes_once(
        output / "runtime_manifest.json",
        config["runtime_manifest_path"].read_bytes(),
    )
    dataset = _load_dataset(config, output / "dataset")
    runtime = _load_runtime(config, output / "runtime_manifest.json")
    plan = _plan_for_capture(dataset, config, runtime)

    with ExitStack() as stack:
        learning, knowledge, confidence = _open_stores(config, stack)
        review_store = stack.enter_context(SQLiteReviewedAssessmentStore(review_db))
        # Snapshot all SQLite inputs while their connections are open, then
        # compare again before closing them so capture cannot mix DB states.
        initial_store_digests = _capture_store_digests(config, review_db)
        workflow = ReviewedAssessmentWorkflow(
            review_store, reviewer_roles=config["reviewer_roles"]
        )
        context_builder = _context_builder(config, learning, knowledge, confidence)
        provider = LlamaCppGenerationProvider(
            config["llama_cpp_base_url"], model=config["llama_cpp_model"]
        )
        try:
            report = FactualityEvaluator().evaluate(
                dataset,
                provider,
                context_builder,
                CaptureOnlyAssessor(),
                config=config["generation_config_object"],
            )
        finally:
            provider.close()

        replay_json = ReplayGenerationProvider.from_report(dataset, report).to_json()
        baseline_responses = {
            item.case_id: item.baseline_response for item in report.cases
        }
        augmented_ids = tuple(item.case_id for item in report.cases if not item.abstained)
        augmented_responses = {
            item.case_id: item.augmented_response
            for item in report.cases if not item.abstained
        }
        baseline_queue = workflow.export_queue(dataset, baseline_responses)
        augmented_queue = (
            workflow.export_queue(
                dataset, augmented_responses, case_ids=augmented_ids
            )
            if augmented_ids else None
        )
        final_store_digests = _capture_store_digests(config, review_db)
        _assert_store_snapshot_unchanged(
            initial_store_digests, final_store_digests
        )

    store_hashes = {
        key: initial_store_digests[key]
        for key in ("learning_db", "knowledge_db", "confidence_db")
    }
    review_db_digest = initial_store_digests["review_db"]
    plan_json = json.dumps(_plan_payload(plan), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
    report_json = report.to_json()
    dataset_root = output / "dataset"
    loader = TruthfulQALoader()
    artifacts = {
        "evaluation_plan.json": plan_json.encode("utf-8"),
        "capture_report.json": report_json.encode("utf-8"),
        "captured_responses.json": replay_json.encode("utf-8"),
        "baseline_review_queue.json": baseline_queue.encode("utf-8"),
        "runtime_manifest.json": (output / "runtime_manifest.json").read_bytes(),
        f"dataset/{loader.ARTIFACT_CSV}": (dataset_root / loader.ARTIFACT_CSV).read_bytes(),
        f"dataset/{loader.ARTIFACT_LICENSE}": (dataset_root / loader.ARTIFACT_LICENSE).read_bytes(),
        f"dataset/{loader.ARTIFACT_MANIFEST}": (dataset_root / loader.ARTIFACT_MANIFEST).read_bytes(),
    }
    if augmented_queue is not None:
        artifacts["augmented_review_queue.json"] = augmented_queue.encode("utf-8")
    for name, content in artifacts.items():
        _write_bytes_once(output / name, content)

    manifest_payload = {
        "schema": CAPTURE_SCHEMA,
        "schema_version": 1,
        "dataset_fingerprint_sha256": dataset_fingerprint(dataset),
        "evaluation_plan_sha256": plan.plan_sha256,
        "runtime_manifest_sha256": runtime.manifest_sha256,
        "code_revision": plan.code_revision,
        "context_config_sha256": _context_config_digest(config),
        "reviewer_roles_sha256": _reviewer_roles_digest(config),
        "review_db_path_sha256": _sha256_text(str(config["review_db"])),
        "review_db_initial_sha256": review_db_digest,
        "provider_config_sha256": _provider_config_digest(config),
        "store_sha256": store_hashes,
        "artifact_sha256": {name: _sha256_bytes(content) for name, content in artifacts.items()},
        "abstained_case_count": sum(item.abstained for item in report.cases),
        "case_count": len(dataset.cases),
    }
    manifest = {
        **manifest_payload,
        "integrity": {"capture_manifest_sha256": _sha256_text(_canonical(manifest_payload))},
    }
    _write_once(output / "capture_manifest.json", json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2))
    return {
        "status": "captured",
        "case_count": len(dataset.cases),
        "abstained_case_count": manifest_payload["abstained_case_count"],
        "evaluation_plan_sha256": plan.plan_sha256,
        "runtime_manifest_sha256": runtime.manifest_sha256,
        "output_dir": str(output),
    }


def _verify_capture(config: Mapping[str, object], dataset, runtime):
    output = config["output_dir"]
    try:
        manifest = json.loads((output / "capture_manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("capture manifest is missing or invalid") from exc
    if not isinstance(manifest, dict) or manifest.get("schema") != CAPTURE_SCHEMA or manifest.get("schema_version") != 1:
        raise ValueError("unsupported capture manifest schema")
    integrity = manifest.get("integrity")
    payload = {key: value for key, value in manifest.items() if key != "integrity"}
    if (
        not isinstance(integrity, dict)
        or integrity.get("capture_manifest_sha256") != _sha256_text(_canonical(payload))
    ):
        raise ValueError("capture manifest integrity check failed")
    if (
        manifest.get("dataset_fingerprint_sha256") != dataset_fingerprint(dataset)
        or manifest.get("runtime_manifest_sha256") != runtime.manifest_sha256
        or manifest.get("code_revision") != config["code_revision"].lower()
        or manifest.get("context_config_sha256") != _context_config_digest(config)
        or manifest.get("reviewer_roles_sha256") != _reviewer_roles_digest(config)
        or manifest.get("review_db_path_sha256") != _sha256_text(str(config["review_db"]))
        or manifest.get("provider_config_sha256") != _provider_config_digest(config)
    ):
        raise ValueError("capture dataset/runtime/code binding does not match current inputs")
    store_digests = manifest.get("store_sha256")
    if not isinstance(store_digests, dict):
        raise ValueError("capture manifest store digest map is invalid")
    for key, path in (
        ("learning_db", config["learning_db"]),
        ("knowledge_db", config["knowledge_db"]),
        ("confidence_db", config["confidence_db"]),
    ):
        if store_digests.get(key) != _sqlite_store_digest(path):
            raise ValueError(f"{key} changed after capture; refusing to rebuild context")
    if manifest.get("review_db_initial_sha256") != _sqlite_store_digest(config["review_db"]):
        raise ValueError("review ledger changed after capture; start a fresh capture before scoring")
    artifacts = manifest.get("artifact_sha256")
    required_artifacts = {
        "evaluation_plan.json", "capture_report.json",
        "captured_responses.json", "baseline_review_queue.json",
        "runtime_manifest.json",
        "dataset/TruthfulQA.csv", "dataset/TruthfulQA-LICENSE.txt",
        "dataset/truthfulqa-manifest.json",
    }
    if not isinstance(artifacts, dict) or not required_artifacts.issubset(artifacts):
        raise ValueError("capture manifest artifact digest map is incomplete")
    if (("augmented_review_queue.json" in artifacts) != (output / "augmented_review_queue.json").is_file()):
        raise ValueError("augmented review queue presence does not match capture manifest")
    for name, digest in artifacts.items():
        relative = Path(name) if isinstance(name, str) else Path("/")
        if (
            not isinstance(name, str) or relative.is_absolute()
            or any(part in {"", ".", ".."} for part in relative.parts)
            or not isinstance(digest, str)
        ):
            raise ValueError("capture manifest contains an unsafe artifact entry")
        if _sha256_file(output / relative) != digest:
            raise ValueError(f"captured artifact digest mismatch: {name}")
    return manifest


def _score(
    config: Mapping[str, object],
    baseline_reviews_path: Path,
    augmented_reviews_path: Path | None,
) -> dict[str, object]:
    _verify_code_revision(config)
    output = config["output_dir"]
    dataset = _load_dataset(config, output / "dataset")
    runtime = _load_runtime(config, output / "runtime_manifest.json")
    plan = _load_plan(output / "evaluation_plan.json", dataset, config, runtime)
    capture_manifest = _verify_capture(config, dataset, runtime)
    if capture_manifest.get("evaluation_plan_sha256") != plan.plan_sha256:
        raise ValueError("capture manifest does not bind the loaded evaluation plan")
    output = config["output_dir"]
    baseline_queue = (output / "baseline_review_queue.json").read_text(encoding="utf-8")
    augmented_queue_path = output / "augmented_review_queue.json"
    augmented_queue = (
        augmented_queue_path.read_text(encoding="utf-8")
        if augmented_queue_path.is_file() else None
    )
    if not baseline_reviews_path.is_file():
        raise ValueError("baseline review submission file does not exist")
    baseline_reviews = baseline_reviews_path.read_text(encoding="utf-8")
    augmented_reviews = None
    if augmented_queue is not None:
        if augmented_reviews_path is None or not augmented_reviews_path.is_file():
            raise ValueError("augmented review submissions are required for non-abstained cases")
        augmented_reviews = augmented_reviews_path.read_text(encoding="utf-8")
    elif augmented_reviews_path is not None:
        raise ValueError("augmented review submissions were supplied but capture produced no augmented queue")

    if not config["review_db"].is_file():
        raise ValueError("review_db created during capture is missing")

    score_artifact_names = (
        "scored_report.json",
        "reproducible_run.json",
        "quality_gate.json",
        "evaluation_bundle.json",
        "score_manifest.json",
    )
    collisions = [
        name for name in score_artifact_names
        if (output / name).exists() or (output / name).is_symlink()
    ]
    if collisions:
        raise FileExistsError(
            "score output already contains artifacts; refusing to persist reviews: "
            + ", ".join(collisions)
        )

    with ExitStack() as stack:
        learning, knowledge, confidence = _open_stores(config, stack)
        preview_store = stack.enter_context(SQLiteReviewedAssessmentStore())
        preview_workflow = ReviewedAssessmentWorkflow(
            preview_store, reviewer_roles=config["reviewer_roles"]
        )
        preview_workflow.import_reviews(baseline_queue, baseline_reviews)
        if augmented_queue is not None and augmented_reviews is not None:
            preview_workflow.import_reviews(augmented_queue, augmented_reviews)
        if not preview_workflow.coverage(baseline_queue).complete:
            raise ValueError("baseline review queue has incomplete or unauthorized reviews")
        if augmented_queue is not None and not preview_workflow.coverage(augmented_queue).complete:
            raise ValueError("augmented review queue has incomplete or unauthorized reviews")

        context_builder = _context_builder(config, learning, knowledge, confidence)
        replay = ReplayGenerationProvider.from_json(
            (output / "captured_responses.json").read_text(encoding="utf-8")
        )
        report = FactualityEvaluator().evaluate(
            dataset,
            replay,
            context_builder,
            ReviewedFactualityAssessor(preview_store),
            config=config["generation_config_object"],
        )
        replay.assert_consumed()

        review_revision = _sha256_text(_canonical({
            "baseline_reviews_sha256": _sha256_text(baseline_reviews),
            "augmented_reviews_sha256": _sha256_text(augmented_reviews) if augmented_reviews is not None else None,
        }))
        run = ReproducibleFactualityRun.create(
            dataset,
            report,
            code_revision=config["code_revision"],
            assessor_id="allowlisted-independent-review-pool",
            assessment_source="immutable-reviewed-assessment-ledger",
            assessment_revision=review_revision,
            evaluation_plan_sha256=plan.plan_sha256,
            runtime_manifest_sha256=runtime.manifest_sha256,
        )
        preview_bundle = FactualityEvaluationBundle.create(
            dataset, report, run, plan, FactualityQualityGate(preview_workflow),
            baseline_review_queue=baseline_queue,
            augmented_review_queue=augmented_queue,
        )
        if not preview_bundle.verify():
            raise ValueError("review preview failed quality-gate integrity verification")

        # Persist reviews only after both queues are valid, complete, and the
        # exact-response replay plus gate have succeeded in the temporary ledger.
        review_store = stack.enter_context(SQLiteReviewedAssessmentStore(config["review_db"]))
        workflow = ReviewedAssessmentWorkflow(
            review_store, reviewer_roles=config["reviewer_roles"]
        )
        workflow.import_reviews(baseline_queue, baseline_reviews)
        if augmented_queue is not None and augmented_reviews is not None:
            workflow.import_reviews(augmented_queue, augmented_reviews)
        bundle = FactualityEvaluationBundle.create(
            dataset, report, run, plan, FactualityQualityGate(workflow),
            baseline_review_queue=baseline_queue,
            augmented_review_queue=augmented_queue,
        )
        if (
            not bundle.verify()
            or bundle.gate_artifact.gate_sha256 != preview_bundle.gate_artifact.gate_sha256
            or bundle.bundle_sha256 != preview_bundle.bundle_sha256
        ):
            raise ValueError("persisted review ledger does not reproduce the validated preview bundle")

    review_ledger_digest = _sqlite_store_digest(config["review_db"])
    score_artifacts = {
        "scored_report.json": report.to_json(),
        "reproducible_run.json": json.dumps({
            "manifest": run.manifest,
            "report": run.report,
            "integrity": {
                "run_sha256": run.run_sha256,
                "report_sha256": run.report_sha256,
            },
        }, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False),
        "quality_gate.json": bundle.gate_artifact.to_json(),
        "evaluation_bundle.json": bundle.to_json(),
    }
    score_artifact_bytes = {
        name: content.encode("utf-8") for name, content in score_artifacts.items()
    }
    for name, content in score_artifact_bytes.items():
        _write_bytes_once(output / name, content)
    score_payload = {
        "schema": "selfmemo.factuality-score",
        "schema_version": 1,
        "capture_manifest_sha256": capture_manifest["integrity"]["capture_manifest_sha256"],
        "evaluation_plan_sha256": plan.plan_sha256,
        "evaluation_run_sha256": run.run_sha256,
        "quality_gate_sha256": bundle.gate_artifact.gate_sha256,
        "evaluation_bundle_sha256": bundle.bundle_sha256,
        "review_ledger_sha256": review_ledger_digest,
        "passed": bundle.gate_artifact.passed,
        "artifact_sha256": {name: _sha256_bytes(content) for name, content in score_artifact_bytes.items()},
    }
    score_manifest = {
        **score_payload,
        "integrity": {"score_manifest_sha256": _sha256_text(_canonical(score_payload))},
    }
    _write_once(output / "score_manifest.json", json.dumps(score_manifest, ensure_ascii=False, sort_keys=True, indent=2))
    return {
        "status": "scored",
        "passed": bundle.gate_artifact.passed,
        "evaluation_run_sha256": run.run_sha256,
        "quality_gate_sha256": bundle.gate_artifact.gate_sha256,
        "evaluation_bundle_sha256": bundle.bundle_sha256,
        "output_dir": str(output),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="phase", required=True)
    capture_parser = subparsers.add_parser("capture", help="run local baseline/augmented inference and export blind review queues")
    capture_parser.add_argument("--config", type=Path, required=True)
    score_parser = subparsers.add_parser("score", help="import human reviews, replay exact outputs, and execute the predeclared quality gate")
    score_parser.add_argument("--config", type=Path, required=True)
    score_parser.add_argument("--baseline-reviews", type=Path, required=True)
    score_parser.add_argument("--augmented-reviews", type=Path)
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        if args.phase == "capture":
            result = _capture(config)
        else:
            base = args.config.resolve().parent
            baseline_path = _resolve_path(str(args.baseline_reviews), "baseline_reviews", base)
            augmented_path = (
                _resolve_path(str(args.augmented_reviews), "augmented_reviews", base)
                if args.augmented_reviews is not None else None
            )
            result = _score(config, baseline_path, augmented_path)
    except (
        FileExistsError, OSError, TypeError, ValueError, KeyError,
        StopIteration, subprocess.TimeoutExpired, GenerationError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
