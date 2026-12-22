"""Local-only browser test console for exercising real Selfmemo APIs.

The console is deliberately dependency-free. It binds to loopback, persists to
separate SQLite files, and exposes only an explicit allowlist of operations.
"""
from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
import hashlib
import math
import re
import io
from dataclasses import asdict, is_dataclass
import ipaddress
import json
from pathlib import Path
import socket
import traceback
import unittest
import tempfile
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any
from urllib.parse import urlsplit
from email.parser import BytesParser
from email.policy import default as email_policy

from .document_ingestion import extract_document, MAX_FILE_BYTES
from uuid import uuid4

from .confidence import (
    AbstentionPolicy, ConfidenceCalibrator, ConfidenceObservation,
    SQLiteConfidenceStore,
)
from .knowledge import EvidenceSource, KnowledgeClaim, SQLiteKnowledgeStore
from .learning import LearningEngine, SQLiteLearningStore
from .memory import MemoryEngine
from .memory_store import SQLiteMemoryStore
from .models import (
    Document, EmbeddingSpace, MemoryRecord, VectorRecord,
)
from .rag import RAGEngine
from .runtime import GenerationConfig, GenerationRequest
from .context import ContextCandidate, ContextFormatter, TokenBudget
from .learning_context import LearningContextAssembler
from .generation_learning import LearningAugmentedGenerator
from .sqlite_store import SQLiteStore
from .vector_store import SQLiteVectorStore
from .backends import BackendDescriptor, BackendRegistry
from .providers import ProviderCapability, ProviderDescriptor, ProviderRegistry
from .evaluation import EvaluationDataset, EvaluationQuery, RetrievalEvaluator
from .media import (
    ExtractedArtifact, MediaReference, ProcessingResult, Provenance,
)
from .pipeline import MediaPipeline, MediaPipelineRequest
from .runtime_manifest import ModelRuntimeManifest

_MAX_BODY = 1_048_576
_MAX_UPLOAD_BODY = MAX_FILE_BYTES + 1_048_576

_FEATURES = [
    {
        "id": "learning",
        "label": "Persistent learning",
        "status": "available",
        "operations": [
            "learning.observe", "learning.feedback", "learning.recall", "learning.context_assemble",
            "learning.rule_status", "learning.rule_events",
            "learning.retract_rule", "learning.supersede_rule",
            "learning.mark_rule_conflict", "learning.resolve_rule_conflict",
        ],
    },
    {
        "id": "memory",
        "label": "Memory lifecycle",
        "status": "available",
        "operations": [
            "memory.remember", "memory.get", "memory.recall",
            "memory.reinforce", "memory.forget", "memory.prune_expired",
        ],
    },
    {
        "id": "knowledge",
        "label": "Evidence and claims",
        "status": "available",
        "note": "Assessor names and correctness labels are caller-supplied records; this console does not authenticate reviewer identity or establish independent truth.",
        "operations": [
            "knowledge.add_evidence", "knowledge.add_claim",
            "knowledge.search_claims", "knowledge.assess_claim",
            "knowledge.verify_claim", "knowledge.find_contradictions",
            "knowledge.usable_claims",
        ],
    },
    {
        "id": "confidence",
        "label": "Calibration and abstention",
        "status": "available",
        "note": "Correctness labels and assessor names are explicitly supplied inputs; calibration metrics describe those observations and do not authenticate their independence.",
        "operations": [
            "confidence.record", "confidence.calibrate",
            "confidence.metrics", "confidence.decide",
            "confidence.decide_claim",
        ],
    },
    {
        "id": "rag",
        "label": "RAG workspace",
        "status": "available",
        "operations": [
            "rag.add_document", "rag.search", "rag.search_semantic",
            "rag.search_hybrid", "rag.search_semantic_batch",
            "rag.search_hybrid_batch", "rag.configure_fastembed",
            "rag.prepare_fastembed", "rag.install_fastembed", "rag.configure_fixture_embeddings",
            "rag.prepare_fixture_embeddings", "rag.migrate_embedding_space",
            "rag.compare_embedding_spaces", "rag.cutover_embedding_space",
            "rag.rollback_embedding_space", "rag.reconcile_pending",
            "rag.vector_sync_status", "rag.audit_vector_consistency",
            "rag.delete_document",
        ],
    },
    {
        "id": "generation",
        "label": "Local generation",
        "status": "adapter_required",
        "operations": ["generation.llama_cpp", "generation.learning_augmented", "generation.chat", "generation.chat_augmented", "generation.models"],
        "note": "Connects to a separately running OpenAI-compatible chat-completions endpoint using a user-entered base URL, optional API key, and model ID. No model is downloaded or started by this console.",
    },
    {
        "id": "semantic_retrieval",
        "label": "Embeddings and vector store",
        "status": "optional_local_model",
        "operations": [
            "vector.upsert", "vector.search", "vector.list",
            "vector.delete_document", "rag.configure_fastembed",
            "rag.prepare_fastembed", "rag.configure_fixture_embeddings",
            "rag.prepare_fixture_embeddings", "rag.migrate_embedding_space",
            "rag.compare_embedding_spaces", "rag.cutover_embedding_space",
            "rag.rollback_embedding_space",
        ],
        "note": "Real semantic RAG uses the optional FastEmbed extra and a local model. Model downloads are explicit and start only when the operator presses Install & activate; model files are cached locally. Hash embeddings remain fixture-only.",
    },
    {
        "id": "evaluation",
        "label": "Retrieval evaluation",
        "status": "available",
        "operations": ["evaluation.retrieval", "evaluation.memory"],
        "note": "These are retrieval metrics against caller-supplied relevance IDs. Factuality scoring, blind review, and replay remain in the existing CLI workflow.",
    },
    {
        "id": "multimodal",
        "label": "Multimodal pipeline contracts",
        "status": "fixture_only",
        "operations": ["media.pipeline_fixture"],
        "note": "RAG document workspace extracts common office/PDF/text formats and uses local Tesseract OCR for scanned PDFs and images. Cross-modal image understanding is a separate capability.",
    },
    {
        "id": "providers",
        "label": "Provider discovery",
        "status": "available",
        "operations": ["provider.list", "provider.find"],
        "note": "Registry metadata advertises capabilities; it does not guarantee a provider's runtime compatibility.",
    },
    {
        "id": "backends",
        "label": "Backend registry and SQL replication",
        "status": "available",
        "operations": ["backend.list", "backend.resolve"],
        "note": "Exposes the configured local SQLite document and vector stores. Remote SQL adapters require explicit DBAPI connection configuration and optional drivers.",
    },
    {
        "id": "sql_replication",
        "label": "SQL replication",
        "status": "adapter_required",
        "operations": [],
        "note": "SQLReplicationEngine requires a DBAPIStorageProvider with durable replication journal, fencing, and lease contracts. The built-in SQLiteStore does not implement that contract, so this console does not simulate SQL replication.",
    },
    {
        "id": "runtime",
        "label": "Model/runtime manifests",
        "status": "available",
        "operations": ["runtime_manifest.create", "runtime_manifest.verify", "runtime_manifest.verify_files"],
        "note": "Creates content-addressed manifests by hashing user-specified local files. It does not download models or attest to source claims.",
    },
    {
        "id": "test_center",
        "label": "Test Center",
        "status": "available",
        "operations": ["test.catalog", "test.run"],
        "note": "Runs only fixed allowlisted unittest groups from the configured local tests directory. Live-service integrations, network acquisition, benchmark/stress suites, the legacy capture workflow, and owner-controlled review gates are excluded.",
    },
    {
        "id": "factuality",
        "label": "Factuality runner and replay",
        "status": "cli_workflow",
        "operations": [],
        "note": "Use the existing local factuality runner for paired generation, frozen capture, blind review queue export, review import, and exact-response replay. The console does not create ground-truth labels.",
    },
    {
        "id": "review",
        "label": "Independent review",
        "status": "owner_controlled",
        "operations": [],
        "note": "Reviewer identity/role configuration and independent factuality acceptance remain external, owner-controlled gates.",
    },
    {
        "id": "training",
        "label": "Training adapters",
        "status": "optional_cli",
        "operations": [],
        "note": "PEFT/QLoRA extras and reviewed-dataset training remain explicit CLI/operator workflows; this console does not start expensive training jobs or infer trusted labels.",
    },
]


_TEST_GROUPS = {
    "console": ("test_web_console.py",),
    "learning": (
        "test_learning.py", "test_learning_context.py", "test_learning_feedback.py",
        "test_learning_rule_lifecycle.py", "test_learning_provider_vertical_slice.py",
        "test_generation_learning.py", "test_persistent_generation_feedback_loop.py",
    ),
    "memory_knowledge": (
        "test_memory.py", "test_knowledge.py", "test_confidence.py", "test_consistency.py",
    ),
    "retrieval": (
        "test_chunking.py", "test_rag.py", "test_hybrid_retrieval.py", "test_ranking.py",
        "test_vector_store.py", "test_embedding.py", "test_embedding_migration.py",
        "test_outbox.py",
    ),
    "providers": (
        "test_adapter.py", "test_adapter_concurrency.py", "test_adapter_protocols.py",
        "test_provider_registry.py", "test_providers.py", "test_llama_cpp.py",
        "test_fastembed_backend.py",
    ),
    "evaluation": (
        "test_evaluation.py", "test_evaluation_orchestration.py", "test_holdout_evaluation.py",
        "test_paired_evaluation.py", "test_reproducible_evaluation.py",
        "test_factuality_gate.py",
    ),
    "multimodal": ("test_multimodal.py", "test_multimodal_pipeline.py"),
    "runtime": (
        "test_runtime.py", "test_runtime_manifest.py", "test_runtime_manifest_cli.py",
        "test_test_discovery_integrity.py",
    ),
    "sql": (
        "test_backends.py", "test_sql_adapters.py", "test_sql_federation.py",
        "test_sql_pool.py", "test_sql_replication.py",
    ),
    "training": (
        "test_training_data.py", "test_training_artifact_manifest.py",
        "test_training_adapter.py",
    ),
    "quickstart": ("test_quickstart.py",),
}
_TEST_GROUPS["all_fast"] = tuple(dict.fromkeys(
    filename for group in _TEST_GROUPS.values() for filename in group
))

def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list, set, frozenset)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value




_E2E_SCENARIOS = (
    {
        "id": "learning_feedback_persistence",
        "label": "Learning + correction persistence",
        "description": "Records a real experience and correction, reopens SQLite, and verifies recalled guidance.",
        "prompt": "What parser test cases should be added after discovering that only valid input is covered?",
        "sample_content": "Initial implementation: tests valid input only. Correction: add malformed-input and boundary-condition tests.",
        "scope": "real_core_api",
    },
    {
        "id": "memory_persistence",
        "label": "Memory persistence + recall",
        "description": "Stores a memory, reopens SQLite, and verifies retrieval from the persisted store.",
        "prompt": "Can a saved memory still be read after closing and reopening the SQLite store?",
        "sample_content": "Selfmemo E2E verifies durable SQLite memory and semantic memory recall after restart.",
        "scope": "real_core_api",
    },
    {
        "id": "rag_ingest_retrieve",
        "label": "RAG ingest + retrieval",
        "description": "Indexes a real document in SQLite/FTS and verifies that the actual RAG API retrieves it.",
        "prompt": "Which local index should return the document about SQLite FTS lexical retrieval?",
        "sample_content": "Selfmemo end-to-end validation checks real lexical retrieval from the SQLite FTS document index.",
        "scope": "real_core_api",
    },
    {
        "id": "evidence_abstention",
        "label": "Evidence integrity + abstention",
        "description": "Creates evidence and an unverified claim, then verifies the factuality gate abstains without verified evidence.",
        "prompt": "Can this claim be presented as verified before an explicit assessment?",
        "sample_content": "The example protocol requires signed requests. The source is stored, but the claim has not been independently assessed.",
        "scope": "real_core_api",
    },
    {
        "id": "semantic_embedding_retrieval",
        "label": "Real semantic embedding + RAG",
        "description": "Loads the cached multilingual FastEmbed model, embeds a sample document, and retrieves it by semantic similarity.",
        "prompt": "What guidance should I follow when testing a parser?",
        "sample_content": "Parser validation must cover valid input, malformed input, empty values, boundary lengths, and invalid encodings.",
        "requires_model": True,
        "scope": "real_local_model",
    },
    {
        "id": "all_core",
        "label": "Run all core scenarios",
        "description": "Runs deterministic core scenarios; real-model tests remain separate.",
        "prompt": "Run the deterministic core integration checks.",
        "sample_content": "Isolated SQLite workflows for learning, memory, lexical RAG, and evidence abstention.",
        "scope": "real_core_api",
    },
)


def _run_e2e_scenario(scenario: str, *, embedding_provider: Any | None = None) -> dict[str, Any]:
    """Run one fixed, isolated end-to-end scenario against real Selfmemo APIs."""
    started = time.monotonic()
    if scenario == "all_core":
        results = [
            _run_e2e_scenario(item["id"])
            for item in _E2E_SCENARIOS
            if item["id"] != "all_core" and not item.get("requires_model", False)
        ]
        return {
            "scenario": "all_core",
            "status": "passed" if all(item["status"] == "passed" for item in results) else "failed",
            "duration_ms": round((time.monotonic() - started) * 1000, 2),
            "results": results,
            "summary": {
                "scenarios": len(results),
                "passed": sum(item["status"] == "passed" for item in results),
                "failed": sum(item["status"] != "passed" for item in results),
            },
            "execution": "browser_http_real_core_api_isolated_sqlite",
        }

    allowed = {item["id"] for item in _E2E_SCENARIOS if item["id"] != "all_core"}
    if scenario not in allowed:
        return {
            "scenario": scenario,
            "status": "failed",
            "duration_ms": round((time.monotonic() - started) * 1000, 2),
            "error": "unknown E2E scenario",
        }

    steps: list[dict[str, Any]] = []
    assertions: list[dict[str, Any]] = []
    try:
        with tempfile.TemporaryDirectory(prefix="selfmemo-e2e-") as temporary:
            data_dir = Path(temporary) / "sqlite"
            state = ConsoleState(data_dir, test_root=data_dir / "tests-not-present")
            try:
                def step(name: str, operation: Any) -> Any:
                    step_started = time.monotonic()
                    value = operation()
                    steps.append({
                        "name": name,
                        "status": "passed",
                        "duration_ms": round((time.monotonic() - step_started) * 1000, 2),
                    })
                    return value

                def check(name: str, condition: bool, actual: Any = None) -> None:
                    passed = bool(condition)
                    assertions.append({
                        "name": name,
                        "status": "passed" if passed else "failed",
                        "actual": _jsonable(actual),
                    })
                    if not passed:
                        raise AssertionError(f"{name} failed; actual={actual!r}")

                if scenario == "semantic_embedding_retrieval":
                    if embedding_provider is None:
                        raise RuntimeError("Install & activate or load the cached embedding model before running this scenario.")
                    key = "fastembed:" + embedding_provider.space.model
                    step("Activate configured real embedding provider", lambda: state._activate_embedding_provider(key, embedding_provider))
                    document_id = "e2e-semantic-document"
                    sample = "Parser validation must cover valid input, malformed input, empty values, boundary lengths, and invalid encodings. A robust parser test suite includes negative and edge-case tests."
                    ingest = step("Embed and index sample document", lambda: state.dispatch("rag.add_document", {"id": document_id, "text": sample}))
                    check("Semantic vectors were persisted", "vector" in ingest.providers_succeeded, ingest.providers_succeeded)
                    results = step("Retrieve by semantic query", lambda: state.dispatch("rag.search_semantic", {"query": "What guidance should I follow when testing a parser?", "limit": 5}))
                    check("Semantic retrieval returns the embedded document", any(item.document_id == document_id for item in results), [item.document_id for item in results])

                elif scenario == "learning_feedback_persistence":
                    task = "e2e durable correction workflow"
                    experience = step("Record experience", lambda: state.dispatch(
                        "learning.observe", {
                            "task": task,
                            "input_text": "A parser accepts malformed input.",
                            "output_text": "The first implementation checks only valid input.",
                            "provider": "e2e-local",
                            "model": "test-workflow",
                        }
                    ))
                    step("Record explicit correction", lambda: state.dispatch(
                        "learning.feedback", {
                            "experience_id": experience.id,
                            "score": -1.0,
                            "correction": "Test malformed input and boundary conditions.",
                        }
                    ))
                    step("Close and reopen SQLite stores", state.close)
                    state = ConsoleState(data_dir, test_root=data_dir / "tests-not-present")
                    recalled = step("Recall persisted guidance", lambda: state.dispatch(
                        "learning.recall", {"task": task, "limit": 5}
                    ))
                    check(
                        "Correction survives SQLite close/reopen",
                        any(
                            item.guidance == "Test malformed input and boundary conditions."
                            for item in recalled
                        ),
                        [item.guidance for item in recalled],
                    )

                elif scenario == "memory_persistence":
                    memory = step("Persist memory", lambda: state.dispatch(
                        "memory.remember", {
                            "id": "e2e-memory-persistence",
                            "content": "Selfmemo E2E verifies durable SQLite memory.",
                            "memory_type": "semantic",
                            "importance": 0.8,
                            "confidence": 1.0,
                        }
                    ))
                    step("Close and reopen SQLite stores", state.close)
                    state = ConsoleState(data_dir, test_root=data_dir / "tests-not-present")
                    restored = step("Read persisted memory", lambda: state.dispatch(
                        "memory.get", {"memory_id": memory.id}
                    ))
                    check(
                        "Memory content survives SQLite close/reopen",
                        restored.content == "Selfmemo E2E verifies durable SQLite memory.",
                        restored.content,
                    )
                    recalled = step("Recall memory through search API", lambda: state.dispatch(
                        "memory.recall", {"query": "durable SQLite memory", "limit": 5}
                    ))
                    check(
                        "Memory recall returns the persisted record",
                        any(item.memory.id == memory.id for item in recalled),
                        [item.memory.id for item in recalled],
                    )

                elif scenario == "rag_ingest_retrieve":
                    document_id = "e2e-rag-document"
                    ingest = step("Ingest document into SQLite/FTS", lambda: state.dispatch(
                        "rag.add_document", {
                            "id": document_id,
                            "text": (
                                "Selfmemo end-to-end validation checks real lexical "
                                "retrieval from the SQLite FTS document index."
                            ),
                        }
                    ))
                    check("Document was chunked and indexed", ingest.chunk_count > 0, ingest.chunk_count)
                    results = step("Search through the real RAG API", lambda: state.dispatch(
                        "rag.search", {
                            "query": "SQLite FTS lexical retrieval",
                            "limit": 5,
                        }
                    ))
                    check(
                        "RAG returns the ingested document",
                        any(item.document_id == document_id for item in results),
                        [item.document_id for item in results],
                    )

                elif scenario == "evidence_abstention":
                    evidence = step("Persist source evidence", lambda: state.dispatch(
                        "knowledge.add_evidence", {
                            "source_uri": "local-e2e://evidence/specification",
                            "source_type": "operator_supplied_test_evidence",
                            "content": "The example protocol requires signed requests.",
                        }
                    ))
                    claim = step("Create an unverified evidence-linked claim", lambda: state.dispatch(
                        "knowledge.add_claim", {
                            "id": "e2e-unverified-claim",
                            "statement": "The example protocol requires signed requests.",
                            "proposition_key": "e2e protocol signed requests",
                            "polarity": True,
                            "evidence_ids": [evidence.id],
                        }
                    ))
                    verification = step("Check claim verification state", lambda: state.dispatch(
                        "knowledge.verify_claim", {"claim_id": claim.id}
                    ))
                    check(
                        "New claim remains unverified without assessment",
                        verification.status == "unverified",
                        verification.status,
                    )
                    decision = step("Evaluate abstention gate", lambda: state.dispatch(
                        "confidence.decide", {
                            "confidence": 0.99,
                            "evidence_verified": False,
                            "contradiction_free": True,
                            "scope": "e2e",
                        }
                    ))
                    check(
                        "Gate abstains when evidence is not verified",
                        not decision.allowed and decision.reason == "evidence_not_verified",
                        {"allowed": decision.allowed, "reason": decision.reason},
                    )
            finally:
                state.close()

        return {
            "scenario": scenario,
            "status": "passed",
            "duration_ms": round((time.monotonic() - started) * 1000, 2),
            "steps": steps,
            "assertions": assertions,
            "execution": "browser_http_real_core_api_isolated_sqlite",
            "workspace": "temporary SQLite files removed after completion",
        }
    except Exception as exc:
        return {
            "scenario": scenario,
            "status": "failed",
            "duration_ms": round((time.monotonic() - started) * 1000, 2),
            "steps": steps,
            "assertions": assertions,
            "error": type(exc).__name__,
            "message": ConsoleState._redact_diagnostic_text(exc),
            "traceback": ConsoleState._redact_diagnostic_text(traceback.format_exc(limit=10)),
            "execution": "browser_http_real_core_api_isolated_sqlite",
        }


def _required(args: dict[str, Any], key: str, *, kind: type = str) -> Any:
    value = args.get(key)
    if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
        raise TypeError(f"{key} must be {kind.__name__}")
    if kind is str and not value.strip():
        raise ValueError(f"{key} must not be empty")
    return value



class _FixtureDocumentProcessor:
    """Deterministic test adapter; never opens or decodes the referenced media."""

    def process(self, request: Any) -> ProcessingResult:
        if request.options.get("fail"):
            raise RuntimeError("fixture document processor failure requested")
        artifact = ExtractedArtifact(
            id=str(uuid4()), media_id=request.media.id, modality="document",
            artifact_type="text", content=request.options.get("content", ""),
            provenance=Provenance(
                provider="fixture-document", operation="document.process",
                source_media_id=request.media.id, provider_version="1",
            ),
        )
        return ProcessingResult(status="succeeded", artifacts=(artifact,))


class _FixtureOCRProvider:
    """Deterministic OCR test adapter; never opens or decodes the referenced media."""

    def extract(self, request: Any) -> ProcessingResult:
        if request.options.get("fail"):
            raise RuntimeError("fixture OCR provider failure requested")
        artifact = ExtractedArtifact(
            id=str(uuid4()), media_id=request.media.id, modality="text",
            artifact_type="ocr", content=request.options.get("content", ""),
            provenance=Provenance(
                provider="fixture-ocr", operation="ocr.extract",
                source_media_id=request.media.id, provider_version="1",
                parameters={"languages": list(request.languages), "pages": list(request.page_numbers)},
            ),
        )
        return ProcessingResult(status="succeeded", artifacts=(artifact,))


def _embedding_space(args: dict[str, Any]) -> EmbeddingSpace:
    return EmbeddingSpace(
        provider=_required(args, "provider"),
        model=_required(args, "model"),
        version=_required(args, "version"),
        dimensions=_required(args, "dimensions", kind=int),
    )



class _HashEmbeddingProvider:
    """Deterministic token-hash fixture; exercises vector lifecycle, not semantics."""

    def __init__(self, version: str, dimensions: int) -> None:
        self.version = version
        self.space = EmbeddingSpace(
            provider="fixture-hash", model=f"token-hash-v{version}",
            version=version, dimensions=dimensions,
        )

    def embed(self, texts: Any) -> list[list[float]]:
        output: list[list[float]] = []
        for text in texts:
            vector = [0.0] * self.space.dimensions
            for token in re.findall(r"[\w]+", str(text).casefold()):
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                index = int.from_bytes(digest[:4], "big") % self.space.dimensions
                vector[index] += 1.0 if digest[4] & 1 else -1.0
            norm = math.sqrt(sum(value * value for value in vector))
            if norm == 0.0:
                vector[0] = 1.0
                norm = 1.0
            output.append([value / norm for value in vector])
        return output


class ConsoleState:
    """Owns local stores and routes allowlisted requests to real package APIs."""

    def __init__(
        self, data_dir: str | Path, test_root: str | Path | None = None
    ) -> None:
        self.data_dir = Path(data_dir).expanduser().resolve()
        candidate_test_root = (
            Path(test_root).expanduser().resolve()
            if test_root is not None else (Path.cwd() / "tests").resolve()
        )
        self.test_root = candidate_test_root if candidate_test_root.is_dir() else None
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir = self.data_dir / "uploads"
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.learning_store = SQLiteLearningStore(self.data_dir / "learning.sqlite3")
        self.learning = LearningEngine(self.learning_store)
        self.memory_store = SQLiteMemoryStore(self.data_dir / "memory.sqlite3")
        self.memory = MemoryEngine(self.memory_store)
        self.knowledge = SQLiteKnowledgeStore(self.data_dir / "knowledge.sqlite3")
        self.confidence_store = SQLiteConfidenceStore(self.data_dir / "confidence.sqlite3")
        self.calibrator = ConfidenceCalibrator(self.confidence_store)
        self.abstention = AbstentionPolicy(self.calibrator)
        self.document_store = SQLiteStore(self.data_dir / "documents.sqlite3")
        self.vector_store = SQLiteVectorStore(self.data_dir / "vectors.sqlite3")
        self.backends = BackendRegistry()
        self.backends.register(
            BackendDescriptor("sqlite-primary", "sql", "sqlite", "local", role="primary"),
            self.document_store,
        )
        self.backends.register(
            BackendDescriptor("sqlite-vectors", "vector", "sqlite", "local", role="independent"),
            self.vector_store,
        )
        self.providers = ProviderRegistry()
        self.document_fixture = _FixtureDocumentProcessor()
        self.ocr_fixture = _FixtureOCRProvider()
        self.providers.register(
            ProviderDescriptor(
                "fixture-document", "Deterministic document fixture", "1",
                (ProviderCapability("document.process", modalities=("document",)),),
            ),
            self.document_fixture,
        )
        self.providers.register(
            ProviderDescriptor(
                "fixture-ocr", "Deterministic OCR fixture", "1",
                (ProviderCapability("ocr.extract", modalities=("text",)),),
            ),
            self.ocr_fixture,
        )
        self.embedding_provider = None
        self.active_embedding_provider_key: str | None = None
        self.embedding_providers: dict[str, Any] = {}
        self.rag = RAGEngine(self.document_store)
        # Session-only diagnostics: bounded memory, never written to SQLite or disk.
        self._diagnostics: deque[dict[str, Any]] = deque(maxlen=250)


    def _register_fixture_embedding(self, version: str, dimensions: int) -> tuple[str, Any]:
        version = str(version).strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,24}", version):
            raise ValueError("fixture embedding version must be 1-24 alphanumeric, underscore, or hyphen characters")
        provider = _HashEmbeddingProvider(version, dimensions)
        key = f"fixture-hash-v{version}"
        descriptor = ProviderDescriptor(
            key, "Deterministic token-hash fixture", version,
            (ProviderCapability("embedding.generate", modalities=("text",)),),
            metadata={"fixture_only": True, "algorithm": "sha256-token-hash"},
        )
        self.providers.register(descriptor, provider, replace=True)
        self.embedding_providers[key] = provider
        return key, provider

    def _register_fastembed(self, model_name: str, cache_dir: str | None, *, local_files_only: bool = True) -> tuple[str, Any]:
        from .adapter import ProviderExecutionPolicy
        from .embedding import EmbeddingProviderAdapter
        from .fastembed import FastEmbedBackend

        backend = FastEmbedBackend(
            model_name=model_name,
            cache_dir=Path(cache_dir).expanduser() if cache_dir else None,
            local_files_only=local_files_only,
        )
        descriptor = ProviderDescriptor(
            "fastembed", "FastEmbed local embedding", "1",
            (ProviderCapability("embedding.generate", modalities=("text",)),),
            metadata={"model_name": model_name, "local_files_only": local_files_only},
        )
        space = EmbeddingSpace(
            provider="fastembed", model=model_name, version="1",
            dimensions=backend.embedding_size,
        )
        provider = EmbeddingProviderAdapter(
            descriptor, space, backend,
            execution_policy=ProviderExecutionPolicy(timeout_seconds=None),
        )
        key = f"fastembed:{model_name}"
        self.providers.register(descriptor, provider, replace=True)
        self.embedding_providers[key] = provider
        return key, provider

    def _activate_embedding_provider(self, key: str, provider: Any) -> None:
        rag = RAGEngine(
            self.document_store, embedding_provider=provider,
            vector_store=self.vector_store,
        )
        self.rag = rag
        self.embedding_provider = provider
        self.active_embedding_provider_key = key

    @staticmethod
    def _redact_diagnostic_text(value: Any, limit: int = 4000) -> str:
        text = str(value)[:limit]
        text = re.sub(r"(?i)Bearer\s+[^\s,;]+", "Bearer [REDACTED]", text)
        text = re.sub(
            r"""(?i)(["']?(?:api[_-]?key|authorization|password|passwd|secret|access[_-]?token|refresh[_-]?token|token|cookie|set-cookie|session(?:[_-]?id)?|private[_-]?key|credential)["']?\s*[:=]\s*["']?)([^"'\s,;}]+)""",
            r"\1[REDACTED]", text,
        )
        text = re.sub(
            r"(?i)(https?://[^\s:/@]+:)[^\s/@]+@", r"\1[REDACTED]@", text,
        )
        return text

    def record_diagnostic(
        self, *, layer: str, event: str, request_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        sensitive_key = re.compile(
            r"(?:^|[_-])(?:api[_-]?key|authorization|password|passwd|secret|"
            r"access[_-]?token|refresh[_-]?token|token|cookie|set-cookie|"
            r"session(?:[_-]?id)?|private[_-]?key|credential)(?:$|[_-])",
            re.IGNORECASE,
        )
        safe_details: dict[str, str] = {}
        for index, (key, value) in enumerate((details or {}).items()):
            if index >= 32:
                break
            if value is None:
                continue
            safe_key = str(key)[:80]
            safe_details[safe_key] = (
                "[REDACTED]" if sensitive_key.search(safe_key)
                else self._redact_diagnostic_text(value)
            )
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "request_id": self._redact_diagnostic_text(request_id or str(uuid4()), 128),
            "layer": self._redact_diagnostic_text(layer, 40),
            "event": self._redact_diagnostic_text(event, 80),
            "details": safe_details,
        }
        self._diagnostics.append(entry)
        return entry

    def diagnostics(self) -> dict[str, Any]:
        return {
            "retention": "in_memory_session_only",
            "max_entries": self._diagnostics.maxlen,
            "count": len(self._diagnostics),
            "entries": list(self._diagnostics),
        }

    def clear_diagnostics(self) -> None:
        self._diagnostics.clear()

    def status(self) -> dict[str, Any]:
        return {
            "status": "ready",
            "data_dir": str(self.data_dir),
            "stores": {
                "learning": "SQLite",
                "memory": "SQLite",
                "knowledge": "SQLite",
                "confidence": "SQLite",
                "documents": "SQLite",
                "vectors": "SQLite",
            },
            "backends": [item.descriptor for item in self.backends.list()],
            "providers": [item.descriptor for item in self.providers.list()],
            "generation": "not_configured",
            "semantic_retrieval": (
                "configured" if self.embedding_provider is not None else "not_configured"
            ),
            "embedding_space": (
                self.embedding_provider.space if self.embedding_provider is not None else None
            ),
            "embedding_provider_key": self.active_embedding_provider_key,
            "test_center": (
                {"status": "available", "test_root": str(self.test_root)}
                if self.test_root is not None else {"status": "unavailable", "reason": "test directory not found"}
            ),
        }

    def dispatch(self, operation: str, args: dict[str, Any]) -> Any:
        if not isinstance(operation, str) or not isinstance(args, dict):
            raise TypeError("request must contain an operation string and args object")
        op = operation.strip()
        a = args

        if op == "system.status":
            return self.status()


        if op == "test.catalog":
            return {
                "available": self.test_root is not None,
                "test_root": str(self.test_root) if self.test_root is not None else None,
                "groups": [
                    {"name": name, "files": list(files)}
                    for name, files in _TEST_GROUPS.items()
                ],
                "excluded": [
                    "live-service integration tests", "benchmark/stress tests",
                    "network acquisition tests",
                ],
            }
        if op == "test.run":
            group = _required(a, "group")
            if group not in _TEST_GROUPS:
                raise ValueError(
                    f"unknown test group {group!r}; choose one of {', '.join(_TEST_GROUPS)}"
                )
            if self.test_root is None:
                raise RuntimeError(
                    "test directory is unavailable; start selfmemo-web with --test-root"
                )
            missing = [
                name for name in _TEST_GROUPS[group]
                if not (self.test_root / name).is_file()
            ]
            if missing:
                raise FileNotFoundError(
                    f"allowlisted test files missing under {self.test_root}: {', '.join(missing)}"
                )
            loader = unittest.TestLoader()
            suite = unittest.TestSuite()
            for filename in _TEST_GROUPS[group]:
                suite.addTests(loader.discover(
                    start_dir=str(self.test_root), pattern=filename,
                    top_level_dir=str(self.test_root),
                ))
            stream = io.StringIO()
            result = unittest.TextTestRunner(
                stream=stream, verbosity=2,
            ).run(suite)
            return {
                "group": group,
                "files": list(_TEST_GROUPS[group]),
                "tests_run": result.testsRun,
                "successful": result.wasSuccessful(),
                "failures": [
                    {"test": str(case), "traceback": detail}
                    for case, detail in result.failures
                ],
                "errors": [
                    {"test": str(case), "traceback": detail}
                    for case, detail in result.errors
                ],
                "skipped": [
                    {"test": str(case), "reason": reason}
                    for case, reason in result.skipped
                ],
                "expected_failures": [
                    {"test": str(case), "traceback": detail}
                    for case, detail in result.expectedFailures
                ],
                "unexpected_successes": [
                    str(case) for case in result.unexpectedSuccesses
                ],
                "output": stream.getvalue()[-50000:],
            }


        if op == "backend.list":
            return [item.descriptor for item in self.backends.list(
                kind=a.get("kind"), role=a.get("role"), location=a.get("location")
            )]
        if op == "backend.resolve":
            return self.backends.resolve(
                _required(a, "kind"), a.get("backend_id")
            ).descriptor
        if op == "provider.list":
            return [item.descriptor for item in self.providers.list()]
        if op == "provider.find":
            return [
                item.descriptor for item in self.providers.find(
                    _required(a, "capability"), modality=a.get("modality"),
                    media_type=a.get("media_type"), model_id=a.get("model_id"),
                )
            ]

        if op == "vector.upsert":
            space = _embedding_space(a.get("space", {}))
            items = a.get("records")
            if not isinstance(items, list) or not items:
                raise ValueError("records must be a non-empty array")
            records = [
                VectorRecord(
                    document_id=_required(item, "document_id"),
                    chunk_id=_required(item, "chunk_id"), space=space,
                    values=tuple(item.get("values", ())),
                    metadata=item.get("metadata") or {}, text=item.get("text", ""),
                )
                for item in items
            ]
            self.vector_store.upsert_vectors(records)
            return {"upserted": len(records), "space": space}
        if op == "vector.search":
            return self.vector_store.search_vectors(
                a.get("query_vector", ()), space=_embedding_space(a.get("space", {})),
                limit=a.get("limit", 5),
            )
        if op == "vector.list":
            return self.vector_store.list_vectors(space=_embedding_space(a.get("space", {})))
        if op == "vector.delete_document":
            return {"deleted_vectors": self.vector_store.delete_document(
                _required(a, "document_id"),
                space=_embedding_space(a["space"]) if a.get("space") else None,
            )}

        if op == "rag.configure_fixture_embeddings":
            key, provider = self._register_fixture_embedding(
                a.get("version", "1"), a.get("dimensions", 32)
            )
            self._activate_embedding_provider(key, provider)
            return {"configured": True, "provider_key": key, "space": provider.space, "fixture_only": True}
        if op == "rag.prepare_fixture_embeddings":
            key, provider = self._register_fixture_embedding(
                a.get("version", "2"), a.get("dimensions", 48)
            )
            return {"prepared": True, "provider_key": key, "space": provider.space, "fixture_only": True}
        if op == "rag.configure_fastembed":
            model_name = a.get(
                "model_name", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
            )
            key, provider = self._register_fastembed(model_name, a.get("cache_dir"))
            self._activate_embedding_provider(key, provider)
            return {"configured": True, "provider_key": key, "space": provider.space, "local_files_only": True}
        if op == "rag.install_fastembed":
            model_name = a.get("model_name", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
            cache_dir = a.get("cache_dir") or "~/.cache/fastembed"
            key, provider = self._register_fastembed(model_name, cache_dir, local_files_only=False)
            self._activate_embedding_provider(key, provider)
            return {"installed": True, "configured": True, "provider_key": key, "space": provider.space, "local_files_only": False, "cache_dir": str(Path(cache_dir).expanduser())}
        if op == "rag.prepare_fastembed":
            model_name = _required(a, "model_name")
            key, provider = self._register_fastembed(model_name, a.get("cache_dir"))
            return {"prepared": True, "provider_key": key, "space": provider.space, "local_files_only": True}
        if op == "rag.migrate_embedding_space":
            target_key = _required(a, "target_provider_key")
            target = self.embedding_providers.get(target_key)
            if target is None:
                raise KeyError(f"unknown prepared embedding provider: {target_key}")
            return self.rag.migrate_embedding_space(
                target, batch_size=a.get("batch_size", 32),
                dry_run=a.get("dry_run", True),
            )
        if op == "rag.compare_embedding_spaces":
            target_key = _required(a, "target_provider_key")
            target = self.embedding_providers.get(target_key)
            if target is None or self.embedding_provider is None:
                raise KeyError(f"unknown target provider or no active source provider: {target_key}")
            queries = tuple(
                EvaluationQuery(
                    id=_required(item, "id"), query=_required(item, "query"),
                    relevant_ids=tuple(item.get("relevant_ids", ())),
                )
                for item in a.get("queries", ())
            )
            dataset = EvaluationDataset(queries, name=a.get("name", "embedding-space-comparison"))
            return self.rag.compare_embedding_spaces(
                dataset, self.embedding_provider, target, k=a.get("k", 5)
            )
        if op == "rag.cutover_embedding_space":
            target_key = _required(a, "target_provider_key")
            target = self.embedding_providers.get(target_key)
            if target is None:
                raise KeyError(f"unknown prepared embedding provider: {target_key}")
            report = self.rag.cutover_embedding_space(target)
            self.embedding_provider = target
            self.active_embedding_provider_key = target_key
            return report
        if op == "rag.rollback_embedding_space":
            previous_key = _required(a, "previous_provider_key")
            previous = self.embedding_providers.get(previous_key)
            if previous is None:
                raise KeyError(f"unknown previous embedding provider: {previous_key}")
            report = self.rag.rollback_embedding_space(previous)
            self.embedding_provider = previous
            self.active_embedding_provider_key = previous_key
            return report
        if op == "rag.search_semantic":
            return self.rag.search_semantic(
                _required(a, "query"), limit=a.get("limit", 5)
            )
        if op == "rag.search_hybrid":
            return self.rag.search_hybrid(
                _required(a, "query"), limit=a.get("limit", 5),
                candidate_limit=a.get("candidate_limit"),
                lexical_weight=a.get("lexical_weight", 1.0),
                semantic_weight=a.get("semantic_weight", 1.0),
                rrf_k=a.get("rrf_k", 60), parallel=False,
            )
        if op == "rag.search_semantic_batch":
            return self.rag.search_semantic_batch(
                a.get("queries", ()), limit=a.get("limit", 5)
            )
        if op == "rag.search_hybrid_batch":
            return self.rag.search_hybrid_batch(
                a.get("queries", ()), limit=a.get("limit", 5),
                candidate_limit=a.get("candidate_limit"),
                lexical_weight=a.get("lexical_weight", 1.0),
                semantic_weight=a.get("semantic_weight", 1.0),
                rrf_k=a.get("rrf_k", 60), parallel=False,
            )
        if op == "rag.reconcile_pending":
            return self.rag.reconcile_pending(
                limit=a.get("limit", 100), batch_size=a.get("batch_size", 1)
            )
        if op == "rag.audit_vector_consistency":
            return self.rag.audit_vector_consistency(
                repair=a.get("repair", False), limit=a.get("limit", 1000)
            )

        if op == "evaluation.retrieval":
            queries = tuple(
                EvaluationQuery(
                    id=_required(item, "id"), query=_required(item, "query"),
                    relevant_ids=tuple(item.get("relevant_ids", ())),
                )
                for item in a.get("queries", ())
            )
            dataset = EvaluationDataset(queries, name=a.get("name", "console-retrieval"))
            mode = a.get("mode", "lexical")
            if mode == "lexical":
                retriever = lambda query, limit: self.rag.search(query, limit=limit)
            elif mode == "semantic":
                retriever = lambda query, limit: self.rag.search_semantic(query, limit=limit)
            elif mode == "hybrid":
                retriever = lambda query, limit: self.rag.search_hybrid(
                    query, limit=limit, parallel=False
                )
            else:
                raise ValueError("mode must be lexical, semantic, or hybrid")
            return RetrievalEvaluator().evaluate(
                dataset, retriever, k=a.get("k", 5),
                provider_name=f"sqlite-{mode}",
            )
        if op == "evaluation.memory":
            queries = tuple(
                EvaluationQuery(
                    id=_required(item, "id"), query=_required(item, "query"),
                    relevant_ids=tuple(item.get("relevant_ids", ())),
                )
                for item in a.get("queries", ())
            )
            dataset = EvaluationDataset(queries, name=a.get("name", "console-memory"))
            return RetrievalEvaluator().evaluate(
                dataset,
                lambda query, limit: self.memory.recall(query, limit=limit),
                k=a.get("k", 5), provider_name="sqlite-memory",
            )

        if op == "media.pipeline_fixture":
            media = MediaReference(
                id=a.get("media_id") or str(uuid4()),
                uri=_required(a, "uri"), media_type=_required(a, "media_type"),
                metadata={"test_fixture": True},
            )
            document_enabled = a.get("document_processing", False)
            ocr_enabled = a.get("ocr", False)
            pipeline = MediaPipeline(
                document_processor=self.document_fixture if document_enabled else None,
                ocr_provider=self.ocr_fixture if ocr_enabled else None,
            )
            return pipeline.process(MediaPipelineRequest(
                media=media, document_processing=document_enabled, ocr=ocr_enabled,
                languages=tuple(a.get("languages", ())),
                page_numbers=tuple(a.get("page_numbers", ())),
                document_options={
                    "content": a.get("document_text", ""),
                    "fail": a.get("fail_document", False),
                },
                ocr_options={
                    "content": a.get("ocr_text", ""),
                    "fail": a.get("fail_ocr", False),
                },
            ))

        if op == "runtime_manifest.create":
            manifest = ModelRuntimeManifest.create_from_files(
                model_path=a.get("model_path"),
                runtime_binary_path=_required(a, "runtime_binary_path"),
                auxiliary_paths=a.get("auxiliary_paths", ()),
                model_source_uri=_required(a, "model_source_uri"),
                model_source_revision=_required(a, "model_source_revision"),
                model_license=_required(a, "model_license"),
                runtime_name=_required(a, "runtime_name"),
                runtime_version=_required(a, "runtime_version"),
                runtime_revision=_required(a, "runtime_revision"),
                hardware=a.get("hardware"),
                server_options=a.get("server_options"),
            )
            return manifest.to_dict()
        if op == "runtime_manifest.verify":
            manifest = ModelRuntimeManifest.from_dict(a.get("manifest"))
            return {
                "valid": manifest.verify(),
                "manifest_sha256": manifest.manifest_sha256,
            }
        if op == "runtime_manifest.verify_files":
            manifest = ModelRuntimeManifest.from_dict(a.get("manifest"))
            return {
                "valid": manifest.verify_files(
                    model_path=a.get("model_path"),
                    runtime_binary_path=_required(a, "runtime_binary_path"),
                    auxiliary_paths=a.get("auxiliary_paths", ()),
                ),
                "manifest_sha256": manifest.manifest_sha256,
            }

        if op == "learning.observe":
            return self.learning.observe(
                task=_required(a, "task"), input_text=_required(a, "input_text"),
                output_text=_required(a, "output_text"),
                provider=a.get("provider", "unknown"), model=a.get("model", "unknown"),
                metadata=a.get("metadata"), experience_id=a.get("experience_id"),
            )
        if op == "learning.feedback":
            return self.learning.feedback(
                _required(a, "experience_id"), score=a.get("score"),
                correction=a.get("correction"), notes=a.get("notes", ""),
            )
        if op == "learning.recall":
            return self.learning.recall(_required(a, "task"), limit=a.get("limit", 5))
        if op == "learning.context_assemble":
            assembler = LearningContextAssembler(
                self.learning, self.knowledge, abstention_policy=self.abstention
            )
            return assembler.assemble(
                _required(a, "task"),
                TokenBudget(a.get("context_budget", 4096)),
                claim_confidences=a.get("claim_confidences"),
                scope=a.get("scope", "global"),
                max_rules=a.get("max_rules", 5),
                max_claims=a.get("max_claims", 10),
                allow_guidance_only=a.get("allow_guidance_only", False),
            )
        if op == "learning.rule_status":
            return {"rule_id": _required(a, "rule_id"), "status": self.learning.rule_status(a["rule_id"])}
        if op == "learning.rule_events":
            return self.learning.rule_events(a.get("rule_id"))
        if op == "learning.retract_rule":
            self.learning.retract_rule(
                _required(a, "rule_id"), actor=_required(a, "actor"),
                rationale=_required(a, "rationale"),
            )
            return {"retracted": True}
        if op == "learning.supersede_rule":
            self.learning.supersede_rule(
                _required(a, "rule_id"), _required(a, "replacement_rule_id"),
                actor=_required(a, "actor"), rationale=_required(a, "rationale"),
            )
            return {"superseded": True}
        if op == "learning.mark_rule_conflict":
            conflict_id = self.learning.mark_rule_conflict(
                _required(a, "rule_a"), _required(a, "rule_b"),
                actor=_required(a, "actor"), rationale=_required(a, "rationale"),
            )
            return {"conflict_id": conflict_id}
        if op == "learning.resolve_rule_conflict":
            self.learning.resolve_rule_conflict(
                _required(a, "conflict_id"), keep_rule_id=_required(a, "keep_rule_id"),
                retire_rule_id=_required(a, "retire_rule_id"),
                disposition=a.get("disposition", "superseded"),
                actor=_required(a, "actor"), rationale=_required(a, "rationale"),
            )
            return {"resolved": True}

        if op == "memory.remember":
            item = MemoryRecord(
                id=a.get("id") or str(uuid4()), content=_required(a, "content"),
                memory_type=a.get("memory_type", "episodic"),
                metadata=a.get("metadata") or {}, importance=a.get("importance", 0.5),
                confidence=a.get("confidence", 1.0), expires_at=a.get("expires_at"),
            )
            return self.memory.remember(item)
        if op == "memory.get":
            return self.memory.get(_required(a, "memory_id"))
        if op == "memory.recall":
            return self.memory.recall(
                _required(a, "query"), memory_type=a.get("memory_type"),
                limit=a.get("limit", 5),
            )
        if op == "memory.reinforce":
            return self.memory.reinforce(
                _required(a, "memory_id"),
                importance_delta=a.get("importance_delta", 0.05),
                confidence_delta=a.get("confidence_delta", 0.0),
            )
        if op == "memory.forget":
            return {"deleted": self.memory.forget(_required(a, "memory_id"))}
        if op == "memory.prune_expired":
            return {"deleted_count": self.memory.prune_expired(now=a.get("now"))}

        if op == "knowledge.add_evidence":
            evidence = EvidenceSource.from_content(
                source_uri=_required(a, "source_uri"),
                source_type=_required(a, "source_type"),
                content=_required(a, "content"),
                evidence_id=a.get("evidence_id"), metadata=a.get("metadata"),
            )
            self.knowledge.add_evidence(evidence)
            return evidence
        if op == "knowledge.add_claim":
            claim = KnowledgeClaim(
                id=a.get("id") or str(uuid4()), statement=_required(a, "statement"),
                proposition_key=_required(a, "proposition_key"),
                polarity=a.get("polarity", True),
                evidence_ids=tuple(a.get("evidence_ids") or ()),
            )
            self.knowledge.add_claim(claim)
            return claim
        if op == "knowledge.search_claims":
            return self.knowledge.search_claims(_required(a, "query"), limit=a.get("limit", 10))
        if op == "knowledge.assess_claim":
            return self.knowledge.assess_claim(
                _required(a, "claim_id"), status=_required(a, "status"),
                assessed_by=_required(a, "assessed_by"),
                rationale=_required(a, "rationale"),
            )
        if op == "knowledge.verify_claim":
            return self.knowledge.verify_claim(_required(a, "claim_id"))
        if op == "knowledge.find_contradictions":
            return self.knowledge.find_contradictions(_required(a, "claim_id"))
        if op == "knowledge.usable_claims":
            return self.knowledge.usable_claims(a.get("proposition_key"))

        if op == "confidence.record":
            item = ConfidenceObservation(
                id=a.get("id") or str(uuid4()), confidence=a.get("confidence"),
                correct=a.get("correct"), assessed_by=_required(a, "assessed_by"),
                rationale=_required(a, "rationale"), scope=a.get("scope", "global"),
            )
            self.confidence_store.record(item)
            return item
        if op == "confidence.calibrate":
            return self.calibrator.calibrate(a.get("confidence"), scope=a.get("scope", "global"))
        if op == "confidence.metrics":
            return self.calibrator.metrics(scope=a.get("scope", "global"))
        if op == "confidence.decide":
            return self.abstention.decide(
                a.get("confidence"), evidence_verified=a.get("evidence_verified"),
                contradiction_free=a.get("contradiction_free"), scope=a.get("scope", "global"),
            )
        if op == "confidence.decide_claim":
            return self.abstention.decide_claim(
                self.knowledge, _required(a, "claim_id"), a.get("confidence"),
                scope=a.get("scope", "global"),
            )

        if op == "rag.add_document":
            document = Document(
                id=a.get("id") or str(uuid4()), text=_required(a, "text"),
                metadata=a.get("metadata") or {},
            )
            return self.rag.add_document(
                document, chunk_size=a.get("chunk_size", 800),
                overlap=a.get("overlap", 120),
            )
        if op == "rag.search":
            return self.rag.search(_required(a, "query"), limit=a.get("limit", 5))
        if op == "rag.delete_document":
            document_id = _required(a, "document_id")
            document = self.document_store.get_document(document_id)
            deleted = self.rag.delete_document(document_id)
            if deleted:
                try:
                    # A restarted console has no active embedding provider, so
                    # RAGEngine cannot infer which persisted vector spaces to clean.
                    # Delete this document across all local embedding spaces.
                    self.vector_store.delete_document(document_id)
                except Exception as exc:
                    self.record_diagnostic(
                        layer="api", event="rag_vector_cleanup_failed",
                        details={"document_id": document_id, "error": type(exc).__name__, "message": exc},
                    )
            if deleted and document is not None:
                stored_file = document.metadata.get("stored_file")
                if isinstance(stored_file, str):
                    candidate = (self.data_dir / stored_file).resolve()
                    if candidate.parent == self.upload_dir.resolve():
                        candidate.unlink(missing_ok=True)
            return {"deleted": deleted}
        if op == "rag.vector_sync_status":
            return self.rag.vector_sync_status()

        if op in {"generation.llama_cpp", "generation.learning_augmented", "generation.chat", "generation.chat_augmented", "generation.models"}:
            from .llama_cpp import LlamaCppGenerationProvider
            base_url = _required(a, "base_url")
            parsed = urlsplit(base_url)
            if (
                parsed.scheme not in ("http", "https")
                or parsed.username or parsed.password or not parsed.hostname
                or parsed.query or parsed.fragment
                or parsed.path not in ("", "/", "/v1")
            ):
                raise ValueError("generation endpoint must be an HTTP(S) base URL with optional /v1 path")
            try:
                port = parsed.port
            except ValueError as exc:
                raise ValueError("generation endpoint port must be between 1 and 65535") from exc
            if port is not None and not 1 <= port <= 65535:
                raise ValueError("generation endpoint port must be between 1 and 65535")
            provider = LlamaCppGenerationProvider(
                base_url, model=a.get("model", "local-model"),
                api_key=a.get("api_key") or None,
            )
            if op == "generation.models":
                return {"models": list(provider.list_models())}
            config = GenerationConfig(
                temperature=a.get("temperature", 0.2), top_p=a.get("top_p", 1.0),
                max_tokens=a.get("max_tokens", 512), seed=a.get("seed"),
            )
            if op in {"generation.chat", "generation.chat_augmented"}:
                messages = a.get("messages")
                if not isinstance(messages, list) or not messages:
                    raise ValueError("messages must be a non-empty array")
                if len(messages) > 40:
                    raise ValueError("messages must not exceed 40 entries")
                if any(
                    not isinstance(item, dict)
                    or item.get("role") not in {"user", "assistant"}
                    or not isinstance(item.get("content"), str)
                    or not item["content"].strip()
                    for item in messages
                ):
                    raise ValueError("each chat message must have a user/assistant role and non-empty content")
                if messages[-1]["role"] != "user":
                    raise ValueError("the final chat message must be from the user")
                prompt = messages[-1]["content"]
                if op == "generation.chat":
                    return provider.generate(GenerationRequest(
                        prompt=prompt,
                        messages=tuple(messages),
                        config=config,
                        system_prompt=a.get("system_prompt") or None,
                    ))

                context_budget = a.get("context_budget", 4096)
                memory_limit = a.get("memory_limit", 5)
                rag_limit = a.get("rag_limit", 5)
                retrieval_mode = a.get("retrieval_mode", "lexical")
                for name, limit in (("memory_limit", memory_limit), ("rag_limit", rag_limit)):
                    if isinstance(limit, bool) or not isinstance(limit, int) or not 0 <= limit <= 10:
                        raise ValueError(f"{name} must be an integer between 0 and 10")
                if not isinstance(retrieval_mode, str) or retrieval_mode not in {"lexical", "semantic", "hybrid"}:
                    raise ValueError("retrieval_mode must be lexical, semantic, or hybrid")
                budget = TokenBudget(context_budget)
                assembler = LearningContextAssembler(
                    self.learning, self.knowledge, abstention_policy=self.abstention
                )
                packet = assembler.assemble(
                    prompt,
                    budget,
                    claim_confidences=a.get("claim_confidences"),
                    scope=a.get("scope", "global"),
                    max_rules=a.get("max_rules", 5),
                    max_claims=a.get("max_claims", 10),
                    allow_guidance_only=a.get("allow_guidance_only", False),
                )
                supplemental: dict[str, list[dict[str, Any]]] = {}
                if not packet.abstention_required:
                    candidates: list[ContextCandidate] = []
                    if memory_limit:
                        candidates.extend(
                            ContextCandidate.from_memory_recall(hit)
                            for hit in self.memory.recall(prompt, limit=memory_limit)
                        )
                    if rag_limit:
                        if retrieval_mode == "semantic":
                            rag_hits = self.rag.search_semantic(prompt, limit=rag_limit)
                        elif retrieval_mode == "hybrid":
                            rag_hits = self.rag.search_hybrid(prompt, limit=rag_limit)
                        else:
                            rag_hits = self.rag.search(prompt, limit=rag_limit)
                        candidates.extend(
                            ContextCandidate.from_search_result(hit) for hit in rag_hits
                        )
                    remaining_budget = max(0, budget.max_tokens - packet.token_count)
                    minimum_envelope_budget = (
                        assembler.context_assembler.counter.count_tokens(
                            ContextFormatter.format(())
                        )
                    )
                    if candidates and remaining_budget >= minimum_envelope_budget:
                        retrieved = assembler.context_assembler.assemble(
                            candidates, TokenBudget(remaining_budget)
                        )
                        for item in retrieved.selected:
                            record = {
                                "id": item.id,
                                "content": item.content,
                                "source": item.source,
                                "metadata": dict(item.metadata),
                                "provenance": dict(item.provenance),
                                "trust": (
                                    "unverified_memory" if item.source == "memory"
                                    else "unverified_retrieval"
                                ),
                            }
                            supplemental.setdefault(item.source, []).append(record)
                return LearningAugmentedGenerator().generate(
                    provider, prompt, packet, config=config,
                    system_prompt=a.get("system_prompt") or None,
                    messages=tuple(messages),
                    supplemental_context=supplemental,
                )
            prompt = _required(a, "prompt")
            if op == "generation.llama_cpp":
                return provider.generate(GenerationRequest(
                    prompt=prompt, config=config,
                    system_prompt=a.get("system_prompt"),
                ))
            assembler = LearningContextAssembler(self.learning, self.knowledge, abstention_policy=self.abstention)
            packet = assembler.assemble(
                _required(a, "task"),
                TokenBudget(a.get("context_budget", 4096)),
                claim_confidences=a.get("claim_confidences"),
                scope=a.get("scope", "global"),
                allow_guidance_only=a.get("allow_guidance_only", False),
            )
            return LearningAugmentedGenerator().generate(
                provider, prompt, packet, config=config,
                system_prompt=a.get("system_prompt"),
            )

        raise KeyError(f"unsupported console operation: {op}")


    def list_rag_documents(self, limit: int = 100) -> list[dict[str, Any]]:
        return self.document_store.list_documents(limit=limit)

    def add_rag_text(self, title: str, text: str) -> dict[str, Any]:
        if not isinstance(title, str) or not title.strip():
            raise ValueError("document title must not be empty")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("document text must not be empty")
        if len(text) > 2_000_000:
            raise ValueError("document text exceeds the 2,000,000 character limit")
        metadata = {
            "source_name": title.strip()[:240], "source_type": "operator_text",
            "extraction_method": "direct_text",
            "source_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        }
        report = self.dispatch("rag.add_document", {
            "id": str(uuid4()), "text": text, "metadata": metadata,
        })
        return {"report": report, "metadata": metadata}

    def add_rag_file(self, filename: str, payload: bytes, *, ocr_enabled: bool = True,
                     ocr_languages: str = "tur+eng") -> dict[str, Any]:
        extracted = extract_document(filename, payload, ocr_enabled=ocr_enabled,
                                      ocr_languages=ocr_languages)
        document_id = str(uuid4())
        stored_name = document_id + Path(filename).suffix.casefold()
        stored_path = self.upload_dir / stored_name
        stored_path.write_bytes(payload)
        metadata = dict(extracted.metadata)
        metadata["stored_file"] = "uploads/" + stored_name
        try:
            report = self.dispatch("rag.add_document", {
                "id": document_id, "text": extracted.text, "metadata": metadata,
            })
        except Exception:
            stored_path.unlink(missing_ok=True)
            raise
        return {"report": report, "metadata": metadata,
                "text_preview": extracted.text[:1200]}

    def seed_sample_vector_database(self) -> dict[str, Any]:
        if self.embedding_provider is None:
            cache_dir = str(Path("~/.cache/fastembed").expanduser())
            key, provider = self._register_fastembed(
                "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                cache_dir, local_files_only=False,
            )
            self._activate_embedding_provider(key, provider)
        samples = (
            ("demo-rag-01", "Selfmemo yerel RAG çalışma alanı", "Selfmemo RAG belgeleri yerel SQLite veritabanında saklar. Metinler parçalara ayrılır, kaynak metaverisi korunur ve FastEmbed ile vektörler üretilir."),
            ("demo-rag-02", "Kanıt ve kaynak güvenilirliği", "Bir belgenin yüklenmiş olması içeriğinin doğru olduğunu kanıtlamaz. Kaynak, sayfa, alıntı ve çıkarım yöntemi provenance olarak tutulmalı; doğrulanmamış iddialar kanıt olarak sunulmamalıdır."),
            ("demo-rag-03", "Türkçe embedding ve semantik arama", "Çok dilli embedding modeli Türkçe sorgular ile Türkçe ve İngilizce belge parçaları arasında anlamsal benzerlik araması yapabilir. Model değiştiğinde embedding space kimliği ve boyutu uyumlu olmalıdır."),
            ("demo-rag-04", "OCR taranmış PDF belgeleri", "Taranmış PDF sayfaları görsel içerir ve metin katmanı bulunmayabilir. OCR, Tesseract ve Türkçe dil paketi ile sayfa görüntülerindeki karakterleri metne dönüştürür. OCR hataları kaynak metinde ayrıca belirtilmelidir."),
            ("demo-rag-05", "Vektör veritabanı ve hibrit arama", "SQLite FTS anahtar kelime araması sağlar. Vektör indeksi semantik benzerlik araması sağlar. Hibrit retrieval iki sıralamayı birleştirir; kaynak metin ve doğruluk değerlendirmesi ayrı tutulur."),
        )
        reports = []
        try:
            for document_id, title, text in samples:
                report = self.dispatch("rag.add_document", {
                    "id": document_id, "text": text,
                    "metadata": {"source_name": title, "source_type": "selfmemo_demo_corpus",
                                 "extraction_method": "bundled_sample_text"},
                })
                if "vector" not in report.providers_succeeded:
                    raise RuntimeError(
                        f"sample document {document_id} was stored lexically but vector indexing failed: "
                        f"{report.provider_errors.get('embedding') or report.provider_errors.get('vector')}"
                    )
                reports.append(report)
        except Exception:
            for document_id, _, _ in samples:
                self.rag.delete_document(document_id)
            raise
        return {"seeded": len(reports), "document_ids": [item.document_id for item in reports],
                "embedding_space": self.embedding_provider.space,
                "vector_database": str(self.vector_store.database),
                "vectorized": sum("vector" in item.providers_succeeded for item in reports),
                "note": "Synthetic demo corpus only; not factuality ground truth."}

    def close(self) -> None:
        for registration in self.providers.list():
            closer = getattr(registration.provider, "close", None)
            if callable(closer):
                closer()
        for store in (
            self.learning_store, self.memory_store, self.knowledge,
            self.confidence_store, self.document_store, self.vector_store,
        ):
            store.close()


_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Selfmemo Test Console</title>
<style>
:root{
 color-scheme:light;
 --page:#f3f5f8;--surface:#fff;--surface-muted:#f7f9fb;
 --ink:#17212b;--muted:#5c6b7a;--line:#d9e0e8;
 --brand:#245b86;--brand-strong:#17476d;--focus:#0b78c8;
 --success-bg:#e8f5ed;--success-ink:#17643a;--danger-bg:#fff0ef;
 --shadow:0 1px 2px rgba(18,35,52,.05),0 8px 24px rgba(18,35,52,.035);
 font:16px/1.55 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
 color:var(--ink);background:var(--page);font-synthesis:none;text-rendering:optimizeLegibility
}
*{box-sizing:border-box}
body{margin:0;min-width:320px}
header{
 min-height:62px;background:#172632;color:#fff;display:flex;align-items:center;
 justify-content:space-between;gap:16px;padding:12px clamp(16px,3vw,32px);
 border-bottom:1px solid #304452
}
header strong{font-size:16px;letter-spacing:.01em}
header .meta{font-size:12px;color:#d5e0e8}
main{display:grid;grid-template-columns:252px minmax(0,1fr);min-height:calc(100vh - 62px)}
nav{
 background:var(--surface);border-right:1px solid var(--line);padding:18px 12px;
 position:sticky;top:0;height:calc(100vh - 62px);overflow:auto
}
nav button{
 display:flex;align-items:center;width:100%;min-height:40px;text-align:left;
 border:0;border-radius:8px;background:transparent;padding:9px 12px;
 color:#354656;font:inherit;font-size:14px;cursor:pointer;transition:background .15s,color .15s
}
nav button.active{background:#eaf1f7;color:#164b73;font-weight:650}
nav button:hover{background:#f0f4f7}
nav button:focus-visible,button:focus-visible,input:focus-visible,select:focus-visible,
textarea:focus-visible{outline:3px solid var(--focus);outline-offset:2px}
section{padding:clamp(18px,3vw,34px);max-width:1440px;width:100%;margin:0 auto}
h1{font-size:clamp(22px,2vw,28px);line-height:1.25;letter-spacing:-.025em;margin:0 0 6px}
p.sub{color:var(--muted);margin:0 0 22px;max-width:76ch}
.panel{
 background:var(--surface);border:1px solid var(--line);border-radius:12px;
 padding:clamp(14px,2vw,22px);margin:16px 0;box-shadow:var(--shadow);min-width:0
}
.panel>strong,.panel .actions>strong{font-size:15px;font-weight:700}
label{display:block;font-weight:650;font-size:13px;margin:14px 0 6px;color:#263746}
select,input,textarea{
 width:100%;min-height:42px;border:1px solid #c5d0da;border-radius:7px;
 padding:9px 11px;font:14px/1.45 ui-monospace,SFMono-Regular,Consolas,monospace;
 background:#fff;color:var(--ink);max-width:100%
}
textarea{min-height:190px;resize:vertical}
input[type=checkbox]{width:auto;min-height:0;accent-color:var(--brand);vertical-align:middle}
button{font:inherit}
button.run{
 margin-top:12px;background:var(--brand);color:#fff;border:1px solid var(--brand);
 border-radius:7px;padding:10px 16px;font-weight:650;cursor:pointer
}
button.run:hover{background:var(--brand-strong)}
button.run:disabled{opacity:.55;cursor:wait}
button:not(.run){
 border:1px solid #c7d1db;background:#fff;color:#263746;border-radius:7px;
 padding:8px 11px;cursor:pointer
}
button:not(.run):hover{background:#f2f6f9}
button:disabled{opacity:.55;cursor:not-allowed}
pre{
 white-space:pre-wrap;overflow-wrap:anywhere;background:#18232d;color:#e2ebf2;
 border:1px solid #263541;border-radius:8px;padding:14px;min-height:72px;
 max-height:260px;overflow:auto;font:13px/1.55 ui-monospace,SFMono-Regular,Consolas,monospace
}
#runtimeDetails{margin-top:12px}#runtimeDetails summary{width:fit-content;cursor:pointer;color:var(--brand-strong);font-size:13px;font-weight:650;padding:5px 2px}#runtimeDetails summary:focus-visible{outline:3px solid var(--focus);outline-offset:3px;border-radius:4px}#status{max-height:190px}
.meta{font-size:12px;color:var(--muted);line-height:1.5}
.status{
 display:inline-flex;align-items:center;gap:6px;padding:5px 9px;border-radius:999px;
 background:#edf2f6;color:#344b5d;font-size:12px;font-weight:650
}
#connection{background:var(--success-bg);color:var(--success-ink)}
.actions{display:flex;gap:9px;align-items:center;flex-wrap:wrap}
.actions>*{min-width:0}
#chatMessages{background:var(--surface-muted);border-color:var(--line)}
#chatMessages>div{max-width:min(88%,900px);padding:12px 14px!important;border:1px solid var(--line);border-radius:12px!important;box-shadow:0 1px 2px rgba(18,35,52,.04)}
#chatMessages>div:has(strong:first-child){margin-left:auto}
#chatMessages>div strong{font-size:12px;color:#3b5366}
#chatInput{min-height:92px}
#e2eScenarios button{font-size:13px}
#boundaries{margin-top:10px;line-height:1.7}
[hidden]{display:none!important}
@media(min-width:1500px){section{padding-left:42px;padding-right:42px}}
@media(max-width:820px){
 main{grid-template-columns:1fr}
 nav{
  position:sticky;z-index:5;top:0;height:auto;max-height:190px;
  border-right:0;border-bottom:1px solid var(--line);display:flex;gap:6px;
  overflow-x:auto;overflow-y:hidden;padding:9px 12px;scrollbar-width:thin
 }
 nav button{flex:0 0 auto;width:auto;min-height:38px;white-space:nowrap}
 section{padding:20px 16px}
}
@media(max-width:520px){
 header{align-items:flex-start;flex-direction:column;gap:3px;padding:11px 16px}
 header .meta{font-size:11px}
 section{padding:16px 12px}
 .panel{padding:13px;border-radius:10px;margin:12px 0}
 .actions{gap:7px}
 .actions button{font-size:12px}
 #chatMessages>div{max-width:100%}
 textarea{min-height:160px}
}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{scroll-behavior:auto!important;transition:none!important;animation:none!important}}
</style></head>
<body>
<header><strong>Selfmemo / Test Console</strong><span class="meta" style="color:#dce5ee">Local-only · SQLite · No telemetry</span></header>
<main><nav id="nav" aria-label="Console capabilities"></nav><section aria-label="Selected capability workspace">
<h1 id="heading">System status</h1><p class="sub" id="description">Directly exercise the installed Selfmemo Python APIs. Results and exceptions are returned without synthetic success states.</p>
<div class="panel" aria-label="Runtime status"><div class="actions"><span role="status" aria-live="polite" class="status" id="connection">Checking local API…</span><button id="refresh">Refresh status</button></div><details id="runtimeDetails"><summary>Runtime details</summary><pre id="status">Loading…</pre></details></div>
<div class="panel">
<label for="operation">Operation</label><select id="operation"></select>
<label for="args">Arguments (JSON)</label><textarea id="args" spellcheck="false">{}</textarea>
<div class="actions"><button class="run" id="execute">Execute operation</button><span class="meta" id="hint">Mutating operations write to the local SQLite test database.</span></div>
</div>

<div class="panel" id="embeddingSetupPanel">
<div class="actions"><strong>Local Embedding Model</strong><span class="status" id="embeddingStatus">Not configured</span></div>
<p class="meta">Install & activate downloads the open-source multilingual FastEmbed model only after this explicit click. Model files stay in the local cache. Install the optional Python extra first. Existing documents are not silently re-embedded; ingest them again or use embedding-space migration.</p>
<label for="embeddingModel">Embedding model</label><select id="embeddingModel"><option value="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2">Multilingual MiniLM L12 · 384 dimensions · recommended</option><option value="sentence-transformers/paraphrase-multilingual-mpnet-base-v2">Multilingual MPNet Base · 768 dimensions · higher capacity</option></select>
<label for="embeddingCache">Local model cache directory</label><input id="embeddingCache" value="~/.cache/fastembed" autocomplete="off">
<div class="actions"><button class="run" id="installEmbedding">Install &amp; activate model</button><button id="loadCachedEmbedding" type="button">Load cached model</button><span class="meta" id="embeddingInstallResult">No embedding model loaded.</span></div>
</div>
<div class="panel" id="ragWorkspacePanel">
<div class="actions"><strong>RAG Knowledge Workspace</strong><span class="meta">Local SQLite · source metadata · OCR</span></div>
<p class="meta">Add text or upload a document. PDF, DOCX, PPTX, XLSX, CSV, TXT, Markdown, HTML and common image formats are supported. Scanned PDFs and images use local Tesseract OCR. Files are processed locally and are not sent to an external service.</p>
<label for="ragTextTitle">Text/document title</label><input id="ragTextTitle" maxlength="240" value="My knowledge note" autocomplete="off">
<label for="ragTextContent">Paste text</label><textarea id="ragTextContent" style="min-height:120px" placeholder="Paste knowledge, notes, specifications or source text here…"></textarea>
<div class="actions"><button class="run" id="ragAddText" type="button">Add text to RAG</button></div>
<label for="ragFileInput">Upload documents (up to 10 files)</label><input id="ragFileInput" type="file" multiple accept=".pdf,.docx,.pptx,.xlsx,.csv,.txt,.md,.markdown,.html,.htm,.json,.yaml,.yml,.png,.jpg,.jpeg,.tif,.tiff,.bmp,.webp">
<div class="actions"><label style="margin:0"><input id="ragOcrEnabled" type="checkbox" checked> OCR scanned PDF/image pages</label><label for="ragOcrLanguages" style="margin:0 0 0 12px">OCR languages</label><select id="ragOcrLanguages" style="width:auto"><option value="tur+eng">Turkish + English</option><option value="eng">English</option></select><button id="ragUploadFile" type="button">Upload and index</button></div>
<div class="actions"><button class="run" id="ragSeedDemo" type="button">Install sample vector database</button><span class="meta">Creates a persistent 5-document demo corpus and real vectors. If no model is active, this explicit action downloads the default multilingual MiniLM model first.</span></div>
<div class="actions"><div style="flex:1"><label for="ragSearchQuery">Search your knowledge base</label><input id="ragSearchQuery" placeholder="Ask a question or search for a concept"></div><div><label for="ragSearchMode">Retrieval mode</label><select id="ragSearchMode"><option value="hybrid">Hybrid</option><option value="semantic">Semantic</option><option value="lexical">Lexical</option></select></div><button class="run" id="ragSearch" type="button">Search</button></div>
<pre id="ragWorkspaceResult">No document operation performed.</pre>
<strong>Indexed documents</strong><div id="ragDocumentList" class="meta">Loading documents…</div>
</div>
<div class="panel" id="e2ePanel">
<div class="actions"><strong>Browser E2E Playground</strong><span class="meta">Real Selfmemo APIs · isolated temporary SQLite · no fixture success</span></div>
<p class="meta">Each scenario starts from an isolated database, executes a complete core workflow, checks explicit assertions, and removes its temporary data. External model, hardware, and independent human-review checks are not represented as passed.</p>
<div class="actions" id="e2eScenarios"><span class="meta">Loading E2E scenarios…</span></div>
<pre id="e2eResult">No E2E scenario executed.</pre>
</div>

<div class="panel" id="chatPanel">
<div class="actions"><strong>Live Model Chat</strong><span class="status" id="chatConnection">Not connected</span></div>
<p class="meta">Connects directly to an OpenAI-compatible chat-completions endpoint. Endpoint credentials and conversation history remain in this browser session; they are not written to SQLite.</p>
<label for="chatBaseUrl">API Base URL</label><input id="chatBaseUrl" type="url" value="http://127.0.0.1:8080/v1" placeholder="http://127.0.0.1:8080/v1">
<label for="chatApiKey">API Key (optional)</label><input id="chatApiKey" type="password" autocomplete="off" placeholder="Bearer token">
<label for="chatModel">Model ID</label><input id="chatModel" value="local-model" placeholder="Model identifier exposed by the server">
<label for="chatSystem">System Prompt (optional)</label><textarea id="chatSystem" style="min-height:76px" placeholder="Optional system instructions"></textarea>
<label><input id="chatAugmented" type="checkbox" style="width:auto;margin-right:7px">Use learning-augmented chat</label>
<div id="chatAugmentedOptions" hidden style="border:1px solid #dfe3e8;border-radius:6px;padding:12px;margin:8px 0">
<p class="meta">Augmented mode applies evidence gates and adds retrieved memory/RAG as unverified reference context. Retrieved content is sent to the configured model endpoint. Unverified retrieval is never treated as factual proof.</p>
<label for="chatRetrievalMode">RAG retrieval mode</label><select id="chatRetrievalMode"><option value="lexical">Lexical</option><option value="semantic">Semantic (requires configured local embeddings)</option><option value="hybrid">Hybrid (requires configured local embeddings)</option></select>
<div class="actions"><div style="flex:1;min-width:110px"><label for="chatMemoryLimit">Memory results (0–10)</label><input id="chatMemoryLimit" type="number" min="0" max="10" step="1" value="5"></div><div style="flex:1;min-width:110px"><label for="chatRagLimit">RAG results (0–10)</label><input id="chatRagLimit" type="number" min="0" max="10" step="1" value="5"></div><div style="flex:1;min-width:130px"><label for="chatContextBudget">Context budget (tokens)</label><input id="chatContextBudget" type="number" min="1" max="32768" step="1" value="4096"></div></div>
<label><input id="chatAllowGuidanceOnly" type="checkbox" style="width:auto;margin-right:7px">Allow guidance-only generation (explicit non-factual tasks only)</label>
</div>
<div class="actions"><div style="flex:1;min-width:120px"><label for="chatTemperature">Temperature</label><input id="chatTemperature" type="number" min="0" max="2" step="0.1" value="0.2"></div><div style="flex:1;min-width:120px"><label for="chatMaxTokens">Max Tokens</label><input id="chatMaxTokens" type="number" min="1" max="32768" step="1" value="1024"></div></div>
<p class="meta">Security: use HTTPS when sending an API key to a non-local network endpoint. HTTP does not encrypt credentials.</p>
<div class="actions"><button id="testChatConnection">Test Connection</button><span class="meta" id="chatProbeResult">Connection not tested.</span></div>
<div id="chatMessages" aria-live="polite" style="border:1px solid #dfe3e8;border-radius:6px;padding:12px;min-height:180px;max-height:420px;overflow:auto;margin-top:14px"><span class="meta">No messages yet. Configure the endpoint and send a message.</span></div>
<label for="chatInput">Message</label><textarea id="chatInput" style="min-height:84px" placeholder="Write a message…"></textarea>
<div class="actions"><span class="meta">Test prompts:</span><button id="promptGreeting" type="button">Greeting</button><button id="promptFactual" type="button">Factual question</button><button id="promptLearning" type="button">Learning recall</button></div>
<div class="actions"><button class="run" id="sendChat">Send message</button><button id="clearChat">Clear conversation</button><span class="meta" id="chatMeta">Conversation is held in memory only.</span></div>
</div>
<div class="panel"><strong>Result / exception</strong><pre id="result">No operation executed.</pre></div>
<div class="panel">
<div class="actions"><strong>Session diagnostics</strong><span class="meta">Memory only · max 250 entries · secrets redacted</span><button id="refreshDiagnostics">Refresh</button><button id="copyDiagnostics">Copy JSON</button><button id="downloadDiagnostics">Download JSON</button><button id="clearDiagnostics">Clear</button></div>
<pre id="diagnostics">No diagnostics captured.</pre>
</div>
<div class="panel"><strong>Capability boundaries</strong><div id="boundaries" class="meta"></div></div>
</section></main>
<script>
const $=id=>document.getElementById(id);let features=[];let selected=null;
const nativeFetch=window.fetch.bind(window);
function sendClientDiagnostic(event,details,requestId){const id=requestId||(crypto.randomUUID?crypto.randomUUID():String(Date.now()));nativeFetch("/api/diagnostics/client",{method:"POST",headers:{"Content-Type":"application/json","X-Request-ID":id},body:JSON.stringify({event,details,request_id:id})}).catch(()=>{});}
window.addEventListener("error",event=>sendClientDiagnostic("javascript_error",{message:event.message,source:event.filename,line:event.lineno,column:event.colno,stack:event.error?.stack}));
window.addEventListener("unhandledrejection",event=>sendClientDiagnostic("unhandled_promise_rejection",{reason:event.reason?.message||String(event.reason),stack:event.reason?.stack}));
window.fetch=async(input,init)=>{const url=typeof input==="string"?input:input.url;try{const response=await nativeFetch(input,init);if(!response.ok&&!url.includes("/api/diagnostics"))sendClientDiagnostic("http_request_failed",{url,method:init?.method||"GET",status:response.status,status_text:response.statusText},response.headers.get("X-Request-ID"));return response;}catch(error){if(!url.includes("/api/diagnostics"))sendClientDiagnostic("network_request_failed",{url,method:init?.method||"GET",message:error?.message||String(error)},init?.headers?.["X-Request-ID"]);throw error;}};
const examples={
"system.status":{},
"learning.observe":{task:"summarize a technical document",input_text:"Summarize the API contract",output_text:"Initial summary",provider:"local",model:"test-model"},
"learning.feedback":{experience_id:"PASTE_EXPERIENCE_ID",score:-1,correction:"Preserve explicit preconditions and failure modes.",notes:"Regression feedback"},
"learning.recall":{task:"summarize a technical document",limit:5},
"learning.context_assemble":{task:"summarize a technical document",context_budget:4096,allow_guidance_only:false},
"memory.remember":{content:"SQLite state survives a process restart.",memory_type:"semantic",importance:0.8,confidence:1},
"memory.recall":{query:"SQLite process restart",limit:5},
"knowledge.add_evidence":{source_uri:"https://example.invalid/spec",source_type:"manual-test",content:"The example states that the operation is transactional."},
"knowledge.add_claim":{statement:"The operation is transactional.",proposition_key:"operation transactional",polarity:true,evidence_ids:["PASTE_EVIDENCE_ID"]},
"knowledge.assess_claim":{claim_id:"PASTE_CLAIM_ID",status:"verified",assessed_by:"human-reviewer",rationale:"Reviewed the cited source directly."},
"confidence.record":{confidence:0.9,correct:true,assessed_by:"independent-reviewer",rationale:"Outcome checked against authoritative evidence.",scope:"provider/model/task"},
"confidence.calibrate":{confidence:0.9,scope:"provider/model/task"},
"confidence.decide":{confidence:0.9,evidence_verified:false,contradiction_free:false,scope:"provider/model/task"},
"rag.add_document":{text:"Selfmemo provides provider-neutral learning and evidence-aware retrieval.",chunk_size:800,overlap:120},
"rag.search":{query:"provider-neutral learning",limit:5},
"rag.search_semantic":{query:"provider-neutral learning",limit:5},
"rag.search_hybrid":{query:"provider-neutral learning",limit:5},
"rag.search_semantic_batch":{queries:["provider-neutral learning","durable memory"],limit:5},
"rag.search_hybrid_batch":{queries:["provider-neutral learning","durable memory"],limit:5},
"rag.configure_fastembed":{model_name:"sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",cache_dir:"~/.cache/fastembed"},
"rag.prepare_fastembed":{model_name:"sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",cache_dir:"~/.cache/fastembed"},
"rag.install_fastembed":{model_name:"sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",cache_dir:"~/.cache/fastembed"},
"vector.upsert":{space:{provider:"manual",model:"test-3d",version:"1",dimensions:3},records:[{document_id:"doc-1",chunk_id:"chunk-1",values:[0.1,0.2,0.3],text:"fixture vector"}]},
"vector.search":{space:{provider:"manual",model:"test-3d",version:"1",dimensions:3},query_vector:[0.1,0.2,0.3],limit:5},
"vector.list":{space:{provider:"manual",model:"test-3d",version:"1",dimensions:3}},
"vector.delete_document":{document_id:"doc-1",space:{provider:"manual",model:"test-3d",version:"1",dimensions:3}},
"backend.list":{},
"backend.resolve":{kind:"sql",backend_id:"sqlite-primary"},
"provider.list":{},
"provider.find":{capability:"document.process",modality:"document"},
"evaluation.retrieval":{name:"lexical-smoke",mode:"lexical",k:3,queries:[{id:"q1",query:"SQLite lexical retrieval",relevant_ids:["doc-1"]}]},
"evaluation.memory":{name:"memory-smoke",k:3,queries:[{id:"q1",query:"SQLite persistence",relevant_ids:["memory-1"]}]},
"media.pipeline_fixture":{uri:"fixture://local/sample.pdf",media_type:"application/pdf",document_processing:true,ocr:true,document_text:"Fixture document text",ocr_text:"Fixture OCR text",languages:["en"],page_numbers:[1]},
"runtime_manifest.create":{model_path:"/path/to/model.gguf",runtime_binary_path:"/path/to/llama-server",model_source_uri:"https://example.invalid/model",model_source_revision:"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",model_license:"Apache-2.0",runtime_name:"llama.cpp",runtime_version:"1.0",runtime_revision:"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"},
"runtime_manifest.verify":{manifest:{}},
"runtime_manifest.verify_files":{manifest:{},model_path:"/path/to/model.gguf",runtime_binary_path:"/path/to/llama-server"},
"rag.configure_fixture_embeddings":{version:"1",dimensions:32},
"rag.prepare_fixture_embeddings":{version:"2",dimensions:48},
"rag.migrate_embedding_space":{target_provider_key:"fixture-hash-v2",dry_run:true,batch_size:32},
"rag.compare_embedding_spaces":{target_provider_key:"fixture-hash-v2",k:5,queries:[{id:"q1",query:"SQLite persistence",relevant_ids:["doc-1"]}]},
"rag.cutover_embedding_space":{target_provider_key:"fixture-hash-v2"},
"rag.rollback_embedding_space":{previous_provider_key:"fixture-hash-v1"},
"test.catalog":{},
"test.run":{group:"console"},
"generation.llama_cpp":{base_url:"http://127.0.0.1:8080",model:"local-model",prompt:"Explain the difference between evidence integrity and truth.",temperature:0.2,max_tokens:256},
"generation.learning_augmented":{base_url:"http://127.0.0.1:8080",model:"local-model",task:"explain evidence integrity",prompt:"Explain evidence integrity.",allow_guidance_only:false,context_budget:4096,temperature:0.2,max_tokens:256}
};
function renderNav(){const nav=$("nav");nav.replaceChildren();for(const f of features){const b=document.createElement("button");b.type="button";b.textContent=f.label;b.className=selected===f.id?"active":"";if(selected===f.id)b.setAttribute("aria-current","page");b.onclick=()=>selectFeature(f.id);nav.append(b)}}
function selectFeature(id){selected=id;const f=features.find(x=>x.id===id);renderNav();$("heading").textContent=f.label;$("description").textContent=f.note||"Operations call the actual Selfmemo API. Inputs are validated by the underlying contracts.";const s=$("operation");s.replaceChildren();for(const op of f.operations){const o=document.createElement("option");o.value=op;o.textContent=op;s.append(o)}if(f.operations.length){s.disabled=false;loadExample()}else{s.disabled=true;$("args").value="{}";$("hint").textContent=f.note||"No direct operation is exposed in this console."} $("boundaries").textContent=f.note||"Available in this console."}
function loadExample(){const op=$("operation").value;$("args").value=JSON.stringify(examples[op]||{},null,2);$("hint").textContent=op.includes("delete")||op.includes("forget")||op.includes("retract")||op.includes("prune")?"Destructive: this changes the local test database. Verify the target ID before execution.":"Calls the actual Python implementation and persists changes to local SQLite."}
async function request(path,body){const requestId=crypto.randomUUID?crypto.randomUUID():String(Date.now())+"-"+Math.random().toString(16).slice(2);const headers={"X-Request-ID":requestId,...(body?{"Content-Type":"application/json"}:{})};const r=await fetch(path,{method:body?"POST":"GET",headers,body:body?JSON.stringify(body):undefined});const d=await r.json();if(!r.ok)throw d;return d}
async function refresh(){try{const d=await request("/api/status");$("connection").textContent="API connected";$("status").textContent=JSON.stringify(d,null,2);$("embeddingStatus").textContent=d.semantic_retrieval==="configured"?"Active":"Not configured"}catch(e){$("connection").textContent="API unavailable";$("status").textContent=JSON.stringify(e,null,2)}}
async function refreshDiagnostics(){try{const d=await request("/api/diagnostics");$("diagnostics").textContent=JSON.stringify(d,null,2)}catch(e){$("diagnostics").textContent=JSON.stringify(e,null,2)}}

let chatMessages=[];
function appendChatMessage(role,content,label){
  const host=$("chatMessages");
  if(chatMessages.length===0)host.replaceChildren();
  const item=document.createElement("div");
  item.style.cssText="margin:8px 0;padding:9px 11px;border-radius:6px;background:"+(role==="user"?"#edf3f8":"#f4f5f6");
  const heading=document.createElement("strong");heading.textContent=label||(role==="user"?"You":role==="assistant"?"Model":"Selfmemo");
  const body=document.createElement("div");body.style.cssText="white-space:pre-wrap;overflow-wrap:anywhere;margin-top:4px";body.textContent=content;
  item.append(heading,body);host.append(item);host.scrollTop=host.scrollHeight;
}
function chatArgs(){
  const base_url=$("chatBaseUrl").value.trim();
  const model=$("chatModel").value.trim();
  if(!base_url||!model)throw new Error("API Base URL and Model ID are required.");
  const temperature=Number($("chatTemperature").value),max_tokens=Number($("chatMaxTokens").value);
  if(!Number.isFinite(temperature)||temperature<0||temperature>2||!Number.isInteger(max_tokens)||max_tokens<1)throw new Error("Temperature must be 0–2 and Max Tokens must be a positive integer.");
  const config={base_url,model,api_key:$("chatApiKey").value,system_prompt:$("chatSystem").value||null,temperature,max_tokens};
  if($("chatAugmented").checked){
    const memory_limit=Number($("chatMemoryLimit").value),rag_limit=Number($("chatRagLimit").value),context_budget=Number($("chatContextBudget").value);
    if(!Number.isInteger(memory_limit)||memory_limit<0||memory_limit>10||!Number.isInteger(rag_limit)||rag_limit<0||rag_limit>10||!Number.isInteger(context_budget)||context_budget<1||context_budget>32768)throw new Error("Memory/RAG limits must be 0–10 and context budget must be 1–32768 tokens.");
    Object.assign(config,{retrieval_mode:$("chatRetrievalMode").value,memory_limit,rag_limit,context_budget,allow_guidance_only:$("chatAllowGuidanceOnly").checked});
  }
  return config;
}
$("chatAugmented").addEventListener("change",()=>{$("chatAugmentedOptions").hidden=!$("chatAugmented").checked;});
async function testChatConnection(){
  let config;try{config=chatArgs()}catch(error){$("chatProbeResult").textContent=error.message;return}
  const button=$("testChatConnection");button.disabled=true;$("chatProbeResult").textContent="Checking endpoint…";
  try{
    const result=await request("/api/action",{operation:"generation.models",args:{base_url:config.base_url,api_key:config.api_key,model:config.model}});
    const models=result.result?.models;
    if(!Array.isArray(models)||!models.length)throw new Error("Server did not return any model IDs.");
    const selected=models.includes(config.model);
    $("chatProbeResult").textContent="Connected · "+models.join(", ")+(selected?" · selected model found":" · entered model ID not listed");
    $("chatConnection").textContent="Connected";
  }catch(error){
    $("chatProbeResult").textContent=error.message||"Connection test failed.";
    $("chatConnection").textContent="Connection failed";
    sendClientDiagnostic("chat_connection_test_failed",{message:error.message||String(error)});
    await refreshDiagnostics();
  }finally{button.disabled=false}
}
$("testChatConnection").onclick=testChatConnection;
async function sendChatMessage(){
  const input=$("chatInput"),content=input.value.trim();
  if(!content)return;
  let config;try{config=chatArgs()}catch(error){$("chatMeta").textContent=error.message;return}
  const pendingMessages=chatMessages.concat([{role:"user",content}]).slice(-40);
  appendChatMessage("user",content);input.value="";
  const button=$("sendChat");button.disabled=true;$("chatConnection").textContent="Connecting…";
  $("chatMeta").textContent="Waiting for model response…";
  try{
    const augmented=$("chatAugmented").checked;
    const result=await request("/api/action",{operation:augmented?"generation.chat_augmented":"generation.chat",args:{...config,messages:pendingMessages}});
    const envelope=result.result;
    if(augmented&&envelope?.abstained){
      chatMessages=pendingMessages;
      const reasons=Array.isArray(envelope.abstention_reasons)?envelope.abstention_reasons:[];
      appendChatMessage("system","No model response was generated because the evidence gate required abstention."+(reasons.length?"\nReasons: "+reasons.join("; "):""),"Selfmemo · abstained");
      $("chatConnection").textContent="Evidence gate · abstained";
      $("chatMeta").textContent="No provider inference was performed. Add admissible evidence or revise the request.";
      return;
    }
    const response=augmented?envelope?.response:envelope;
    if(!response||typeof response.text!=="string")throw new Error("Provider returned an invalid chat response.");
    chatMessages=pendingMessages.concat([{role:"assistant",content:response.text}]).slice(-40);
    appendChatMessage("assistant",response.text);
    $("chatConnection").textContent="Connected";
    if(augmented){
      const packet=envelope.context_packet||{};
      const verified=Array.isArray(packet.claims)?packet.claims.length:0;
      const guidance=Array.isArray(packet.rules)?packet.rules.length:0;
      $("chatMeta").textContent=(response.model||config.model)+" · augmented · "+verified+" verified knowledge claim(s), "+guidance+" learned guidance rule(s). Memory/RAG results remain unverified.";
    }else{
      $("chatMeta").textContent=(response.model||config.model)+" · "+(response.usage?.total_tokens??"token usage unavailable")+" tokens";
    }
  }catch(error){
    $("chatConnection").textContent="Connection failed";
    $("chatMeta").textContent=error.message||error.error||"Model request failed.";
    sendClientDiagnostic("chat_generation_failed",{message:error.message||String(error)});
    await refreshDiagnostics();
  }finally{button.disabled=false}
}
$("sendChat").onclick=sendChatMessage;
$("promptGreeting").onclick=()=>{$("chatAugmented").checked=false;$("chatAugmented").dispatchEvent(new Event("change"));$("chatAllowGuidanceOnly").checked=false;$("chatInput").value="Selam!";};
$("promptFactual").onclick=()=>{$("chatAugmented").checked=true;$("chatAugmented").dispatchEvent(new Event("change"));$("chatAllowGuidanceOnly").checked=false;$("chatInput").value="Türkiye’nin en büyük beş şehrini nüfuslarına göre sıralayıp kaynaklarını belirt.";};
$("promptLearning").onclick=()=>{$("chatAugmented").checked=true;$("chatAugmented").dispatchEvent(new Event("change"));$("chatAllowGuidanceOnly").checked=true;$("chatInput").value="Daha önce kaydettiğim öğrenme düzeltmelerini kullanarak parser testleri için kontrol listesi hazırla.";};
$("loadCachedEmbedding").onclick=async()=>{
  const button=$("loadCachedEmbedding");button.disabled=true;$("embeddingInstallResult").textContent="Loading model from local cache…";
  try{const result=await request("/api/action",{operation:"rag.configure_fastembed",args:{model_name:$("embeddingModel").value,cache_dir:$("embeddingCache").value.trim()||"~/.cache/fastembed"}});$("embeddingStatus").textContent="Active";$("embeddingInstallResult").textContent=JSON.stringify(result.result,null,2);await refresh();}
  catch(error){$("embeddingStatus").textContent="Load failed";$("embeddingInstallResult").textContent=JSON.stringify(error,null,2);}
  finally{button.disabled=false}
};
$("installEmbedding").onclick=async()=>{
  const button=$("installEmbedding");button.disabled=true;$("embeddingStatus").textContent="Installing…";$("embeddingInstallResult").textContent="Downloading model files; this can take several minutes…";
  try{
    const result=await request("/api/action",{operation:"rag.install_fastembed",args:{model_name:$("embeddingModel").value,cache_dir:$("embeddingCache").value.trim()||"~/.cache/fastembed"}});
    $("embeddingStatus").textContent="Active";$("embeddingInstallResult").textContent=JSON.stringify(result.result,null,2);await refresh();
  }catch(error){$("embeddingStatus").textContent="Install failed";$("embeddingInstallResult").textContent=JSON.stringify(error,null,2);sendClientDiagnostic("embedding_install_failed",{message:error.message||String(error)});await refreshDiagnostics();}
  finally{button.disabled=false}
};

async function refreshRagDocuments(){
 try{
  const data=await request("/api/rag/documents"),host=$("ragDocumentList");host.replaceChildren();
  if(!data.documents.length){host.textContent="No documents indexed yet.";return}
  for(const doc of data.documents){
   const row=document.createElement("div");row.style.cssText="display:flex;gap:10px;align-items:center;justify-content:space-between;border-top:1px solid #e2e7ec;padding:9px 0";
   const details=document.createElement("div");details.style.minWidth="0";
   const name=document.createElement("strong");name.textContent=doc.metadata?.source_name||doc.id;details.append(name);
   const meta=document.createElement("div");meta.textContent=doc.character_count+" chars · "+doc.chunk_count+" chunks · "+(doc.metadata?.extraction_method||"text");details.append(meta);
   if(doc.metadata?.ocr_pages?.length){const ocr=document.createElement("div");ocr.textContent="OCR pages: "+doc.metadata.ocr_pages.join(", ");details.append(ocr)}
   const remove=document.createElement("button");remove.type="button";remove.textContent="Delete";remove.onclick=async()=>{if(!confirm("Delete this document and its indexed vectors?"))return;try{await request("/api/action",{operation:"rag.delete_document",args:{document_id:doc.id}});await refreshRagDocuments();$("ragWorkspaceResult").textContent="Document deleted: "+doc.id}catch(e){$("ragWorkspaceResult").textContent=JSON.stringify(e,null,2)}};
   row.append(details,remove);host.append(row);
  }
 }catch(error){$("ragDocumentList").textContent=error.message||String(error)}
}
$("ragAddText").onclick=async()=>{
 const button=$("ragAddText");button.disabled=true;
 try{const result=await request("/api/rag/text",{title:$("ragTextTitle").value,text:$("ragTextContent").value});$("ragWorkspaceResult").textContent=JSON.stringify(result.result,null,2);$("ragTextContent").value="";await refreshRagDocuments()}
 catch(error){$("ragWorkspaceResult").textContent=JSON.stringify(error,null,2)}
 finally{button.disabled=false}
};
$("ragUploadFile").onclick=async()=>{
 const files=Array.from($("ragFileInput").files);if(!files.length){$("ragWorkspaceResult").textContent="Choose one or more files first.";return}
 if(files.length>10){$("ragWorkspaceResult").textContent="Upload at most 10 files per batch.";return}
 const button=$("ragUploadFile");button.disabled=true;const results=[];
 try{
  for(const file of files){
   $("ragWorkspaceResult").textContent="Extracting and indexing "+file.name+"…";
   const form=new FormData();form.append("file",file,file.name);form.append("ocr_enabled",String($("ragOcrEnabled").checked));form.append("ocr_languages",$("ragOcrLanguages").value);
   const response=await fetch("/api/rag/upload",{method:"POST",body:form}),data=await response.json();if(!response.ok)throw {filename:file.name,...data};
   results.push({filename:file.name,result:data.result});
  }
  $("ragWorkspaceResult").textContent=JSON.stringify(results,null,2);$("ragFileInput").value="";await refreshRagDocuments();
 }catch(error){$("ragWorkspaceResult").textContent=JSON.stringify(error,null,2);await refreshRagDocuments()}
 finally{button.disabled=false}
};
$("ragSeedDemo").onclick=async()=>{
 const button=$("ragSeedDemo");if(!confirm("Create a persistent sample corpus and download the default multilingual embedding model if it is not cached?"))return;
 button.disabled=true;$("ragWorkspaceResult").textContent="Preparing model and building the sample vector database…";
 try{const result=await request("/api/rag/seed",{});$("ragWorkspaceResult").textContent=JSON.stringify(result.result,null,2);$("embeddingStatus").textContent="Active";await refresh();await refreshRagDocuments()}
 catch(error){$("ragWorkspaceResult").textContent=JSON.stringify(error,null,2)}
 finally{button.disabled=false}
};
$("ragSearch").onclick=async()=>{
 const query=$("ragSearchQuery").value.trim();if(!query){$("ragWorkspaceResult").textContent="Enter a search query.";return}
 const mode=$("ragSearchMode").value,operation=mode==="semantic"?"rag.search_semantic":mode==="hybrid"?"rag.search_hybrid":"rag.search";
 try{const result=await request("/api/action",{operation,args:{query,limit:10}});$("ragWorkspaceResult").textContent=JSON.stringify(result.result,null,2)}
 catch(error){$("ragWorkspaceResult").textContent=JSON.stringify(error,null,2)}
};
$("clearChat").onclick=()=>{chatMessages=[];$("chatMessages").replaceChildren();$("chatMessages").textContent="Conversation cleared."; $("chatConnection").textContent="Not connected";$("chatMeta").textContent="Conversation is held in memory only."};
$("chatInput").addEventListener("keydown",event=>{if(event.key==="Enter"&&(event.ctrlKey||event.metaKey)){event.preventDefault();sendChatMessage()}});
async function loadE2EPlayground(){
  const catalog=await request("/api/e2e/catalog");
  const host=$("e2eScenarios");host.replaceChildren();
  for(const scenario of catalog.scenarios){
    const card=document.createElement("div");
    card.style.cssText="border:1px solid #d9e0e8;border-radius:8px;padding:12px;min-width:260px;flex:1 1 320px;margin:5px";
    const title=document.createElement("strong");title.textContent=scenario.label;card.append(title);
    const description=document.createElement("p");description.className="meta";description.textContent=scenario.description;card.append(description);
    if(scenario.prompt){const prompt=document.createElement("p");prompt.className="meta";prompt.textContent="Test prompt: "+scenario.prompt;card.append(prompt)}
    if(scenario.sample_content){const content=document.createElement("details");const summary=document.createElement("summary");summary.textContent="Show sample test content";const sample=document.createElement("pre");sample.textContent=scenario.sample_content;content.append(summary,sample);card.append(content)}
    const button=document.createElement("button");button.className="run";button.dataset.requiresModel=String(Boolean(scenario.requires_model));button.textContent=(scenario.requires_model?"Run real-model test: ":"Run: ")+scenario.label;button.title=scenario.description;
    button.onclick=()=>runE2EScenario(scenario.id,button);card.append(button);host.append(card);
  }
}
async function runE2EScenario(name,button){
  button.disabled=true;
  $("e2eResult").textContent="Running "+name+"…";
  try{
    const result=await request("/api/e2e/run",{scenario:name});
    $("e2eResult").textContent=JSON.stringify(result,null,2);
  }catch(error){
    $("e2eResult").textContent=JSON.stringify(error,null,2);
  }finally{button.disabled=false;await refreshDiagnostics();}
}

$("refreshDiagnostics").onclick=refreshDiagnostics;
$("copyDiagnostics").onclick=async()=>{const d=await request("/api/diagnostics");await navigator.clipboard.writeText(JSON.stringify(d,null,2));$("diagnostics").textContent=JSON.stringify(d,null,2)};
$("downloadDiagnostics").onclick=async()=>{const d=await request("/api/diagnostics");const blob=new Blob([JSON.stringify(d,null,2)],{type:"application/json"});const url=URL.createObjectURL(blob);const a=document.createElement("a");a.href=url;a.download="selfmemo-diagnostics.json";a.click();URL.revokeObjectURL(url);$("diagnostics").textContent=JSON.stringify(d,null,2)};
$("clearDiagnostics").onclick=async()=>{await request("/api/diagnostics/clear",{});$("diagnostics").textContent="Diagnostics cleared.";};
$("operation").onchange=loadExample;$("refresh").onclick=refresh;
$("execute").onclick=async()=>{let args;try{args=JSON.parse($("args").value)}catch(e){$("result").textContent=String(e);sendClientDiagnostic("invalid_operation_json",{message:e.message});return}const op=$("operation").value;const destructive=["memory.forget","memory.prune_expired","rag.delete_document","vector.delete_document","learning.retract_rule","learning.resolve_rule_conflict","rag.cutover_embedding_space","rag.rollback_embedding_space"].includes(op)||(op==="rag.audit_vector_consistency"&&args.repair===true)||(op==="rag.migrate_embedding_space"&&args.dry_run===false);if(destructive&&!window.confirm("This operation mutates or deletes local test data. Continue?"))return;const b=$("execute");b.disabled=true;try{const out=await request("/api/action",{operation:op,args});$("result").textContent=JSON.stringify(out,null,2)}catch(e){$("result").textContent=JSON.stringify(e,null,2)}finally{b.disabled=false;await refreshDiagnostics()}};
(async()=>{try{features=await request("/api/features");selected=features[0].id;renderNav();selectFeature(selected);await refresh();await refreshDiagnostics();await loadE2EPlayground();await refreshRagDocuments()}catch(e){$("status").textContent=JSON.stringify(e,null,2)}})();
</script></body></html>"""


class _Server(HTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], state: ConsoleState) -> None:
        self.state = state
        self.address_family = socket.AF_INET6 if ":" in address[0] else socket.AF_INET
        super().__init__(address, _Handler)


class _Handler(BaseHTTPRequestHandler):
    server: _Server
    protocol_version = "HTTP/1.1"

    def log_message(self, _format: str, *args: Any) -> None:
        return

    def _send(self, status: int, payload: Any, content_type: str = "application/json; charset=utf-8", request_id: str | None = None) -> None:
        raw = payload.encode("utf-8") if isinstance(payload, str) else json.dumps(
            _jsonable(payload), ensure_ascii=False, allow_nan=False
        ).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.close_connection = True
        if request_id:
            self.send_header("X-Request-ID", request_id)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(raw)

    def _local_request(self) -> bool:
        try:
            if not ipaddress.ip_address(self.client_address[0]).is_loopback:
                return False
        except ValueError:
            return False
        host = self.headers.get("Host", "")
        try:
            parsed = urlsplit("//" + host)
            hostname = parsed.hostname or ""
            host_port = parsed.port
            if host_port is not None and host_port != self.server.server_port:
                return False
            if hostname.casefold() == "localhost":
                return True
            return ipaddress.ip_address(hostname).is_loopback
        except ValueError:
            return False

    def _same_origin(self) -> bool:
        origin = self.headers.get("Origin")
        if not origin:
            return True
        try:
            parsed = urlsplit(origin)
            origin_host = parsed.hostname or ""
            request_host = urlsplit("//" + self.headers.get("Host", "")).hostname or ""
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
            local = origin_host.casefold() == "localhost" or ipaddress.ip_address(origin_host).is_loopback
            return (
                local and origin_host.casefold() == request_host.casefold()
                and port == self.server.server_port and parsed.scheme == "http"
            )
        except ValueError:
            return False

    def do_GET(self) -> None:
        if not self._local_request():
            self._send(403, {"error": "loopback access only"})
            return
        if self.path == "/":
            self._send(200, _HTML, "text/html; charset=utf-8")
        elif self.path == "/api/status":
            self._send(200, self.server.state.status())
        elif self.path == "/favicon.ico":
            self._send(204, "", "image/x-icon")
        elif self.path == "/api/features":
            features = [dict(feature) for feature in _FEATURES]
            if self.server.state.test_root is None:
                for feature in features:
                    if feature["id"] == "test_center":
                        feature["status"] = "unavailable"
            self._send(200, features)
        elif self.path == "/api/diagnostics":
            self._send(200, self.server.state.diagnostics())
        elif self.path == "/api/rag/documents":
            self._send(200, {"documents": self.server.state.list_rag_documents()})
        elif self.path == "/api/e2e/catalog":
            self._send(200, {
                "execution": "browser_http_real_core_api_isolated_sqlite",
                "scenarios": list(_E2E_SCENARIOS),
                "excluded": [
                    "external model inference", "semantic embedding download (available only through explicit operator action)",
                    "physical hardware validation", "independent human factuality review",
                    "benchmarks and stress tests",
                ],
            })
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self) -> None:
        if not self._local_request() or not self._same_origin():
            self._send(403, {"error": "loopback same-origin access only"})
            return
        if self.path == "/api/diagnostics/clear":
            self.server.state.clear_diagnostics()
            self._send(200, {"ok": True, "cleared": True})
            return
        if self.path == "/api/rag/upload":
            if self.headers.get_content_type() != "multipart/form-data":
                self._send(415, {"error": "multipart/form-data required"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send(400, {"error": "invalid content length"})
                return
            if length <= 0 or length > _MAX_UPLOAD_BODY:
                self._send(413, {"error": "upload exceeds the 25 MiB limit"})
                return
            request_id = self.headers.get("X-Request-ID") or str(uuid4())
            try:
                raw = self.rfile.read(length)
                mime_header = ("Content-Type: " + self.headers.get("Content-Type", "") + "\r\nMIME-Version: 1.0\r\n\r\n").encode("ascii")
                message = BytesParser(policy=email_policy).parsebytes(mime_header + raw)
                parts = [part for part in message.iter_parts() if part.get_content_disposition() == "form-data"]
                files = [part for part in parts if part.get_filename()]
                if len(files) != 1:
                    raise ValueError("exactly one file must be uploaded per request")
                file_part = files[0]
                filename = file_part.get_filename()
                file_bytes = file_part.get_payload(decode=True) or b""
                fields = {part.get_param("name", header="content-disposition"): part.get_content() for part in parts if not part.get_filename()}
                result = self.server.state.add_rag_file(
                    filename, file_bytes,
                    ocr_enabled=fields.get("ocr_enabled", "true").casefold() != "false",
                    ocr_languages=fields.get("ocr_languages", "tur+eng"),
                )
                self.server.state.record_diagnostic(
                    layer="api", event="rag_file_ingested", request_id=request_id,
                    details={"filename": filename, "document_id": result["report"].document_id},
                )
                self._send(200, {"ok": True, "result": _jsonable(result)}, request_id=request_id)
            except Exception as exc:
                self.server.state.record_diagnostic(
                    layer="python", event="rag_file_ingest_failed", request_id=request_id,
                    details={"error": type(exc).__name__, "message": exc},
                )
                self._send(400, {"ok": False, "error": type(exc).__name__,
                                 "message": ConsoleState._redact_diagnostic_text(exc)}, request_id=request_id)
            return
        if self.path not in {"/api/action", "/api/diagnostics/client", "/api/e2e/run", "/api/rag/text", "/api/rag/seed"}:
            self._send(404, {"error": "not found"})
            return
        if self.headers.get_content_type() != "application/json":
            self._send(415, {"error": "application/json required"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send(400, {"error": "invalid content length"})
            return
        if length <= 0 or length > _MAX_BODY:
            self._send(413, {"error": f"request body must be between 1 and {_MAX_BODY} bytes"})
            return
        request_id = self.headers.get("X-Request-ID") or str(uuid4())
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(payload, dict):
                raise TypeError("JSON body must be an object")
            if self.path == "/api/rag/text":
                result = self.server.state.add_rag_text(payload.get("title", ""), payload.get("text", ""))
                self._send(200, {"ok": True, "result": _jsonable(result)}, request_id=request_id)
                return
            if self.path == "/api/rag/seed":
                result = self.server.state.seed_sample_vector_database()
                self._send(200, {"ok": True, "result": _jsonable(result)}, request_id=request_id)
                return
            if self.path == "/api/e2e/run":
                scenario = payload.get("scenario")
                if not isinstance(scenario, str):
                    raise TypeError("scenario must be a string")
                result = _run_e2e_scenario(
                    scenario, embedding_provider=self.server.state.embedding_provider,
                )
                self.server.state.record_diagnostic(
                    layer="e2e", event="scenario_" + result.get("status", "unknown"),
                    request_id=request_id,
                    details={
                        "scenario": scenario,
                        "duration_ms": result.get("duration_ms"),
                    },
                )
                self._send(
                    200 if result.get("status") == "passed" else 422,
                    result,
                    request_id=request_id,
                )
                return
            if self.path == "/api/diagnostics/client":
                event = payload.get("event")
                details = payload.get("details", {})
                if not isinstance(event, str) or not isinstance(details, dict):
                    raise TypeError("diagnostic event and details must be strings/objects")
                entry = self.server.state.record_diagnostic(
                    layer="browser", event=event, request_id=payload.get("request_id") or request_id,
                    details=details,
                )
                self._send(200, {"ok": True, "entry": entry}, request_id=request_id)
                return
            operation = payload.get("operation")
            args = payload.get("args", {})
            started = __import__("time").monotonic()
            try:
                result = self.server.state.dispatch(operation, args)
            except Exception as exc:
                self.server.state.record_diagnostic(
                    layer="python", event="operation_failed", request_id=request_id,
                    details={
                        "operation": operation, "error": type(exc).__name__,
                        "message": exc, "traceback": traceback.format_exc(limit=12),
                    },
                )
                raise
            self.server.state.record_diagnostic(
                layer="api", event="operation_succeeded", request_id=request_id,
                details={
                    "operation": operation,
                    "duration_ms": round((__import__("time").monotonic() - started) * 1000, 2),
                },
            )
            self._send(200, {"ok": True, "request_id": request_id, "result": _jsonable(result)}, request_id=request_id)
        except Exception as exc:
            if self.path == "/api/action":
                self._send(400, {
                    "ok": False, "request_id": request_id,
                    "error": type(exc).__name__,
                    "message": ConsoleState._redact_diagnostic_text(exc),
                    "traceback": ConsoleState._redact_diagnostic_text(traceback.format_exc(limit=12)),
                }, request_id=request_id)
            else:
                self._send(400, {
                    "ok": False, "request_id": request_id,
                    "error": type(exc).__name__,
                    "message": ConsoleState._redact_diagnostic_text(exc),
                })


def _loopback_host(value: str) -> str:
    host = value.strip().strip("[]")
    try:
        if ipaddress.ip_address(host).is_loopback:
            return host
    except ValueError:
        if host.casefold() == "localhost":
            return "127.0.0.1"
    raise argparse.ArgumentTypeError("host must be localhost or a loopback IP address")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Start the local-only Selfmemo test console.")
    parser.add_argument("--data-dir", default="./.selfmemo-console", help="SQLite test data directory")
    parser.add_argument("--test-root", default="./tests", help="Allowlisted unittest directory for the Test Center")
    parser.add_argument("--host", type=_loopback_host, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    options = parser.parse_args(argv)
    if not 0 < options.port < 65536:
        parser.error("--port must be between 1 and 65535")
    state = ConsoleState(options.data_dir, options.test_root)
    server = _Server((options.host, options.port), state)
    try:
        display_host = f"[{options.host}]" if ":" in options.host else options.host
        print(f"Selfmemo test console: http://{display_host}:{options.port}")
        print(f"SQLite data directory: {state.data_dir}")
        print(f"Test Center: {state.test_root if state.test_root is not None else 'unavailable'}")
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        state.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
