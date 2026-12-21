from __future__ import annotations

from pathlib import Path

import pytest

from selfmemo.web_console import ConsoleState, _loopback_host


def test_learning_and_feedback_persist_across_console_restart(tmp_path: Path) -> None:
    state = ConsoleState(tmp_path)
    experience = state.dispatch("learning.observe", {
        "task": "write robust tests", "input_text": "parser", "output_text": "happy path only",
    })
    feedback = state.dispatch("learning.feedback", {
        "experience_id": experience.id, "score": -1.0,
        "correction": "Cover malformed input and boundary conditions.",
    })
    assert feedback.experience_id == experience.id
    state.close()

    reopened = ConsoleState(tmp_path)
    rules = reopened.dispatch("learning.recall", {"task": "write robust tests"})
    assert len(rules) == 1
    assert rules[0].guidance == "Cover malformed input and boundary conditions."
    reopened.close()


def test_evidence_claim_assessment_and_integrity_are_exposed(tmp_path: Path) -> None:
    state = ConsoleState(tmp_path)
    evidence = state.dispatch("knowledge.add_evidence", {
        "source_uri": "https://example.invalid/spec",
        "source_type": "manual", "content": "The protocol uses signed requests.",
    })
    claim = state.dispatch("knowledge.add_claim", {
        "statement": "The protocol uses signed requests.",
        "proposition_key": "protocol signed requests",
        "polarity": True, "evidence_ids": [evidence.id],
    })
    assert state.dispatch("knowledge.verify_claim", {"claim_id": claim.id}).status == "unverified"
    state.dispatch("knowledge.assess_claim", {
        "claim_id": claim.id, "status": "verified",
        "assessed_by": "reviewer", "rationale": "Directly checked the cited text.",
    })
    assert state.dispatch("knowledge.verify_claim", {"claim_id": claim.id}).status == "evidence_intact_not_truth"
    state.close()


def test_memory_and_lexical_rag_are_real_persistent_operations(tmp_path: Path) -> None:
    state = ConsoleState(tmp_path)
    memory = state.dispatch("memory.remember", {
        "content": "The local database persists after restart.", "memory_type": "semantic",
    })
    assert state.dispatch("memory.get", {"memory_id": memory.id}).content == memory.content
    ingest = state.dispatch("rag.add_document", {
        "text": "SQLite FTS provides local lexical document retrieval.",
    })
    results = state.dispatch("rag.search", {"query": "SQLite lexical retrieval"})
    assert ingest.chunk_count >= 1
    assert results and results[0].document_id == ingest.document_id
    state.close()


def test_confidence_requires_explicit_boolean_outcome(tmp_path: Path) -> None:
    state = ConsoleState(tmp_path)
    with pytest.raises(TypeError, match="correct must be bool"):
        state.dispatch("confidence.record", {
            "confidence": 0.9, "correct": "yes",
            "assessed_by": "reviewer", "rationale": "test",
        })
    decision = state.dispatch("confidence.decide", {
        "confidence": 0.9, "evidence_verified": False,
        "contradiction_free": True,
    })
    assert decision.allowed is False
    assert decision.reason == "evidence_not_verified"
    state.close()


def test_console_operation_allowlist_and_loopback_host_validation(tmp_path: Path) -> None:
    state = ConsoleState(tmp_path)
    with pytest.raises(KeyError, match="unsupported console operation"):
        state.dispatch("os.system", {"command": "anything"})
    assert _loopback_host("127.0.0.1") == "127.0.0.1"
    assert _loopback_host("localhost") == "127.0.0.1"
    with pytest.raises(Exception):
        _loopback_host("0.0.0.0")
    with pytest.raises(Exception):
        _loopback_host("192.168.1.10")
    state.close()


def test_feature_catalog_marks_external_prerequisites_without_faking_them(tmp_path: Path) -> None:
    from selfmemo.web_console import _FEATURES

    state = ConsoleState(tmp_path)
    status = state.status()
    assert status["generation"] == "not_configured"
    assert next(item for item in _FEATURES if item["id"] == "generation")["status"] == "adapter_required"
    assert next(item for item in _FEATURES if item["id"] == "review")["status"] == "owner_controlled"
    state.close()


def test_learning_augmented_generation_abstains_before_network_call(tmp_path: Path) -> None:
    state = ConsoleState(tmp_path)
    result = state.dispatch("generation.learning_augmented", {
        "base_url": "http://127.0.0.1:65534",
        "task": "answer a factual question",
        "prompt": "What is the unsupported fact?",
        "allow_guidance_only": False,
    })
    assert result.abstained is True
    assert result.response is None
    assert "no_admissible_verified_claims" in result.abstention_reasons
    state.close()


def test_generation_endpoint_rejects_hostnames_and_non_loopback_urls(tmp_path: Path) -> None:
    state = ConsoleState(tmp_path)
    with pytest.raises(ValueError, match="loopback IP URL"):
        state.dispatch("generation.llama_cpp", {
            "base_url": "http://localhost:8080",
            "prompt": "No request should be sent.",
        })
    with pytest.raises(ValueError, match="loopback IP URL"):
        state.dispatch("generation.llama_cpp", {
            "base_url": "http://192.0.2.10:8080",
            "prompt": "No request should be sent.",
        })
    state.close()
