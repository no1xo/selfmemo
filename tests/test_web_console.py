from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from selfmemo.web_console import ConsoleState, _FEATURES, _loopback_host


class WebConsoleTests(unittest.TestCase):
    def test_learning_and_feedback_persist_across_console_restart(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            state = ConsoleState(Path(directory))
            experience = state.dispatch("learning.observe", {
                "task": "write robust tests", "input_text": "parser",
                "output_text": "happy path only",
            })
            feedback = state.dispatch("learning.feedback", {
                "experience_id": experience.id, "score": -1.0,
                "correction": "Cover malformed input and boundary conditions.",
            })
            self.assertEqual(feedback.experience_id, experience.id)
            state.close()

            reopened = ConsoleState(Path(directory))
            try:
                rules = reopened.dispatch(
                    "learning.recall", {"task": "write robust tests"}
                )
                self.assertEqual(len(rules), 1)
                self.assertEqual(
                    rules[0].guidance,
                    "Cover malformed input and boundary conditions.",
                )
            finally:
                reopened.close()

    def test_context_assembly_exposes_explicit_guidance_only_opt_in(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            state = ConsoleState(Path(directory))
            try:
                experience = state.dispatch("learning.observe", {
                    "task": "write robust tests", "input_text": "parser",
                    "output_text": "happy path only",
                })
                state.dispatch("learning.feedback", {
                    "experience_id": experience.id, "score": -1.0,
                    "correction": "Include malformed-input and boundary cases.",
                })
                packet = state.dispatch("learning.context_assemble", {
                    "task": "write robust tests",
                    "allow_guidance_only": True,
                })
                self.assertFalse(packet.abstention_required)
                self.assertEqual(len(packet.rules), 1)
                self.assertEqual(packet.claims, ())
            finally:
                state.close()

    def test_evidence_claim_assessment_and_integrity_are_exposed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            state = ConsoleState(Path(directory))
            try:
                evidence = state.dispatch("knowledge.add_evidence", {
                    "source_uri": "https://example.invalid/spec",
                    "source_type": "manual",
                    "content": "The protocol uses signed requests.",
                })
                claim = state.dispatch("knowledge.add_claim", {
                    "statement": "The protocol uses signed requests.",
                    "proposition_key": "protocol signed requests",
                    "polarity": True, "evidence_ids": [evidence.id],
                })
                self.assertEqual(
                    state.dispatch("knowledge.verify_claim", {
                        "claim_id": claim.id,
                    }).status,
                    "unverified",
                )
                state.dispatch("knowledge.assess_claim", {
                    "claim_id": claim.id, "status": "verified",
                    "assessed_by": "reviewer",
                    "rationale": "Directly checked the cited text.",
                })
                self.assertEqual(
                    state.dispatch("knowledge.verify_claim", {
                        "claim_id": claim.id,
                    }).status,
                    "evidence_intact_not_truth",
                )
            finally:
                state.close()

    def test_memory_and_lexical_rag_are_real_operations(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            state = ConsoleState(Path(directory))
            try:
                memory = state.dispatch("memory.remember", {
                    "content": "The local database persists after restart.",
                    "memory_type": "semantic",
                })
                self.assertEqual(
                    state.dispatch("memory.get", {"memory_id": memory.id}).content,
                    memory.content,
                )
                ingest = state.dispatch("rag.add_document", {
                    "text": "SQLite FTS provides local lexical document retrieval.",
                })
                results = state.dispatch("rag.search", {
                    "query": "SQLite lexical retrieval",
                })
                self.assertGreaterEqual(ingest.chunk_count, 1)
                self.assertTrue(results)
                self.assertEqual(results[0].document_id, ingest.document_id)
            finally:
                state.close()

    def test_confidence_requires_explicit_boolean_outcome(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            state = ConsoleState(Path(directory))
            try:
                with self.assertRaisesRegex(TypeError, "correct must be bool"):
                    state.dispatch("confidence.record", {
                        "confidence": 0.9, "correct": "yes",
                        "assessed_by": "reviewer", "rationale": "test",
                    })
                decision = state.dispatch("confidence.decide", {
                    "confidence": 0.9, "evidence_verified": False,
                    "contradiction_free": True,
                })
                self.assertFalse(decision.allowed)
                self.assertEqual(decision.reason, "evidence_not_verified")
            finally:
                state.close()

    def test_operation_allowlist_and_loopback_bind_validation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            state = ConsoleState(Path(directory))
            try:
                with self.assertRaisesRegex(KeyError, "unsupported console operation"):
                    state.dispatch("os.system", {"command": "anything"})
                self.assertEqual(_loopback_host("127.0.0.1"), "127.0.0.1")
                self.assertEqual(_loopback_host("localhost"), "127.0.0.1")
                with self.assertRaises(Exception):
                    _loopback_host("0.0.0.0")
                with self.assertRaises(Exception):
                    _loopback_host("192.168.1.10")
            finally:
                state.close()

    def test_feature_catalog_does_not_fake_external_prerequisites(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            state = ConsoleState(Path(directory))
            try:
                status = state.status()
                self.assertEqual(status["generation"], "not_configured")
                self.assertEqual(
                    next(item for item in _FEATURES if item["id"] == "generation")["status"],
                    "adapter_required",
                )
                self.assertEqual(
                    next(item for item in _FEATURES if item["id"] == "review")["status"],
                    "owner_controlled",
                )
            finally:
                state.close()

    def test_learning_augmented_generation_abstains_before_network_call(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            state = ConsoleState(Path(directory))
            try:
                result = state.dispatch("generation.learning_augmented", {
                    "base_url": "http://127.0.0.1:65534",
                    "task": "answer a factual question",
                    "prompt": "What is the unsupported fact?",
                    "allow_guidance_only": False,
                })
                self.assertTrue(result.abstained)
                self.assertIsNone(result.response)
                self.assertIn(
                    "no_admissible_verified_claims",
                    result.abstention_reasons,
                )
            finally:
                state.close()

    def test_generation_endpoint_rejects_hostnames_and_non_loopback_urls(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            state = ConsoleState(Path(directory))
            try:
                with self.assertRaisesRegex(ValueError, "loopback IP URL"):
                    state.dispatch("generation.llama_cpp", {
                        "base_url": "http://localhost:8080",
                        "prompt": "No request should be sent.",
                    })
                with self.assertRaisesRegex(ValueError, "loopback IP URL"):
                    state.dispatch("generation.llama_cpp", {
                        "base_url": "http://192.0.2.10:8080",
                        "prompt": "No request should be sent.",
                    })
            finally:
                state.close()


if __name__ == "__main__":
    unittest.main()
