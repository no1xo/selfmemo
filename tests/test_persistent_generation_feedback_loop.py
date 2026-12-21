"""End-to-end persistence test for generation feedback across sessions."""
import json
import tempfile
import unittest
from pathlib import Path

from selfmemo import (
    LearningAugmentedGenerator,
    LearningContextAssembler,
    LearningEngine,
    SQLiteKnowledgeStore,
    SQLiteLearningStore,
    TokenBudget,
)
from selfmemo.runtime import GenerationResponse


TASK = "write reliable Python parser tests"
PROMPT = "Suggest a checklist for testing a Python parser."
FIRST_GUIDANCE = "Include malformed-input and boundary-case tests."
CORRECTION = "Also test Unicode input and preserve the original error location."


class RecordingProvider:
    def __init__(self):
        self.requests = []

    def generate(self, request):
        self.requests.append(request)
        return GenerationResponse(
            text=f"Generated response {len(self.requests)}",
            provider="fixture",
            model="feedback-loop-fixture",
        )


class PersistentGenerationFeedbackLoopTests(unittest.TestCase):
    def test_generated_response_correction_is_reused_after_reopen(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "learning.db"
            provider = RecordingProvider()
            generator = LearningAugmentedGenerator()

            # Session 1: an existing explicit workflow preference permits a
            # non-factual generation. The resulting response is then corrected.
            with (
                SQLiteLearningStore(database) as store,
                SQLiteKnowledgeStore() as knowledge,
            ):
                learning = LearningEngine(store)
                seed = learning.observe(
                    task=TASK,
                    input_text="Initial preference",
                    output_text="Initial output",
                    provider="user",
                    model="explicit-feedback",
                )
                learning.feedback(
                    seed.id,
                    score=1.0,
                    correction=FIRST_GUIDANCE,
                    notes="Explicit workflow preference; not factual evidence.",
                )
                assembler = LearningContextAssembler(learning, knowledge)
                packet = assembler.assemble(
                    TASK, TokenBudget(10000), allow_guidance_only=True
                )
                generated = generator.generate(provider, PROMPT, packet)
                self.assertFalse(generated.abstained)
                self.assertIsNotNone(generated.response)

                experience = learning.observe(
                    task=TASK,
                    input_text=PROMPT,
                    output_text=generated.response.text,
                    provider=generated.response.provider,
                    model=generated.response.model,
                    metadata={"generation_feedback": "explicit-user-correction"},
                )
                feedback = learning.feedback(
                    experience.id,
                    score=-1.0,
                    correction=CORRECTION,
                    notes="Explicit correction after reviewing generated output.",
                )
                self.assertEqual(feedback.correction, CORRECTION)

            # Session 2: the correction survives closing/reopening SQLite and
            # is supplied only as unverified guidance, never as factual proof.
            with (
                SQLiteLearningStore(database) as store,
                SQLiteKnowledgeStore() as knowledge,
            ):
                learning = LearningEngine(store)
                assembler = LearningContextAssembler(learning, knowledge)

                default_packet = assembler.assemble(TASK, TokenBudget(10000))
                self.assertTrue(default_packet.abstention_required)
                blocked = generator.generate(provider, PROMPT, default_packet)
                self.assertTrue(blocked.abstained)
                self.assertEqual(len(provider.requests), 1)

                packet = assembler.assemble(
                    TASK, TokenBudget(10000), allow_guidance_only=True
                )
                self.assertFalse(packet.abstention_required)
                self.assertEqual(packet.claims, ())
                payload = json.loads(packet.text)
                records = [
                    item for item in payload["records"]
                    if item["source"] == "learned_guidance"
                ]
                correction_record = next(
                    item for item in records if item["content"] == CORRECTION
                )
                self.assertEqual(
                    correction_record["metadata"]["verification"], "unverified"
                )
                self.assertEqual(
                    correction_record["provenance"]["trust_level"],
                    "unverified_user_correction",
                )

                reused = generator.generate(provider, PROMPT, packet)
                self.assertFalse(reused.abstained)
                self.assertEqual(len(provider.requests), 2)
                reused_payload = json.loads(provider.requests[-1].context[0])
                self.assertIn(
                    CORRECTION,
                    [item["content"] for item in reused_payload["records"]],
                )


if __name__ == "__main__":
    unittest.main()
