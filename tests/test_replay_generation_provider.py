import unittest

from selfmemo import (
    FactualityCase,
    FactualityDataset,
    FactualityEvaluator,
    LearningContextAssembler,
    LearningEngine,
    LiteralPhraseAssessor,
    ReplayGenerationProvider,
    SQLiteKnowledgeStore,
    SQLiteLearningStore,
    TokenBudget,
)
from selfmemo.runtime import GenerationRequest, GenerationResponse


class FixedProvider:
    def __init__(self):
        self.calls = 0

    def generate(self, request):
        self.calls += 1
        return GenerationResponse(
            text=f"Captured answer {self.calls}",
            provider="fixture",
            model="replay-fixture",
            usage={"total_tokens": 3},
        )


class ReplayGenerationProviderTests(unittest.TestCase):
    def test_report_round_trip_replays_interleaved_calls_exactly(self):
        dataset = FactualityDataset(
            (FactualityCase("case-1", "write parser tests"),),
            name="replay-fixture",
        )
        with (
            SQLiteLearningStore() as learning_store,
            SQLiteKnowledgeStore() as knowledge_store,
        ):
            learning = LearningEngine(learning_store)
            experience = learning.observe(
                task="write parser tests",
                input_text="explicit preference",
                output_text="Initial output",
            )
            learning.feedback(
                experience.id,
                score=1.0,
                correction="Include malformed input tests.",
            )
            assembler = LearningContextAssembler(learning, knowledge_store)

            def build_context(case):
                return assembler.assemble(
                    case.prompt, TokenBudget(10000), allow_guidance_only=True
                )

            captured_provider = FixedProvider()
            report = FactualityEvaluator().evaluate(
                dataset, captured_provider, build_context, LiteralPhraseAssessor()
            )
            self.assertEqual(captured_provider.calls, 2)

            replay_json = ReplayGenerationProvider.from_report(
                dataset, report
            ).to_json()
            replay = ReplayGenerationProvider.from_json(replay_json)
            replay_report = FactualityEvaluator().evaluate(
                dataset, replay, build_context, LiteralPhraseAssessor()
            )
            replay.assert_consumed()

            self.assertEqual(
                [item.baseline_response for item in replay_report.cases],
                [item.baseline_response for item in report.cases],
            )
            self.assertEqual(
                [item.augmented_response for item in replay_report.cases],
                [item.augmented_response for item in report.cases],
            )
            self.assertEqual(replay.remaining, 0)


    def test_abstained_augmented_case_consumes_only_baseline_response(self):
        dataset = FactualityDataset(
            (FactualityCase("no-evidence", "unsupported factual prompt"),),
            name="abstention-replay",
        )
        with (
            SQLiteLearningStore() as learning_store,
            SQLiteKnowledgeStore() as knowledge_store,
        ):
            assembler = LearningContextAssembler(
                LearningEngine(learning_store), knowledge_store
            )

            def build_context(case):
                return assembler.assemble(case.prompt, TokenBudget(10000))

            captured_provider = FixedProvider()
            report = FactualityEvaluator().evaluate(
                dataset, captured_provider, build_context, LiteralPhraseAssessor()
            )
            self.assertTrue(report.cases[0].abstained)
            self.assertEqual(captured_provider.calls, 1)

            replay = ReplayGenerationProvider.from_report(dataset, report)
            replayed = FactualityEvaluator().evaluate(
                dataset, replay, build_context, LiteralPhraseAssessor()
            )
            replay.assert_consumed()
            self.assertTrue(replayed.cases[0].abstained)
            self.assertIsNone(replayed.cases[0].augmented_response)

    def test_replay_rejects_prompt_mismatch_exhaustion_and_unused_outputs(self):
        response = GenerationResponse(
            text="captured", provider="fixture", model="replay-fixture"
        )
        replay = ReplayGenerationProvider((("expected prompt", response),))
        with self.assertRaises(ValueError):
            replay.generate(GenerationRequest("different prompt"))
        self.assertEqual(replay.remaining, 1)

        self.assertEqual(
            replay.generate(GenerationRequest("expected prompt")), response
        )
        self.assertEqual(replay.remaining, 0)
        with self.assertRaises(RuntimeError):
            replay.generate(GenerationRequest("expected prompt"))
        replay.assert_consumed()

        incomplete = ReplayGenerationProvider((
            ("first", response),
            ("second", response),
        ))
        incomplete.generate(GenerationRequest("first"))
        with self.assertRaisesRegex(RuntimeError, "unused"):
            incomplete.assert_consumed()

    def test_from_report_rejects_dataset_order_mismatch(self):
        dataset = FactualityDataset((
            FactualityCase("case-1", "first prompt"),
            FactualityCase("case-2", "second prompt"),
        ), name="ordered")
        report_dataset = FactualityDataset((
            FactualityCase("case-2", "second prompt"),
            FactualityCase("case-1", "first prompt"),
        ), name="ordered")
        with (
            SQLiteLearningStore() as learning_store,
            SQLiteKnowledgeStore() as knowledge_store,
        ):
            learning = LearningEngine(learning_store)
            assembler = LearningContextAssembler(learning, knowledge_store)
            report = FactualityEvaluator().evaluate(
                report_dataset,
                FixedProvider(),
                lambda case: assembler.assemble(case.prompt, TokenBudget(10000)),
                LiteralPhraseAssessor(),
            )
        with self.assertRaisesRegex(ValueError, "case IDs/order"):
            ReplayGenerationProvider.from_report(dataset, report)


if __name__ == "__main__":
    unittest.main()
