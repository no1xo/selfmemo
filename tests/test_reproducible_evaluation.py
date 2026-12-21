import unittest
from dataclasses import replace

from selfmemo.generation_learning import (
    FactualityCaseResult,
    FactualityDataset,
    FactualityCase,
    FactualityEvaluationReport,
    FactualityMetrics,
    FactualityAssessment,
)
from selfmemo.reproducible_evaluation import (
    ReproducibleFactualityRun,
    dataset_fingerprint,
)


def metrics(case_count=1):
    return FactualityMetrics(
        expected_claim_recall=1.0,
        factual_precision=1.0,
        hallucination_rate=0.0,
        unverifiable_rate=0.0,
        abstention_rate=0.0,
        asserted_claim_count=1,
        supported_claim_count=1,
        unsupported_claim_count=0,
        unverifiable_claim_count=0,
        expected_claim_count=1,
        case_count=case_count,
    )


class ReproducibleFactualityRunTests(unittest.TestCase):
    def setUp(self):
        self.dataset = FactualityDataset(
            cases=(
                FactualityCase(
                    "case-1",
                    "What does the protocol require?",
                    expected_claims=("Signed requests are required.",),
                    source_references=("spec://protocol",),
                    category="protocol",
                ),
            ),
            name="protocol-fixture",
            source_uri="https://example.invalid/dataset",
            source_license="CC-BY-4.0",
            source_revision="dataset-rev-1",
            source_sha256="a" * 64,
        )
        assessment = FactualityAssessment(
            asserted_claims=("Signed requests are required.",),
            supported_claims=("Signed requests are required.",),
            unsupported_claims=(),
            unverifiable_claims=(),
            evidence_ids_by_claim={"Signed requests are required.": ("evidence-1",)},
        )
        self.report = FactualityEvaluationReport(
            dataset_name=self.dataset.name,
            baseline=metrics(),
            augmented=metrics(),
            cases=(
                FactualityCaseResult(
                    case_id="case-1",
                    baseline_response="Signed requests are required.",
                    augmented_response="Signed requests are required.",
                    baseline_assessment=assessment,
                    augmented_assessment=assessment,
                    abstained=False,
                    abstention_reasons=(),
                    baseline_provider="llama.cpp",
                    baseline_model="model-q4",
                    baseline_usage={"total_tokens": 20},
                    augmented_provider="llama.cpp",
                    augmented_model="model-q4",
                    augmented_usage={"total_tokens": 25},
                ),
            ),
            dataset_source_uri=self.dataset.source_uri,
            dataset_source_license=self.dataset.source_license,
            dataset_source_revision=self.dataset.source_revision,
            dataset_source_sha256=self.dataset.source_sha256,
            generation_config={
                "temperature": 0.0,
                "top_p": 1.0,
                "max_tokens": 128,
                "stop": [],
                "seed": 42,
            },
        )

    def create(self, report=None, dataset=None, runtime_manifest_sha256=None):
        return ReproducibleFactualityRun.create(
            dataset or self.dataset,
            report or self.report,
            code_revision="abcdef0123456789",
            assessor_id="reviewer-17",
            assessment_source="independent-review-ledger",
            assessment_revision="review-batch-3",
            runtime_manifest_sha256=runtime_manifest_sha256,
        )

    def test_manifest_and_run_digest_are_deterministic(self):
        first = self.create()
        second = self.create()
        self.assertEqual(first.run_sha256, second.run_sha256)
        self.assertEqual(first.report_sha256, second.report_sha256)
        self.assertEqual(first.to_json(), second.to_json())
        manifest = first.to_dict()["manifest"]
        self.assertEqual(manifest["dataset"]["fingerprint_sha256"], dataset_fingerprint(self.dataset))
        self.assertEqual(manifest["generation"]["baseline_provider_models"], ["llama.cpp/model-q4"])
        self.assertEqual(manifest["assessment"]["provenance_is_caller_asserted"], True)

    def test_dataset_fingerprint_covers_labels_and_source_provenance(self):
        changed = FactualityDataset(
            cases=(
                FactualityCase(
                    "case-1",
                    "What does the protocol require?",
                    expected_claims=("Signed requests are required.", "TLS is required."),
                    source_references=("spec://protocol",),
                    category="protocol",
                ),
            ),
            name=self.dataset.name,
            source_uri=self.dataset.source_uri,
            source_license=self.dataset.source_license,
            source_revision=self.dataset.source_revision,
            source_sha256=self.dataset.source_sha256,
        )
        self.assertNotEqual(dataset_fingerprint(self.dataset), dataset_fingerprint(changed))

    def test_rejects_invalid_code_revision(self):
        with self.assertRaisesRegex(ValueError, "code_revision"):
            ReproducibleFactualityRun.create(
                self.dataset, self.report, code_revision="main",
                assessor_id="reviewer", assessment_source="ledger",
                assessment_revision="rev-1",
            )

    def test_rejects_dataset_or_case_order_mismatch(self):
        wrong_dataset = FactualityDataset(
            (FactualityCase("other", "different prompt"),), name=self.dataset.name
        )
        with self.assertRaisesRegex(ValueError, "case IDs/order"):
            self.create(dataset=wrong_dataset)

    def test_rejects_metrics_that_do_not_match_case_assessments(self):
        report = replace(
            self.report,
            augmented=replace(self.report.augmented, factual_precision=0.5),
        )
        with self.assertRaisesRegex(ValueError, "metrics do not match"):
            self.create(report=report)

    def test_rejects_feedback_side_effects_in_evaluation_report(self):
        original = self.report.cases[0]
        changed_case = FactualityCaseResult(
            case_id=original.case_id,
            baseline_response=original.baseline_response,
            augmented_response=original.augmented_response,
            baseline_assessment=original.baseline_assessment,
            augmented_assessment=original.augmented_assessment,
            abstained=original.abstained,
            abstention_reasons=original.abstention_reasons,
            baseline_provider=original.baseline_provider,
            baseline_model=original.baseline_model,
            baseline_usage=original.baseline_usage,
            augmented_provider=original.augmented_provider,
            augmented_model=original.augmented_model,
            augmented_usage=original.augmented_usage,
            feedback_experience_id="experience-1",
        )
        report = FactualityEvaluationReport(
            dataset_name=self.report.dataset_name,
            baseline=self.report.baseline,
            augmented=self.report.augmented,
            cases=(changed_case,),
            generation_config=self.report.generation_config,
        )
        with self.assertRaisesRegex(ValueError, "must not persist feedback"):
            self.create(report=report)

    def test_verify_detects_report_or_response_tampering(self):
        run = self.create()
        self.assertTrue(run.verify())
        run.report["cases"][0]["baseline_response"] = "tampered"
        self.assertFalse(run.verify())

    def test_run_binds_runtime_manifest_digest(self):
        digest = "c" * 64
        run = self.create(runtime_manifest_sha256=digest)
        self.assertTrue(run.verify())
        self.assertEqual(run.manifest["runtime_manifest_sha256"], digest)
        with self.assertRaisesRegex(ValueError, "runtime_manifest_sha256"):
            self.create(runtime_manifest_sha256="not-a-digest")

    def test_verify_detects_runtime_manifest_digest_tampering(self):
        run = self.create(runtime_manifest_sha256="f" * 64)
        self.assertTrue(run.verify())
        run.manifest["runtime_manifest_sha256"] = "e" * 64
        self.assertFalse(run.verify())

    def test_output_hashes_bind_exact_responses(self):
        run = self.create()
        output = run.to_dict()["manifest"]["outputs"]["case_response_sha256"][0]
        self.assertEqual(len(output["baseline"]), 64)
        self.assertEqual(output["baseline"], output["augmented"])


if __name__ == "__main__":
    unittest.main()
