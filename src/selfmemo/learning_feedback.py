"""Persist independently assessed generation outcomes as reusable learning feedback."""
from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Literal
from uuid import uuid4

from .confidence import ConfidenceObservation, SQLiteConfidenceStore
from .generation_learning import FactualityAssessment, FactualityCase
from .learning import LearningEngine, LearningExperience, LearningFeedback
from .runtime import GenerationResponse


EvaluationMode = Literal["baseline", "augmented"]


@dataclass(frozen=True, slots=True)
class AssessmentFeedbackResult:
    experience: LearningExperience
    feedback: LearningFeedback
    confidence_observation: ConfidenceObservation | None


class AssessmentFeedbackRecorder:
    """Close the assessment-to-learning loop without promoting ratings to facts.

    Only explicit, independently assessed ClaimCorrection records become learned
    guidance. Confidence observations use a separately supplied prediction and
    the assessor-derived correctness label; model self-report is never the label.
    """

    def __init__(
        self,
        learning_engine: LearningEngine,
        *,
        confidence_store: SQLiteConfidenceStore | None = None,
    ) -> None:
        self.learning_engine = learning_engine
        self.confidence_store = confidence_store

    @staticmethod
    def _correct(case: FactualityCase, assessment: FactualityAssessment) -> bool:
        expected = set(case.expected_claims)
        acceptable = set(case.acceptable_answers)
        supported = set(assessment.supported_claims)
        has_truth_target = bool(expected or acceptable)
        expected_covered = expected.issubset(supported)
        acceptable_covered = not acceptable or bool(acceptable.intersection(supported))
        return has_truth_target and expected_covered and acceptable_covered and not (
            assessment.unsupported_claims or assessment.unverifiable_claims
        )

    def record(
        self,
        *,
        case: FactualityCase,
        response: GenerationResponse,
        assessment: FactualityAssessment,
        assessed_by: str,
        rationale: str,
        mode: EvaluationMode,
        predicted_confidence: float | None = None,
        confidence_scope: str = "global",
    ) -> AssessmentFeedbackResult:
        if not isinstance(case, FactualityCase):
            raise TypeError("case must be a FactualityCase")
        if not isinstance(response, GenerationResponse):
            raise TypeError("response must be a GenerationResponse")
        if not isinstance(assessment, FactualityAssessment):
            raise TypeError("assessment must be a FactualityAssessment")
        for name, value in (("assessed_by", assessed_by), ("rationale", rationale)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if mode != "augmented":
            raise ValueError(
                "baseline/control responses must not be recorded as learning feedback"
            )
        if predicted_confidence is not None and self.confidence_store is None:
            raise ValueError("a confidence store is required when predicted_confidence is supplied")
        if predicted_confidence is not None and not (case.expected_claims or case.acceptable_answers):
            raise ValueError("expected claims are required to label confidence correctness")

        if assessment.unsupported_claims:
            score = -1.0
        elif assessment.unverifiable_claims:
            score = 0.0
        elif self._correct(case, assessment):
            score = 1.0
        else:
            score = 0.0

        correction_text = None
        if assessment.corrections:
            correction_text = "\n".join(
                f"Incorrect claim: {item.claim}\nCorrection: {item.correction}"
                + (
                    f"\nEvidence IDs: {', '.join(item.evidence_ids)}"
                    if item.evidence_ids else ""
                )
                for item in assessment.corrections
            )

        assessment_payload = {
            "mode": mode,
            "assessed_by": assessed_by,
            "rationale": rationale,
            "asserted_claims": list(assessment.asserted_claims),
            "supported_claims": list(assessment.supported_claims),
            "unsupported_claims": list(assessment.unsupported_claims),
            "unverifiable_claims": list(assessment.unverifiable_claims),
            "corrections": [
                {
                    "claim": item.claim,
                    "correction": item.correction,
                    "assessed_by": item.assessed_by,
                    "rationale": item.rationale,
                    "evidence_ids": list(item.evidence_ids),
                }
                for item in assessment.corrections
            ],
        }
        notes = json.dumps(
            assessment_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        confidence_observation = None
        if predicted_confidence is not None:
            confidence_observation = ConfidenceObservation(
                id=str(uuid4()),
                confidence=predicted_confidence,
                correct=self._correct(case, assessment),
                assessed_by=assessed_by,
                rationale=rationale,
                scope=confidence_scope,
            )

        experience = self.learning_engine.observe(
            task=case.prompt,
            input_text=case.prompt,
            output_text=response.text,
            provider=response.provider,
            model=response.model,
            metadata={
                "evaluation_case_id": case.id,
                "evaluation_mode": mode,
                "assessment_source": "independent",
                "assessed_by": assessed_by,
            },
        )
        feedback = self.learning_engine.feedback(
            experience.id, score=score, correction=correction_text, notes=notes
        )
        if confidence_observation is not None:
            # The correctness label is derived from the independent assessment;
            # predicted_confidence is only the forecast being calibrated.
            if self.confidence_store is None:
                raise RuntimeError("confidence store disappeared during feedback recording")
            self.confidence_store.record(confidence_observation)
        return AssessmentFeedbackResult(
            experience=experience,
            feedback=feedback,
            confidence_observation=confidence_observation,
        )
