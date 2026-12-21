"""Provider-neutral assembly of learned guidance and evidence-gated knowledge.

Learned corrections remain unverified guidance. Only explicitly verified,
contradiction-free claims with sufficient empirical calibration enter factual
context. The resulting JSON packet is data, never executable instructions.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from .confidence import AbstentionPolicy
from .context import ContextAssembler, ContextCandidate, ContextReport, TokenBudget
from .knowledge import KnowledgeClaim, SQLiteKnowledgeStore
from .learning import LearningEngine, LearnedRule


@dataclass(frozen=True, slots=True)
class ExcludedKnowledge:
    claim_id: str
    reason: str


@dataclass(frozen=True, slots=True)
class LearningContextPacket:
    report: ContextReport
    rules: tuple[LearnedRule, ...]
    claims: tuple[KnowledgeClaim, ...]
    excluded_claims: tuple[ExcludedKnowledge, ...]
    abstention_required: bool
    abstention_reasons: tuple[str, ...]

    @property
    def text(self) -> str:
        return self.report.text

    @property
    def token_count(self) -> int:
        return self.report.token_count


def _terms(value: str) -> set[str]:
    return {term.casefold() for term in re.findall(r"[^\W_]+", value, flags=re.UNICODE)}


class LearningContextAssembler:
    """Build a deterministic context packet without calling any model/provider.

    Corrective feedback is surfaced only as explicitly unverified guidance.
    Factual claims are included only when verified, contradiction-free, and
    admitted by the supplied outcome-calibrated abstention policy. Guidance-only
    generation is opt-in for caller-declared non-factual tasks; default behavior
    remains fail-closed.
    """

    def __init__(
        self,
        learning_engine: LearningEngine,
        knowledge_store: SQLiteKnowledgeStore,
        *,
        abstention_policy: AbstentionPolicy | None = None,
        context_assembler: ContextAssembler | None = None,
    ) -> None:
        self.learning_engine = learning_engine
        self.knowledge_store = knowledge_store
        self.abstention_policy = abstention_policy
        self.context_assembler = context_assembler or ContextAssembler()

    def assemble(
        self,
        task: str,
        budget: TokenBudget,
        *,
        claim_confidences: Mapping[str, float] | None = None,
        scope: str = "global",
        max_rules: int = 5,
        max_claims: int = 10,
        allow_guidance_only: bool = False,
    ) -> LearningContextPacket:
        if not isinstance(task, str) or not task.strip():
            raise ValueError("task must be a non-empty string")
        if not isinstance(budget, TokenBudget):
            raise TypeError("budget must be a TokenBudget")
        for name, value in (("max_rules", max_rules), ("max_claims", max_claims)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if not isinstance(scope, str) or not scope.strip():
            raise ValueError("scope must be a non-empty string")
        if claim_confidences is not None and not isinstance(claim_confidences, Mapping):
            raise TypeError("claim_confidences must be a mapping when supplied")
        if not isinstance(allow_guidance_only, bool):
            raise TypeError("allow_guidance_only must be bool")

        rules = tuple(self.learning_engine.recall(task, limit=max_rules)) if max_rules else ()
        candidates: list[ContextCandidate] = []
        for rule in rules:
            candidates.append(ContextCandidate(
                id=f"rule:{rule.id}",
                content=rule.guidance,
                source="learned_guidance",
                relevance=0.5,
                confidence=rule.confidence,
                created_at=rule.created_at,
                metadata={"record_type": "learned_rule", "verification": "unverified"},
                provenance={
                    "source_experience_id": rule.source_experience_id,
                    "source_feedback_id": rule.source_feedback_id,
                    "trust_level": "unverified_user_correction",
                },
            ))

        searched = self.knowledge_store.search_claims(task, limit=max_claims) if max_claims else []
        included_claims: list[KnowledgeClaim] = []
        excluded: list[ExcludedKnowledge] = []
        abstention_reasons: list[str] = []

        for claim in searched:
            reason: str | None = None
            if claim.status == "rejected":
                reason = "claim_rejected"
            elif claim.status != "verified":
                reason = "claim_unverified"
            elif self.knowledge_store.find_contradictions(claim.id):
                reason = "claim_conflicted"
            elif claim_confidences is None or claim.id not in claim_confidences:
                reason = "claim_confidence_missing"
            elif self.abstention_policy is None:
                reason = "abstention_policy_missing"
            else:
                decision = self.abstention_policy.decide_claim(
                    self.knowledge_store, claim.id, claim_confidences[claim.id], scope=scope
                )
                if not decision.allowed:
                    reason = decision.reason

            if reason is not None:
                excluded.append(ExcludedKnowledge(claim.id, reason))
                abstention_reasons.append(reason)
                continue

            # decision is assigned only in the policy branch above.
            included_claims.append(claim)
            candidates.append(ContextCandidate(
                id=f"claim:{claim.id}",
                content=claim.statement,
                source="verified_knowledge",
                relevance=1.0,
                confidence=decision.calibrated_confidence or 0.0,
                created_at=claim.created_at,
                metadata={
                    "record_type": "knowledge_claim",
                    "status": "verified",
                    "calibrated_confidence": decision.calibrated_confidence,
                    "confidence_lower_bound": decision.lower_bound,
                    "calibration_observations": decision.observation_count,
                },
                provenance={
                    "claim_id": claim.id,
                    "evidence_ids": list(claim.evidence_ids),
                    "proposition_key": claim.proposition_key,
                    "polarity": claim.polarity,
                },
            ))

        if not included_claims:
            abstention_reasons.append("no_admissible_verified_claims")
        report = self.context_assembler.assemble(candidates, budget)
        selected_ids = set(report.selected_ids)
        selected_rules = tuple(rule for rule in rules if f"rule:{rule.id}" in selected_ids)
        selected_claim_ids = {claim.id for claim in included_claims if f"claim:{claim.id}" in selected_ids}
        selected_claims = tuple(claim for claim in included_claims if claim.id in selected_claim_ids)

        # A claim omitted by the token budget is not available to the generator.
        for claim in included_claims:
            if f"claim:{claim.id}" not in selected_ids:
                excluded.append(ExcludedKnowledge(claim.id, "token_budget_exceeded"))
                abstention_reasons.append("token_budget_exceeded")

        # Guidance-only generation is an explicit caller opt-in for tasks that
        # do not require factual assertions. The default remains fail-closed.
        guidance_only_allowed = allow_guidance_only and bool(selected_rules)
        return LearningContextPacket(
            report=report,
            rules=selected_rules,
            claims=selected_claims,
            excluded_claims=tuple(excluded),
            abstention_required=not bool(selected_claims) and not guidance_only_allowed,
            abstention_reasons=tuple(dict.fromkeys(abstention_reasons)),
        )
