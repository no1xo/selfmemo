# Phase 2.2 — Confidence calibration and abstention

The confidence ledger records predictions paired with independently assessed binary correctness outcomes. A subjective user rating, model self-report, or unverified generated claim is not a correctness label. Each observation records the assessor, rationale, confidence, outcome, and calibration scope.

```python
from selfmemo import (
    ConfidenceObservation, ConfidenceCalibrator, SQLiteConfidenceStore,
    AbstentionPolicy, SQLiteKnowledgeStore,
)

with SQLiteConfidenceStore('./confidence.db') as outcomes:
    outcomes.record(ConfidenceObservation(
        id='assessment-001', confidence=0.92, correct=True,
        assessed_by='independent-reviewer',
        rationale='Matched the cited primary specification.', scope='technical',
    ))
    calibrator = ConfidenceCalibrator(outcomes, bins=10, prior_strength=2.0)
    estimate = calibrator.calibrate(0.92, scope='technical')
    metrics = calibrator.metrics(scope='technical')  # Brier score and ECE

with SQLiteKnowledgeStore('./knowledge.db') as knowledge:
    policy = AbstentionPolicy(calibrator, minimum_observations=20, minimum_lower_bound=0.80)
    decision = policy.decide_claim(knowledge, 'claim-001', 0.92, scope='technical')
    if not decision.allowed:
        print(decision.reason)  # abstain instead of asserting the claim
```

Calibration uses equal-width confidence buckets and a weak prior centered on raw confidence. The reported lower bound is a 95% Wilson lower confidence bound on observed accuracy; abstention uses this conservative bound rather than the posterior mean alone. Calibration scopes are isolated to avoid mixing unrelated task domains.

The abstention policy permits a claim only when it exists and has been explicitly assessed as verified, has no unresolved opposite-polarity claim under the same proposition key, has the configured minimum number of assessed outcomes in its calibration scope, and meets the configured Wilson lower-bound threshold.

The default minimum of 20 observations and lower-bound threshold of 0.80 are conservative starting parameters, not universal guarantees; applications must validate them against representative, independently labelled data. Brier score and expected calibration error (ECE) are exposed for measurement.

Calibration does not prove truth, validate a source, or replace evidence assessment. The layer is deterministic, local-first, provider-independent, and makes no model/API calls.
