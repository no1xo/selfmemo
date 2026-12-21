# Phase 2.15 — Review-backed factuality quality gates

## Purpose

Provide a repeatable, auditable decision gate for baseline-versus-learning-
augmented factuality evaluation. The gate consumes exact-response-bound reviews
from the Phase 2.11 immutable ledger and Phase 2.12 allowlisted review workflow.
It does not use model-as-judge outputs.

## Predeclared evaluation plan

Create `FactualityGateCriteria` before generation, then create a
`FactualityEvaluationPlan` binding:

- the complete dataset fingerprint and source provenance;
- the exact Git code revision;
- generation configuration;
- minimum case counts and explicit metric thresholds;
- plan creation timestamp and deterministic plan SHA-256.

Pass the plan hash to `ReproducibleFactualityRun.create(...,
evaluation_plan_sha256=plan.plan_sha256)`. The quality gate rejects runs that
do not bind the same plan, dataset, code revision, and generation settings.
The plan is an auditable precommitment; its timestamp and caller-supplied
provenance are not a cryptographic proof of when generation actually began.

## Review-backed gate

`FactualityQualityGate.evaluate(...)` requires:

- a valid `ReproducibleFactualityRun` bound to the plan;
- a baseline review queue covering every dataset case;
- an augmented review queue covering every non-abstained response (omit it
  only when every augmented case abstained);
- exact prompt, source context, response text, case ID, and response SHA-256
  agreement between report, queue, and immutable ledger;
- reviewer identity/role metadata still present in the caller's allowlist;
- ledger assessments exactly matching the report assessments.

Missing, unauthorized, mismatched, or incomplete reviews raise an error; no
partial or unreviewed report can pass. Identical baseline/augmented response
bytes for the same case share one ledger record and are not double-counted.

## Metrics and statistics

The gate records baseline and augmented metrics and augmented-minus-baseline
deltas for:

- expected-claim recall;
- factual precision;
- unsupported/hallucination rate;
- unverifiable rate;
- abstention rate (the answer-coverage trade-off).

For cases with explicit expected claims or acceptable answers, it also reports
paired correct/incorrect outcomes, wins, losses, ties, win rate excluding ties,
and the exact two-sided McNemar binomial p-value. Cases without truth targets
are excluded from paired correctness statistics and remain visible in the
claim-level metrics.

When requested by predeclared criteria, Brier score and ECE are computed from
the confidence ledger for an explicit scope. The artifact includes the scope,
observation count, SHA-256 of the ordered observation provenance, and
allowlist failures. Calibration thresholds fail closed when observations are
missing, insufficient, or attributed to unregistered reviewers.

## Artifact and limitations

The returned `FactualityGateArtifact` includes the plan/run/dataset digests,
criteria, paired metrics, review provenance hashes, calibration summary,
individual pass/fail checks, and a deterministic gate SHA-256. `verify()`
detects subsequent artifact mutation.

- Thresholds are caller-declared; the library does not invent targets after
  seeing results.
- The gate does not authenticate reviewers or certify expertise. The allowlist
  validates asserted identity/role metadata; actual authentication is
  out-of-band.
- Confidence observations are separately scoped calibration evidence; their
  scope and content digest are recorded, but the store does not cryptographically
  link them to each reviewed response.
- A passing gate means the supplied dataset and declared criteria passed. It
  does not establish general model superiority beyond that dataset, scope, and
  uncertainty.
- No factuality improvement claim is made until a real, adequately sized,
  independently reviewed evaluation set passes a predeclared gate.
- No external model, network service, paid API, or new runtime dependency is
  introduced.
