# Phase 2.10 — Scoped confidence calibration

## Why scope matters

Calibration observations are only transferable when they describe comparable
predictions. Pooling outcomes from different providers, model versions, or
task domains can make a model appear better calibrated than it is.

## Evaluator behavior

When confidence feedback is enabled, `FactualityEvaluator` now assigns a
default calibration scope using the augmented response's provider ID, model
ID, and the case category:

`provider::model::category`

Missing categories use `uncategorized`. Names are case-folded and spaces in
categories are replaced with underscores. This prevents unrelated model
versions or benchmark domains from silently sharing calibration evidence.

Callers may supply `confidence_scope_resolver(case, response)` to define
their own stable scope policy, such as a task taxonomy or a versioned domain
boundary. The resolver must return a non-empty string.

## Boundaries

- Existing direct calls to `AssessmentFeedbackRecorder.record()` retain
  their explicit `confidence_scope` argument and default `global` scope
  for backwards compatibility.
- Scopes partition observations; they do not increase sample size. A new
  scope must independently satisfy the abstention policy's minimum sample
  count.
- Confidence is calibrated against assessor-derived correctness, never
  model-reported correctness.
- Do not pool scopes merely to bypass insufficient calibration data.
