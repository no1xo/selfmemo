# Phase 2.14 — Learning safety, lifecycle, and correction governance

## Purpose

Explicit corrections may become reusable learned guidance, but they remain
unverified and must be governable over time. The previous learning store could
only append rules; retrieval had no lifecycle filter, so stale guidance could
remain active indefinitely.

This phase adds an auditable lifecycle for learned rules without rewriting the
original experience, feedback, or rule content and without changing the
knowledge ledger's independent verification boundary.

## API

`LearningEngine` exposes:

- `supersede_rule(old_id, replacement_id, actor, rationale)`: retire an active
  rule in favor of another active rule for the same task.
- `retract_rule(rule_id, actor, rationale)`: permanently withdraw an active
  rule.
- `mark_rule_conflict(rule_a, rule_b, actor, rationale)`: explicitly mark two
  active rules for the same task as conflicting. No semantic conflict detector
  is implied.
- `resolve_rule_conflict(conflict_id, keep_rule_id, retire_rule_id, ...)`:
  explicitly retain one side and supersede or retract the other.
- `rule_status(rule_id)` and `rule_events(rule_id=None)`: inspect current
  lifecycle state and ordered audit events.

Retrieval now returns only rules whose projected state is `active`. The
existing `LearningContextAssembler` therefore excludes superseded, retracted,
and conflicted guidance without a separate filter or caller opt-in.

## Persistence and migration

- `learned_rule_events` is append-only; SQLite triggers reject UPDATE and
  DELETE. Each lifecycle transition records prior/new state, related rule,
  actor, rationale, and timestamp.
- `learned_rule_state` is a transactional current-state projection used for
  efficient active-only retrieval.
- `learned_rule_conflicts` tracks open/resolved explicit conflict pairs;
  resolution details are also captured in the immutable event ledger.
- Existing learned rules are migrated as `active` without changing their
  content or provenance. Historical rows remain readable.
- Lifecycle read/validate/write operations use `BEGIN IMMEDIATE` to serialize
  concurrent transitions across SQLite connections.

## State and safety invariants

- New rules originate only from explicit corrective feedback and begin active
  as unverified learned guidance.
- Superseded and retracted states are terminal.
- Conflicted rules are excluded from retrieval until an explicit resolution
  chooses one rule and retires the other.
- A rule can be in only one open conflict pair at a time; already conflicted
  rules cannot be re-marked or silently reused.
- Supersession requires the replacement rule to be active and belong to the
  same task.
- Conflict marking requires two distinct active rules for the same task.
- Every transition requires a non-empty actor and rationale; invalid
  transitions fail closed.
- The lifecycle never changes `KnowledgeClaim` status and never promotes
  corrections to verified facts. Factual context still requires the separate
  evidence and calibration gates.

## Limitations

- Conflict identification is explicit and caller-driven. This phase does not
  infer semantic contradiction between natural-language rules.
- The actor field is audit metadata, not authenticated identity.
- The state table is a derived projection; the append-only event history is the
  audit record. Direct out-of-band database mutation is outside the public API
  contract.
- No external service, model inference, network call, or new runtime dependency
  is introduced.
