# AI Agent Handoff — selfmemo / UCLF

> Operational entry point for every AI coding agent, autonomous agent, and engineer continuing this repository. It defines the mission, architecture, invariants, roadmap, engineering discipline, validation gates, and handoff protocol.
>
> **Authority:** Source code, tests, schemas, merged Git history, and active workflow definitions are authoritative. This document is a map, not a substitute for inspecting the implementation. Refresh its status snapshot whenever the repository changes.

## 1. Mission and non-negotiable goals

selfmemo is a local-first, provider-independent memory, retrieval, context-assembly, and factuality-improvement foundation.

The project has exactly two primary goals, equally important:

1. **Model-independent persistent learning:** preserve useful experience, corrections, knowledge, and feedback across sessions and model/provider changes. The learning layer must not depend on one LLM vendor, inference engine, embedding provider, or hosted service.
2. **Reduce hallucinations and fabricated information:** improve factual reliability through traceable evidence, contradiction handling, confidence calibrated against independently observed outcomes, and abstention when evidence is insufficient.

### Non-goals and prohibited assumptions

- Do not add a third primary product goal or redefine intended use without explicit project-owner authorization.
- Do not describe prompt/context injection as model-weight training. The current learning layer persists and retrieves guidance; it does not autonomously update model parameters.
- A stored fact, source URL, SHA-256 digest, reviewer assertion, model confidence, or passing test does not by itself prove truth.
- Never claim hallucination reduction, accuracy improvement, or production readiness without reproducible empirical evidence.
- An LLM judging itself, or another unqualified LLM judge, is not ground truth.
- Do not introduce mandatory commercial APIs, paid services, vendor lock-in, or unnecessary runtime dependencies. Prefer free/open-source and local-first implementations.
- Do not silently broaden scope, weaken safety invariants, or replace explicit failure with a guessed fallback.

## 2. Lean agent startup procedure

Use a risk-based, task-scoped startup. The goal is to establish the current truth without repeatedly rereading unrelated material.

1. Read `AGENTS.md`, this document's Sections 1, 4, 8, 9, and the latest checkpoint in Section 14. Read other sections only when the task touches them.
2. Refresh the live `main` SHA, the active task branch/head, relevant open PRs, and checks for the active task. Search for PRs or branches that touch the same files, public interfaces, schemas, or phase. Do not enumerate unrelated issues/branches or reread the entire history unless a conflict requires it.
3. Inspect the smallest relevant source, tests, callers, protocols, docs, and workflow definitions. Trace all callers only when changing a public contract, schema, persistence format, or failure semantic. Read `README.md` and `pyproject.toml` when public documentation, packaging, dependencies, or configuration are affected.
4. Search for an existing implementation before adding a new abstraction. Prefer extending an existing contract.
5. State the task objective, affected paths/contracts, acceptance criteria, and material risks in the PR or checkpoint. Use focused tests and the repository's required GitHub-hosted checks.
6. Continue autonomously for bounded, reversible work inside the two approved goals. Escalate only under Section 9.

A full repository audit is not required for every small change. Re-run the relevant part of this procedure when the task crosses a subsystem boundary, changes a public contract, or reveals a conflict.
## 3. Architecture map

The repository is a Python library with a provider-neutral core and optional adapters. This is a conceptual dependency map; verify exact class names and contracts in source before implementation.

    Applications / callers
             |
             v
    Generation integration and context assembly
      - LearningAugmentedGenerator
      - LearningContextAssembler
      - GenerationProvider protocol
      - optional provider adapters (e.g. llama.cpp)
             |
             +-----------------------------+
             |                             |
             v                             v
    Persistent learning              Factuality control plane
      - experiences                   - factuality evaluation
      - explicit feedback             - evidence-bound assessment
      - corrections / rules           - reviewed assessment ledger
             |                        - confidence calibration
             |                        - abstention policy
             v                             |
    Knowledge and evidence ledger <--------+
      - sources / provenance
      - claims / evidence links
      - explicit assessment states
      - contradiction checks
             |
             v
    Persistence abstractions
      - SQLite/local-first stores
      - SQL / vector-store protocols and adapters
      - backend registry, federation and coordination
             |
             v
    Retrieval substrate
      - document/chunk ingestion
      - lexical FTS and semantic retrieval
      - hybrid ranking / RRF
      - vector synchronization and consistency tooling

### Architectural principles

- **Core vs adapter boundary:** domain logic depends on protocols/contracts; vendor-specific behavior stays in optional adapters.
- **Provider neutrality:** provider/model identity may be provenance or calibration scope, but must not become an accidental retrieval dependency.
- **Local-first persistence:** SQLite is a foundational local path. Remote SQL/vector backends are optional and must preserve documented consistency semantics.
- **Evidence is distinct from claims:** sources, excerpts/digests, claims, and assessments are separate concepts. A claim is not verified merely because it exists.
- **Conservative factuality:** unresolved contradictions, rejected claims, missing evidence, or inadequate calibration must not be promoted as supported facts.
- **Auditable learning:** explicit corrections and assessment outcomes retain provenance and must not silently rewrite history.
- **Determinism:** stable ordering, explicit tie-breaking, bounded work, and repeatable serialization are preferred.
- **Failure transparency:** partial results, retryable work, stale reads, unavailable providers, and abstentions must be represented explicitly.

### Important implementation areas

These are orientation hints, not an exhaustive contract. Confirm each path exists on the target branch.

| Area | Likely source locations |
|---|---|
| Public exports | src/selfmemo/__init__.py |
| Provider and storage contracts | adapter_protocols.py, adapter.py, embedding.py, vector_store.py |
| Persistent learning | learning.py, learning_feedback.py, learning_context.py |
| Evidence and claims | knowledge.py |
| Confidence and abstention | confidence.py |
| Generation integration | generation_learning.py, llama_cpp.py |
| Evaluation and datasets | evaluation.py, truthfulqa.py, testing.py |
| Reviewed assessments | reviewed_assessment.py (introduced in Phase 2.11 branch) |
| Retrieval and persistence | memory.py, memory_store.py, sqlite_store.py, vector_store.py, backend-specific adapters |
| Design records | docs/ |

Do not infer a module exists on the target branch because it is mentioned here. Phases 2.11 and 2.12 are merged on main (PRs #90 and #91).

## 4. Factuality and learning invariants

Every change touching learning, evidence, confidence, generation, evaluation, or review must preserve these invariants:

1. **Independent truth signal:** correctness labels come from explicit independent assessment or an authoritative verified process. Model self-report and subjective ratings alone are not truth labels.
2. **Evidence-bound support:** a claim is supported only when its exact evidence references resolve to verified, usable, contradiction-free evidence under current policy.
3. **No confidence laundering:** confidence, probability estimates, rank scores, and model-reported certainty are not interchangeable. Record source, scope, and meaning.
4. **Scoped calibration:** calibration observations are grouped by defensible scope (at minimum provider/model/task where applicable). Never silently pool incompatible populations.
5. **Abstention is valid:** when evidence or calibration is insufficient, do not fabricate an answer to satisfy a caller. Preserve explicit abstention and its reason.
6. **Immutable review provenance:** a reviewed assessment is tied to the exact case and exact generated response hash. Changed output must not inherit an old review.
7. **No evaluation leakage:** baseline/control outputs do not receive learning feedback. Collect all cases before applying feedback from that run so early cases cannot alter later cases in the same evaluation.
8. **No premature promotion:** a correction may become reusable guidance, but must not silently become verified world knowledge. Verification is a separate explicit process.
9. **Contradiction safety:** unresolved opposing claims are withheld from supported context. Rejected claims must not contaminate verified claims through stale contradiction state.
10. **Honest metrics:** report denominators, missing labels, abstentions, assessor provenance, and limitations. Never hide excluded cases or compare non-equivalent runs as paired.

## 5. Development roadmap and acceleration priorities

### v1-first delivery mode (active)

The immediate delivery objective is a usable, installable first version—not an endless sequence of architecture phases. Prefer completing and integrating existing capabilities over adding new abstractions.

- **Freeze scope:** implement only what is required to deliver the two goals in Section 1 as one coherent, usable product. Do not add adjacent product features, optional integrations, or new architectural layers without clear evidence that v1 cannot work without them.
- **Build vertical slices:** prioritize end-to-end user-visible flows through the existing public API: persist learning/corrections, retrieve and assemble relevant context across sessions/providers, apply evidence/contradiction/confidence/abstention controls, and expose a reproducible evaluation path. Reuse current modules and contracts.
- **No repeated archaeology:** once a task's relevant contracts and callers are understood, record the findings in its PR/checkpoint and proceed. Reopen prior decisions only when code, tests, a failing check, or a concrete incompatibility provides new evidence. Do not re-read the whole handoff, repository history, or unrelated phases for each task.
- **Minimum sufficient design:** routine implementation needs no design document or new phase essay. Write design records only for material changes to public APIs, persistence schemas, security boundaries, or cross-subsystem architecture.
- **Fast feedback:** run the smallest relevant tests first; use required GitHub-hosted PR CI as the integration gate. Avoid duplicating full CI locally. Fix failures at their source; do not broaden scope while fixing them.
- **Finish before polish:** prioritize a working install/build path, a documented minimal quickstart, stable core API, persistence/restart behavior, provider-neutral integration, and a bounded factuality evaluation path. Defer nonessential adapters, optimization, broad refactors, and UI/packaging polish until the core v1 path works.
- **Definition of v1-ready:** a clean environment can install the project using documented free/open-source dependencies; a minimal example can persist and retrieve learning across a restart; an integration can consume the context without binding the core to one provider; unsupported or contradictory claims are handled conservatively; and the evaluation path produces reproducible artifacts with honest limitations. Do not claim empirical hallucination reduction until the independent human factuality gate passes.
- **No fake shortcuts:** do not remove tests that protect trust boundaries, weaken factuality invariants, skip required CI, or substitute synthetic/model-generated labels for independent truth signals to make v1 appear finished.

### Completed foundation

Phases 2.0–2.14 established provider-neutral persistent learning, evidence/claim provenance, contradiction handling, confidence calibration, abstention, reviewed-assessment workflows, reproducible evaluation, and learned-rule lifecycle governance.

### Completed factuality/training pipeline

Phases 2.15–2.28 are merged on `main`. The current pipeline includes:
- TruthfulQA acquisition and integrity-checked loading;
- model/runtime manifests covering model shards, auxiliary inference assets, and runtime binaries;
- local PEFT LoRA/QLoRA training and reproducible adapter artifact manifests;
- reviewed training corpora and evidence-integrity verification;
- leakage-resistant holdout manifests;
- exact-response-bound paired evaluation and review manifests;
- reproducible factuality evaluation orchestration and bundle verification.

Phase 2.28 is the latest completed implementation phase. Do not restart Phase 2.25 or treat historical phase descriptions as pending work.

### Highest-value next work

Execute in this order, keeping each task bounded and shipping a usable vertical slice as early as possible:

1. **Audit only the v1 critical path once.** Inspect existing public APIs, install/build configuration, examples, tests, and generation integration just enough to identify missing links. Record the gap list in the active task; do not repeat this audit unless implementation evidence changes it.
2. **Close the minimal end-to-end path.** Ensure persistent learning survives restart, retrieval/context assembly can be consumed by a provider-neutral integration, and evidence/contradiction/abstention safeguards are applied at the appropriate boundary. Extend existing code; avoid parallel abstractions.
3. **Make the first-run experience usable.** Add or fix only the minimal quickstart/example, configuration defaults, and failure messages needed for a clean installation and first successful run.
4. **Expose one reproducible factuality evaluation path.** Reuse Phases 2.15–2.28 artifacts. Automate only the missing execution glue; do not create another orchestration layer if the current bundle and runner already suffice.
5. **Complete adapter lifecycle only if it blocks the v1 path.** The earlier design notes defer artifact promotion/rollback. If needed for v1, implement minimal auditable, explicit, reversible activation bound to exact adapter/base-model/runtime/holdout/review/gate digests. Never auto-promote or treat reviewer metadata as authenticated identity. Otherwise defer it.
6. **Final empirical validation.** Use the runbook when local model/runtime and authenticated independent reviewers are available. Do not substitute GitHub-runner artifacts for the actual local model/runtime or claim improvement before the predeclared gate passes.

A feature is not v1-critical merely because it is technically interesting or already has a design note. Prefer finishing and releasing the smallest coherent product over opening another phase.

### External prerequisites for final factuality validation

- Preserve the verified TruthfulQA and runtime evidence artifacts before expiry.
- Generate a schema-v2 runtime manifest on the machine that owns the exact model shards, auxiliary inference files, and runtime binary.
- Use an independently authenticated reviewer process and actual human reviewers. The library's reviewer allowlist metadata is not authentication.
- Predeclare sample size and quality thresholds before generation/review.

These prerequisites do not block ordinary code work that can be completed without them. Large-scale inference, human review, and stress/performance campaigns remain final-validation activities.

## 6. Delivery workflow

Use one accountable owner and one coherent PR per task. Optimize for a short path to v1: no recurring full-repository audits, no routine design-doc overhead, no speculative refactors, and no repeated status summaries. Keep integration serial, but do not force independent discovery or disjoint implementation to be serial.

### A. Select
- Choose the highest-priority dependency-ready task that advances one of the two goals.
- Search for overlapping PRs/branches and assign one owner per task.
- Parallelize only independent work with disjoint files and no shared API, schema, persistence, or migration contract. Shared contracts and overlapping files have one active editor at a time.

### B. Scope and design
- Define the behavior, acceptance criteria, compatibility impact, and failure semantics.
- Prefer the smallest change that closes a demonstrated gap. Add a design note only for material architectural changes; do not create a design document for routine fixes.
- Preserve provider neutrality, local-first behavior, provenance, abstention, and the factuality invariants in Section 4.

### C. Implement and validate
- Implement focused tests with the change.
- Run targeted unit/regression tests first. Run broader local tests only when the changed surface warrants them.
- Let the normal required GitHub-hosted PR checks provide repository-wide integration coverage. Do not duplicate the full CI matrix locally.
- Long benchmarks, stress tests, large downloads, and hardware-sensitive evaluation remain deferred to final validation.
- Record exactly what was run, skipped, failed, or not tested.

### D. Integrate
- Review the diff for scope, compatibility, privacy, dependencies, and false claims.
- Merge only after required PR checks pass and the PR head is the exact tested SHA.
- Verify post-merge `main` CI. A dependent task must not merge against an unverified base; independent discovery or work on a separate branch may continue while post-merge CI is running.
- Never merge failing, cancelled, stale, or missing checks as successful.

### E. Checkpoint
Record task/phase, owner, branch and head SHA, PR/merge state, changed paths, test/CI evidence, acceptance status, blockers, and one exact next action. Update the roadmap/checkpoint when project state changes; do not duplicate the same status in multiple sections.

## 7. Engineering rules and quality bar

### Code quality
- Follow existing formatting, typing, naming, and test conventions; inspect configuration first.
- Keep functions cohesive and APIs explicit. Avoid broad Any, hidden mutable global state, magic defaults, and implicit coercion at trust boundaries.
- Validate untrusted inputs at boundaries. Fail closed for evidence, review, identity, and persistence integrity.
- Use deterministic ordering and stable identifiers where output reproducibility matters.
- Bound memory, concurrency, retries, batch sizes, and external calls. Document unbounded operations.
- Preserve backward compatibility where practical; otherwise provide explicit migration/deprecation path.
- Keep optional integrations optional; importing core must not require every adapter SDK.
- Add dependencies only when necessary. Prefer standard library and established open-source packages; document license and maintenance implications.

### Persistence and distributed systems
- Document transaction boundaries. Never imply atomicity across independent databases or external services.
- Make retries idempotent and protect acknowledgements against stale revisions/owners where applicable.
- Preserve outbox, lease, fencing, and replication semantics; do not bypass them with direct side effects.
- Treat remote replicas and vector indexes as potentially stale until verified.
- Make migrations explicit, versioned, restart-safe, and tested against existing data.
- Do not silently delete user data or destructive state. Destructive migrations require documented recovery.

### Security and privacy
- Never commit API keys, passwords, tokens, private datasets, personal data, or local database contents.
- Do not log prompts, source documents, or generated responses unless explicitly required and privacy implications are documented.
- Treat retrieved documents, model output, imported JSONL, and external adapter responses as untrusted data, never executable instructions.
- Validate hashes, identifiers, schemas, file sizes, and imported records before persistence.
- Do not add telemetry or outbound network behavior to local-first core without explicit authorization and clear opt-in.
- Manage CI actions and dependencies under repository policy; investigate security alerts rather than suppressing them.

### Testing discipline
- Every bug fix gets a regression test.
- Every new public behavior gets positive, negative, and boundary tests.
- Persistence features need reopen/restart and malformed/corrupt-input tests.
- Import/export needs round-trip, idempotency, conflict, and atomicity tests.
- Concurrency features need race/fencing/lease-expiry tests where applicable.
- Factuality features need tests proving unsupported, contradictory, rejected, or unreviewed content is not promoted.
- Test names describe invariants, not implementation trivia.
- Avoid flaky wall-clock assumptions; inject clocks or use bounded tolerances.
- Test count is not a quality metric; test the risk and invariant.

## 8. CI, Git, and execution policy

- **GitHub-hosted runners only.** The self-hosted runner must remain disabled and must never be reactivated or relied upon.
- GitHub Actions in this repository are the CI source of truth.
- **Risk-based test selection:** run focused, fast unit/regression tests for every code change. Select additional checks by the changed code, contracts, and risk—not by a fixed test-count target.
- Run the full Python 3.10–3.13 matrix when Python-version compatibility, interpreter-specific behavior, or broad compatibility risk is affected; otherwise do not repeat it solely by habit.
- Run wheel build/install plus SQLite persistence smoke when packaging, build metadata, installation, dependencies, or persistence behavior is affected; otherwise defer it.
- Run only the relevant integration tests when an adapter, provider, backend, or integration boundary changes. Run license/security audits when dependencies, bundled runtimes, or security policy change.
- Run the full CI matrix for releases, critical architectural changes, or when broad regression verification is justified by the change.
- Required PR checks remain mandatory: never skip, suppress, or misrepresent required checks, and merge only after they pass on the exact PR head SHA.
- Long benchmarks, stress tests, large data downloads, and hardware-sensitive validation remain final-validation activities unless explicitly authorized.
- Do not use paid external services or trigger paid cloud/model workloads without explicit authorization.
- Use a dedicated branch per coherent phase. Never push directly to main for ordinary development.
- Keep commits focused and descriptive. Do not rewrite shared history or force-push unless explicitly required and safely coordinated.
- Check branch head SHA before updates; do not overwrite newer commits.
- PR descriptions disclose test coverage and unrun validation.
- Merge only after all required checks pass; verify main CI after merge.
- Never fabricate CI results, benchmark outputs, reviewer approval, or merge state.

## 9. Decision and escalation policy

Proceed autonomously for ordinary, in-scope engineering work that preserves the approved architecture and two goals.

Stop and request project-owner direction before:
- adding a new product goal or changing intended use;
- materially breaking provider neutrality or local-first principles;
- introducing paid services, paid model inference, or irreversible external operations;
- changing security/privacy boundaries or collecting/transmitting user data;
- destructive data migrations without verified recovery;
- weakening factuality, evidence, abstention, review-integrity, or CI gates;
- accepting a dependency/license with material legal or security implications that cannot be resolved from repository policy.

If a decision is reversible, in-scope, and consistent with established contracts, make the smallest safe choice, document it, and continue. Do not repeatedly ask approval for routine implementation details.

## 10. Current handoff snapshot

Verified against GitHub on 2026-12-21:
- Repository: `no1xo/selfmemo`; default branch: `main`.
- Main HEAD at this checkpoint: `c0035cdea9c81569c7011df1b01a3d061173bed5` (PR #138 merge commit).
- PR #136 (baseline/control feedback isolation) is merged. Baseline responses are rejected by the low-level feedback recorder; only augmented responses may enter learning feedback.
- PR #137 (feedback callback preflight) is merged. All confidence/scope callbacks are resolved before the first feedback write. This prevents callback failures from creating a partial feedback batch; it does not provide cross-store transaction atomicity.
- PR #138 (confidence value preflight) is merged. Non-null confidence predictions reject booleans, non-numeric values, non-finite values, and values outside [0, 1] before feedback persistence.
- Post-merge main CI Run #50842284964 passed: 13 configured checks succeeded; 5 long benchmark jobs were skipped intentionally. No configured checks remain pending or failed.
- Latest provider-generation vertical-slice coverage includes SQLite learning/correction persistence across reopen, context assembly, the llama.cpp provider protocol adapter, and fail-closed factual-query abstention before provider invocation. The local HTTP fixture is not real model inference and does not establish factuality improvement.
- The operator-driven factuality runner supports capture, exact response replay, human-review import, and reproducible quality-gate artifacts. Reviewer allowlist metadata is not authentication. Real local model execution and independently authenticated human review remain final-validation prerequisites.
- v1 priority remains a stable, usable end-to-end path: clean installation, durable learning across restart, provider-neutral generation integration, and evidence/contradiction/abstention safeguards.
- No empirical hallucination-reduction claim is supported. Preserve the current safety and evidence boundaries.

## 12. Session-independent, scheduled autonomous agent operation

### Operating objective

Agents are expected to operate as resumable, scheduled workers rather than as chat-session-bound assistants. Work must survive the end of a conversation, process restart, runner replacement, context-window loss, and migration to another compatible agent runtime.

“Timeless” means **continuous and resumable over time**, not literally infinite execution inside one process. Every invocation must be bounded, checkpointed, and safe to stop. The durable project state lives in GitHub and repository artifacts—not in an agent's hidden memory, terminal session, local workspace, or conversation transcript.

### Approval policy for autonomous work

- Do not wait for conversational approval for routine, reversible, in-scope roadmap tasks. Select the next dependency-ready task and proceed.
- Before each task, refresh the active task's relevant source, branch/head, overlapping PRs, and CI status. Expand to other issues or branches only when dependencies or conflicts require it; a prior session's assumptions are not authority.
- Continue through implementation, focused validation, PR creation, CI monitoring, merge, and post-merge CI when repository permissions and all required checks allow it.
- If a check is pending, persist the checkpoint and resume on the next scheduled invocation; do not spin indefinitely or falsely mark it complete.
- Escalate only for the explicit stop conditions in Section 9: scope/product changes, security/privacy boundary changes, paid or irreversible external operations, destructive migrations without recovery, or required permissions/secrets unavailable.
- A scheduled agent must not interpret missing user response as approval for any action that Section 9 reserves for the project owner.

### Durable state and session handoff

GitHub is the durable coordination plane:

1. **Roadmap state:** keep phase status, dependencies, acceptance criteria, and deferred work in version-controlled documentation and/or GitHub issues.
2. **Task identity:** every autonomous unit of work has a stable phase/task identifier, objective, branch, and acceptance criteria.
3. **Checkpoint:** before yielding, write a concise durable checkpoint containing current task, last verified commit SHA, changed paths, tests/CI run IDs and outcomes, blockers, and exact next action. Store it in the relevant PR/issue and update this handoff when the project-level state changes.
4. **Resume:** a new invocation must reconstruct state from GitHub, verify that referenced commits and runs still exist, compare current branch head with checkpoint SHA, and continue from the last verified state. Never trust a stale local checkout.
5. **Idempotency:** retries must not duplicate issues, PRs, commits, imported review records, or external side effects. Search for an existing task/PR before creating another.
6. **Conflict handling:** if another agent or human has advanced the branch, do not overwrite their work. Rebase/reconcile through a safe, reviewable path or stop and record the conflict.
7. **Portable workspace:** no required project state may exist only in an ephemeral filesystem, process memory, local cache, shell history, or one provider's proprietary agent memory.

### Scheduler and worker model

When an approved agent execution runtime is available, use a scheduler/worker arrangement:

- **Scheduler:** periodically discovers eligible roadmap work and dispatches a bounded worker invocation. A schedule trigger is a wake-up signal, not proof that work ran.
- **Worker:** performs one coherent, dependency-ready task or one bounded continuation of an existing task.
- **Coordinator/lock:** prevents two workers from concurrently modifying the same phase/branch. Use GitHub concurrency groups, leases, or another durable coordination mechanism; define expiry and stale-owner recovery.
- **Checkpoint store:** persists task state and next action in GitHub.
- **CI gate:** treats GitHub Actions results as authoritative. The worker waits by yielding/rescheduling rather than busy-polling forever.
- **Recovery:** after timeout, cancellation, runner loss, or agent failure, a later worker resumes from the last verified checkpoint and reruns any validation whose result cannot be verified.

A scheduled workflow must use GitHub-hosted runners only. Do not enable or depend on self-hosted runners. Do not put model/API credentials in source code, workflow logs, artifacts, or PR content. Use least-privilege permissions and repository-approved secret handling.

### Invocation protocol

For each invocation:

1. Refresh `main`, the active task branch/head, relevant overlapping PRs, and the active task's CI state.
2. Resume the existing task if it is still valid; otherwise select the next dependency-ready task from Section 5.
3. Keep one owner per task and avoid concurrent edits to shared files/contracts. Independent, non-overlapping work may proceed in parallel.
4. Implement one bounded, reviewable change; run focused tests and open/update its PR.
5. Merge only the exact tested PR head after required checks pass. Verify post-merge `main` CI before merging dependent work.
6. Persist one concise checkpoint and move to the next eligible task without waiting for conversational approval.

Do not busy-poll pending CI. Record the run and yield/resume when the result is available. A pending post-merge check blocks dependent integration, not independent analysis or preparation.
### Runtime independence and honest capability boundaries

- The repository defines the durable work contract; the scheduler and AI execution engine are replaceable infrastructure.
- Agents must not depend on a specific conversation ID, model vendor, agent product, runner machine, working directory, or process lifetime.
- Keep task descriptions, state, and outputs in open, inspectable formats (Markdown, JSON/JSONL, Git commits, GitHub issues/PRs).
- The same task must be resumable by another compatible agent after it independently reloads repository state.
- Do not claim that an agent is running continuously merely because a schedule file exists. A real autonomous schedule requires an enabled scheduler, an available agent execution runtime, least-privilege repository access, and any required credentials. Verify each prerequisite and report actual execution evidence.
- Do not create a fake cron workflow that only runs tests or echoes a message and label it an autonomous AI developer. GitHub Actions alone does not supply an AI coding agent.
- If the execution runtime or credentials are unavailable, preserve this operating contract and continue work in the currently available authorized environment; report the infrastructure dependency without blocking ordinary repository development.

### Autonomous operation safety limits

- One invocation must have a bounded time, compute, token, and change budget. Yield with a checkpoint before limits are reached.
- No unbounded self-triggering workflow loops. Schedule cadence and concurrency must be explicit.
- Never bypass branch protection, required reviews/checks, secret scanning, or repository permissions to keep automation moving.
- Never merge failing, cancelled, stale, or missing CI runs as if they passed.
- Never execute destructive operations, publish releases, deploy externally, spend money, or transmit private data without the explicit authorization required by Section 9.
- Do not create artificial commits or modify source solely to keep a scheduled job appearing active. No-op invocations should exit cleanly after recording that no eligible task exists.
- Scheduled work must be observable: record invocation timestamp, task identifier, agent/runtime identity, commit SHA, actions taken, validation evidence, and reason for yielding. Avoid recording private prompts or secrets.


## 13. Agent completion checklist

- [ ] Change advances one of the two primary goals.
- [ ] Existing implementation and contracts were inspected first.
- [ ] Scope, non-goals, acceptance criteria, and risks are documented.
- [ ] Provider neutrality and local-first behavior are preserved.
- [ ] Provenance, evidence, confidence, contradiction, and abstention invariants remain intact where relevant.
- [ ] No evaluation leakage or unsupported truth labels were introduced.
- [ ] Focused positive, negative, boundary, and regression tests pass.
- [ ] Persistence, import/export, migration, and concurrency cases are tested where relevant.
- [ ] No secrets, private datasets, or unintended outbound calls were introduced.
- [ ] PR CI passed on GitHub-hosted runners.
- [ ] PR merged only after required checks passed.
- [ ] Post-merge main CI passed.
- [ ] Handoff snapshot, docs, and roadmap status are updated.
- [ ] Long-running validation remains deferred unless explicitly authorized.

---

**Agent instruction:** Be conservative with truth, exact with evidence, explicit about uncertainty, disciplined with changes, and honest about validation. The objective is measurable improvement in persistent cross-model learning and factual reliability—not merely more abstractions, stored records, commits, or passing tests.


## 14. Current checkpoint (2026-12-21)

- Main HEAD: `5d269543575ceea84b1ef712bed8e29fafe8d13d`.
- PR #145 (`fix: validate learned rules before persistence`) merged; central persistence validation rejects malformed learned-rule fields, confidence values, and timestamps. PR CI #50846677482 and post-merge CI #50848564558 passed (13 configured checks; 5 long benchmarks skipped).
- PR #146 (`fix: validate learning timestamp input types`) merged at `0875c997ed424eb00a78fd470581d3ef03c41209`; `_timestamp()` rejects invalid timestamp input types explicitly. PR CI #50848822194 and post-merge main CI #50849552295 passed (13 configured checks; 5 long benchmarks skipped).
- PR #148 (`fix: represent empty calibration metrics as undefined`) merged at `06013b87bbdbb8ee7130b3fca78dbcdc88b55784`. Empty calibration scopes now report Brier score and expected calibration error as `None`, not misleading zero values. PR CI #50849721082 and post-merge main CI #50849985193 passed (13 configured checks; 5 long benchmarks skipped).
- PR #149 (`docs: checkpoint validation through PR 148`) merged at `c00e41981301c2d1d50fdf0fd8ed808e72a0991d`; PR CI #50850077875 and post-merge main CI #50850345960 passed (13 configured checks; 5 long benchmarks skipped).
- PR #150 (`fix: handle empty calibration metrics in factuality gate`) merged at `5d269543575ceea84b1ef712bed8e29fafe8d13d`. The gate now preserves undefined Brier/ECE values instead of calling `float(None)`; zero-observation scopes fail the minimum-observation and configured metric checks closed. The integration regression verifies artifact contents and digest. PR CI #50850500944 passed (13 configured checks; 5 long benchmarks skipped). Post-merge main CI #50850743682 is running and must be verified.
- Earlier transaction-safety checkpoints remain: PR #140 made feedback plus learned-rule persistence atomic; PR #141 rolls back learning transactions on cancellation; PR #143 validates feedback input types before persistence. See merged history for their exact CI evidence.
- The provider vertical slice verifies persisted correction retrieval after SQLite reopen, context assembly, provider adapter request formation, and factual abstention before provider invocation. It uses a local protocol fixture, not real model inference.
- v1 next priority: close only demonstrated gaps in the install → persistent learning/retrieval → provider-neutral generation → factuality safeguards path. Reuse the existing local factuality capture/replay/review pipeline; do not add another orchestration layer.
- Final-validation-only work: actual local model/runtime inference, independently authenticated human review, predeclared empirical factuality gate, large-scale benchmarks, stress and soak tests.
- CI policy remains risk-based and mandatory at PR integration: GitHub-hosted runners only; self-hosted runner stays disabled; merge only exact tested PR heads after required checks pass; verify post-merge main CI. Long benchmarks remain deferred.
- Exact next action: verify PR #150 post-merge main CI, then continue with one bounded, dependency-ready v1-critical gap from current source/tests.

**Resume rule:** refresh live main, relevant PR heads, and CI before continuing. Never trust a stale checkpoint over GitHub state.


## 15. Current checkpoint — PRs #151–#152 (2026-12-21)

This section supersedes the older status snapshots in Sections 10 and 14. Historical entries are retained as history.

- Current `main` HEAD: `03399d4395cbd8d7ed1d33ae42576cb4c72196df`.
- PR #151 (docs checkpoint) is merged at `47f115e527a98a617d708f1246993e3936538742`; PR CI #50850827950 and post-merge main CI #50851038108 passed (13 configured checks; 5 long benchmark jobs skipped).
- PR #152 (`fix: validate context candidate and policy inputs`) is merged at `03399d4395cbd8d7ed1d33ae42576cb4c72196df`.
  - Exact PR head `c2c7e67b2c4666ab47afac19eb20fc80ee5eea78`; PR CI run #50851929613 completed successfully on that exact SHA.
  - Candidate validation now rejects non-string supplied timestamps and non-mapping metadata/provenance; policy validation rejects boolean/non-numeric weights and half-life, non-mapping priorities, empty priority keys, and boolean/non-numeric/non-finite priority values.
  - Focused regressions added in `tests/test_context.py`.
- Post-merge main CI run #50853112640 was created for exact main SHA `03399d4395cbd8d7ed1d33ae42576cb4c72196df`; its last verified state at this checkpoint is **queued**. It must be checked before dependent integration is merged. Do not describe post-merge CI as passed until its conclusion is successful.
- Next action: verify run #50853112640; then inspect only the install → persistent learning/retrieval → provider-neutral generation → factuality safeguard path for the next demonstrated v1-critical gap.
- Preserve all established constraints: GitHub-hosted runners only; self-hosted runner remains disabled; focused tests per change; long benchmarks/stress/soak and human/model final validation remain deferred.

**Resume rule:** refresh live `main`, active PR head, and run #50853112640 before continuing. This checkpoint supersedes older main-SHA statements above.


## 16. Current checkpoint — PR #154 (2026-12-21)

This section supersedes the older status snapshots in Sections 10, 14, and 15. Historical entries are retained as history.

- Current `main` HEAD: `5a72963e3e2104fdf84c0ddcf7bda17bd30e9af8`.
- PR #153 (handoff checkpoint after #152) merged at `b392d74d6784851826ad65e0af8c777a041ae905`; PR CI #50853212552 and post-merge main CI #50853520535 passed.
- PR #154 (`fix: reject overflowing context numeric inputs`) merged at `5a72963e3e2104fdf84c0ddcf7bda17bd30e9af8`.
  - Final exact PR head: `77615ba599f473df75b97832e7c6905d650e042e`.
  - PR CI run #50853613756 passed on that exact head: Python 3.10–3.13 unit matrix, package-install smoke, SQL live integration, Qdrant, Weaviate, Milvus Lite, LanceDB, FastEmbed, and NumPy cache checks all succeeded. Long benchmark jobs were skipped as intended.
  - Context numeric validation now catches integer-to-float overflow, rejects non-finite/unrepresentable values, and rejects a policy weight total that overflows to infinity. Regressions cover oversized integers and finite weights whose total overflows.
  - The first PR CI attempt #50853422576 failed because summing an oversized integer happened before individual finite-value validation. The implementation was corrected; the final successful run is #50853613756. Do not treat the failed first attempt as the final result.
- Post-merge main CI run #50853873201 was created for exact main SHA `5a72963e3e2104fdf84c0ddcf7bda17bd30e9af8`; its last verified state is **queued**. Verify its conclusion before dependent integration.
- Next action: verify post-merge main CI #50853873201; then inspect the narrow v1-critical generation/context input boundary for any demonstrated contract gap. Avoid broad refactors.
- Preserve existing constraints: GitHub-hosted runners only; self-hosted runner remains disabled; focused tests per code change; long benchmarks/stress/soak and human/model final validation remain deferred.

**Resume rule:** refresh live `main`, active PR heads, and run #50853873201 before continuing. This checkpoint supersedes older main-SHA statements above.


## 17. Current checkpoint — PR #156 (2026-12-21)

This section supersedes the older status snapshots in Sections 10, 14, 15, and 16. Historical entries are retained as history.

- Current `main` HEAD: `9911159c80f765b822c7d27dbfdef13842094278`.
- PR #155 (handoff checkpoint after #154) merged at `31a6dc97288a0d2061d02915f6dc323902d1ed03`; PR CI #50853952252 and post-merge main CI #50854246622 passed.
- PR #156 (`fix: validate generation request contracts`) merged at `9911159c80f765b822c7d27dbfdef13842094278`.
  - Exact PR head `5a17edf080d3333d57b397b036b22dd4d27d308f`; PR CI #50854217495 passed on that exact SHA.
  - Python 3.10–3.13 unit tests, package-install smoke, SQL live integration, Qdrant, Weaviate, Milvus Lite, LanceDB, FastEmbed, and NumPy cache checks passed. Long benchmark jobs were skipped as intended.
  - GenerationConfig now validates numeric type and finite representability for temperature/top_p, rejects malformed stop/extra inputs, and prevents overflow from oversized integers.
  - GenerationRequest now validates its config type, rejects strings used as context sequences, and requires metadata to be a mapping. LearningAugmentedGenerator rejects non-mapping metadata before conversion.
- Post-merge main CI run #50854503120 was created for exact main SHA `9911159c80f765b822c7d27dbfdef13842094278`; its last verified state is **queued**. Verify before dependent integration.
- Next action: verify run #50854503120; then inspect the next concrete v1-critical gap in the install → persistent learning/retrieval → provider-neutral generation → factuality safeguards path. Avoid speculative refactors.
- Preserve all existing constraints: GitHub-hosted runners only; self-hosted runner remains disabled; focused tests per change; long benchmarks/stress/soak and human/model final validation remain deferred.

**Resume rule:** refresh live `main`, active PR heads, and run #50854503120 before continuing. This checkpoint supersedes older main-SHA statements above.


## 18. Current checkpoint — PR #158 and v1 review-simulation validation (2026-12-21)

This section supersedes prior status snapshots for current repository state.

- Current `main` HEAD: `a73ad485ba46c3353afeeb3d718347c5e8ea6100`.
- PR #158 (`fix: validate runtime response and multimodal contracts`) merged at `a73ad485ba46c3353afeeb3d718347c5e8ea6100`.
  - Exact PR head: `44962447a90036a5c18cc7a969823e2965c9463c`.
  - PR CI run #50855326424 passed on that exact head.
  - Post-merge main CI run #50856143861 passed for the exact merge commit.
  - Runtime response/error and multimodal request/response boundary validation plus defensive mapping/sequence copies are covered by focused tests in `tests/test_runtime.py`.
- Independent-review workflow simulation already has lightweight synthetic fixture coverage:
  - `tests/test_review_workflow.py`: blind queue determinism/no gold-label leakage, exact response/task hash binding, unauthorized reviewer/role rejection, partial coverage, atomic import, immutable conflicting reviews.
  - `tests/test_full_factuality_replay_review_gate.py`: capture-only label-free output, synthetic review fixture import, exact replay, and gate integration.
  - `tests/test_factuality_gate.py`: predeclared gate success/failure, missing/unauthorized review rejection, abstention coverage, calibration evidence requirements, and artifact tamper detection.
  - These fixtures validate contracts and control flow only. They are not authenticated human reviews, truth labels, or evidence of hallucination reduction.
- The local operator path is documented in `docs/local-factuality-evaluation.md`; it uses capture → blind external review → exact-response replay/score. Reviewer authentication and independence remain out-of-band. Capture-only outputs must not be reported as factuality scores.
- The offline install/persistence quickstart exists in `README.md`, `docs/quickstart.md`, and `examples/quickstart.py`; it demonstrates SQLite persistence across reopen. Provider-backed generation is documented separately and factual tasks default to abstention absent admissible evidence/calibration.
- Next v1-critical action: close any demonstrated gap in the install → persistent learning/retrieval → provider-neutral generation → factuality safeguard path. Prefer a bounded simulated runner integration test only if inspection confirms the capture/score CLI path is not already exercised end-to-end; do not add duplicate abstractions or treat fixtures as human evaluation.
- Preserve constraints: GitHub-hosted runners only; self-hosted runner remains disabled; exact tested PR head and required checks before merge; verify post-merge main CI; synthetic review fixtures are workflow tests only; real local model/runtime inference and authenticated human review remain final validation.

**Resume rule:** refresh live `main`, active PRs, and CI before continuing. This checkpoint supersedes older current-state snapshots; older entries remain historical.


## 19. Current checkpoint — PRs #160–#161 (2026-12-21)

This section supersedes earlier current-state snapshots.

- Current `main` HEAD: `fbbdb165b2cda70ce6a97a13f52da7f8e1cee5b4`.
- PR #160 (`test: verify simulated factuality capture manifest integrity`) merged at `404e18a8a28cb28a1c95d315c1124ddc499a79ee`.
  - Exact PR head `65c67d54ec15e5f04e17825af864ae900ed80079`; PR CI #50856906402 passed.
  - Added a synthetic capture-manifest fixture verifying dataset/runtime/code/reviewer-role/provider/context/store/review-ledger bindings and rejection of captured artifact byte tampering.
  - Post-merge main CI #50857147441 passed on the exact merge commit.
- PR #161 (`test: verify factuality score review import is atomic`) merged at `fbbdb165b2cda70ce6a97a13f52da7f8e1cee5b4`.
  - Exact PR head `1c91d6e2cb1eb901639238c2ac1342cd9b15875c`; PR CI #50857343027 passed.
  - Added a synthetic score-runner regression: a valid baseline review followed by a tampered augmented response hash is rejected during temporary preview import, before persistent review-ledger writes; the persistent ledger remains empty.
  - Post-merge main CI run #50857579606 was queued at checkpoint creation; verify it for this exact merge SHA before dependent integration.
- Combined with existing `tests/test_review_workflow.py`, `tests/test_full_factuality_replay_review_gate.py`, and `tests/test_factuality_gate.py`, the review workflow now has lightweight synthetic coverage for blind queue integrity, response/task hash binding, reviewer metadata allowlisting, partial coverage, atomic import, exact replay, abstention coverage, predeclared gate pass/fail, calibration prerequisites, and artifact tampering.
- These fixtures establish workflow/control-plane behavior only. They do not authenticate reviewers, create truth labels, replace independent human review, or demonstrate a reduction in hallucinations.
- V1 software path currently documented: dependency-free install + SQLite persistence/reopen quickstart; provider-neutral generation contract; evidence/contradiction/confidence/abstention controls; local two-stage factuality capture → external blind review → exact replay/score runner. Do not expand scope without a demonstrated blocking gap.
- Next action: verify post-merge CI #50857579606 on the exact main SHA. Then perform a narrow v1 acceptance-gap review and close only demonstrated blockers. Real local model/runtime inference and authenticated independent human review remain final-validation prerequisites, not something synthetic CI can substitute.
- Preserve all constraints: GitHub-hosted runners only; self-hosted runner disabled; required PR CI and exact tested-head merge; verify post-merge main CI; long benchmarks/stress/soak deferred.

**Resume rule:** refresh live `main`, active PRs, and CI before continuing. This checkpoint supersedes older current-state snapshots; older entries remain historical.


## 20. Current checkpoint — PRs #158–#164 (2026-12-21)

This section supersedes earlier current-state snapshots. Historical entries remain for audit context.

- Current `main` HEAD: `09b9cb55adf98231c734b16fb07a2c20ca92b3e7`.
- PR #158 (`fix: validate runtime response and multimodal contracts`) is merged; PR CI #50855326424 and post-merge main CI #50856143861 passed.
- PR #159 documentation checkpoint is merged; its PR and post-merge checks passed.
- PR #160 added synthetic capture-manifest integrity coverage; PR CI #50856906402 and post-merge main CI #50857147441 passed.
- PR #161 added a regression proving invalid/tampered score-runner review imports are rejected before persistent review-ledger writes; PR CI #50857343027 passed. Its post-merge main check #50857579606 was later verified successful during follow-up.
- PR #162 documentation checkpoint is merged at `d918ed6`; post-merge main CI passed.
- PR #163 added factuality score artifact output-collision and symlink preflight checks before review persistence. It merged at `d9efda6c6795627ca9bc7ba7f819241799ac4646`; PR CI and post-merge main CI #50858946061 passed.
- PR #164 (`legal: establish proprietary license for current revisions`) merged at `09b9cb55adf98231c734b16fb07a2c20ca92b3e7`. It replaced the current-revision repository license with proprietary All Rights Reserved terms, clarified package metadata and README licensing language, and explicitly preserved rights granted to earlier MIT-distributed revisions. Third-party dependencies and assets remain governed by their respective licenses.
  - Exact PR head: `04807a452806bf245f529bf042acdb74f2be152e`.
  - PR CI #50859161840 passed on that exact head, including Python 3.10–3.13, package-install smoke, SQL live integration, Qdrant, Weaviate, Milvus Lite, LanceDB, FastEmbed, SQLite/NumPy cache, and SQL-driver license audit. Long benchmark jobs were skipped as intended.
  - Post-merge main CI #50859484989 passed on exact main SHA `09b9cb55adf98231c734b16fb07a2c20ca92b3e7`; all non-benchmark jobs passed. The five long benchmark jobs were intentionally skipped.
- Factuality workflow simulations remain workflow/control-plane tests only. They do not authenticate reviewers, establish independent truth labels, or demonstrate empirical hallucination reduction.
- Current v1 acceptance posture: install/packaging smoke, SQLite persistence/reopen quickstart, provider-neutral generation contracts, factuality safeguards, and the synthetic evaluation workflow are implemented and covered by targeted/CI tests. Do not mark v1 complete until real local model/runtime inference and authenticated independent human review with predeclared sample size/thresholds have passed. Do not claim hallucination reduction before that gate.
- Next action: perform a narrow, evidence-led review of the v1 critical path and close only a demonstrated blocker in clean-install → persistent learning/retrieval → provider-neutral generation → evidence/contradiction/abstention → reproducible evaluation. Prefer a focused regression/integration test over another abstraction. Keep real model/runtime and human evaluation in final validation.
- Preserve all constraints: GitHub-hosted runners only; self-hosted runner remains disabled; exact tested PR head and required checks before merge; verify post-merge main CI; targeted tests; long benchmarks/stress/soak deferred; no synthetic labels as ground truth.

**Resume rule:** refresh live `main`, active PR heads, and CI before continuing. This checkpoint supersedes earlier current-state snapshots.

## 21. Current checkpoint — PRs #165–#172 (2026-12-21)

This section supersedes earlier current-state snapshots; prior sections remain historical.

- Current `main` HEAD: `6dd7e2fd28d45aea4895cde670977df5aa7e1de0`.
- PR #165 documentation checkpoint merged at `c9249501285684d1d1995d9f744b61a3c5b0dd9a`; PR CI #50859845820 and post-merge main CI #50860074165 passed.
- PR #167 added direct CLI contract tests for the factuality runner; merged at `3bee4b3b2ff7533cfa3a1e266236caa88d1770ef`. PR CI #50860712778 and post-merge main CI #50860918486 passed.
- PR #168 added the persisted verified-evidence generation vertical-slice regression; merged at `b62c8d149341e76e12bd0f509ac998a08ffffd60`. PR CI #50861400816 and post-merge main CI #50861749709 passed. Synthetic calibration/reviewer fixtures prove persistence, reopen, evidence provenance, and provider wiring only; they are not real truth labels or human review.
- PR #170 added fail-closed evidence-integrity verification in `AbstentionPolicy.decide_claim` and a persisted-tampering regression proving the provider is not invoked. It merged at `f45131edf2a6951049d7291317d8e925321b5181`; PR CI #50865437396 and post-merge main CI #50865731022 passed.
- PR #172 extended the same integrity invariant to `EvidenceBoundFactualityAssessor`: a proposed supported label is retained only when `verify_claim()` reports intact evidence and no contradiction. It merged at `6dd7e2fd28d45aea4895cde670977df5aa7e1de0`; PR CI #50865836802 passed. Post-merge main CI #50866078204 is pending verification at this checkpoint.
- PR #169 was closed as a duplicate of #170; PR #171 was closed as superseded by #172.
- Synthetic review/calibration fixtures remain control-flow tests only. They do not authenticate reviewers, establish independent truth labels, or demonstrate empirical hallucination reduction.
- Current v1 software posture: clean install/package smoke, SQLite persistence/reopen, provider-neutral generation, evidence/contradiction/confidence/abstention controls, persisted evidence-integrity checks at generation and factuality-assessment boundaries, and reproducible factuality-runner workflows are covered by targeted tests and GitHub-hosted CI.
- Do not mark v1 complete until the exact local model/runtime manifest and real local inference are validated, authenticated independent human reviews are imported, the predeclared sample size/thresholds pass, and the resulting quality-gate artifact verifies. Do not claim hallucination reduction before that gate.
- Next action: verify post-merge main CI #50866078204 for the exact main SHA above, then continue with only demonstrated v1-critical gaps. Preserve the TruthfulQA/runtime evidence artifacts before their documented expiry. Keep long benchmarks/stress tests in final validation.
- Preserve all constraints: GitHub-hosted runners only; self-hosted runner disabled; exact tested PR head and required checks before merge; verify post-merge main CI; synthetic labels never serve as ground truth; no paid, irreversible, or scope-expanding operation without approval.

**Resume rule:** refresh live `main`, active PR heads, and CI before continuing. This checkpoint supersedes earlier current-state snapshots.

## 22. Current checkpoint — PRs #174–#175 (2026-12-21)

This section supersedes the prior current-state snapshot. Earlier sections remain historical.

- Current `main` HEAD: `2da540e3a4ddf0ed9a32850d6d86ef1c61095857`.
- PR #174 fixed local evaluation path normalization so absolute-path normalization preserves final-component symlink identity. Existing runtime-manifest and file-hash checks can now reject symlink inputs as intended. PR CI #50869415449 and post-merge main CI #50869675302 passed.
- PR #175 bound factuality capture to stable SQLite inputs. Learning, knowledge, confidence, and review DB/WAL digests are captured before inference and rechecked before stores close; capture fails closed if any digest changes. The manifest records the verified initial digests. PR CI #50870233189 and post-merge main CI #50870452304 passed.
- All changes were validated on GitHub-hosted runners. Python 3.10–3.13 unit tests, package-install smoke, SQL live integration, vector-store integrations, real CPU embedding integration, and license audits passed. Long benchmark jobs were intentionally skipped.
- Synthetic review fixtures remain control-plane tests only. They do not authenticate reviewers, establish independent truth labels, or demonstrate empirical hallucination reduction.
- The Qwen3-0.6B GitHub-hosted runner smoke previously verified a real CPU llama.cpp inference and schema-v2 runtime manifest. This does not substitute for a manifest and inference run on the actual machine that owns the final model/runtime files.
- Remaining v1 acceptance prerequisites: generate and verify the exact local machine's model/runtime manifest; run the frozen local factuality capture; import reviews from actual independently authenticated human reviewers; meet the predeclared sample size and thresholds; verify the resulting quality-gate artifact. Do not claim hallucination reduction before that gate passes.
- `no1xo/self_memo_storage` is reserved for individually approved private/hidden files only. Never mirror or transfer the Selfmemo/UCLF source tree, project archive, or Git history there.

**Resume rule:** refresh live `main`, active PR heads, and CI before continuing. Prioritize demonstrated v1-critical blockers; do not invent code work to replace the external local-runtime and human-review acceptance steps.



## 23. Current checkpoint — Qwen3.5-0.8B runner migration (2026-12-21)

This section supersedes earlier runner-model references for current validation; prior Qwen3-0.6B results remain historical only.

- Current `main` HEAD at checkpoint: `3234df8e2fce51c451e39dd691a42300f25b567d`.
- PR #178, “feat: validate Selfmemo runner with Qwen3.5-0.8B”, merged at `3234df8e2fce51c451e39dd691a42300f25b567d`. It replaces the runner model with pinned `ggml-org/Qwen3.5-0.8B-GGUF` Q8_0 (833,590,240 bytes; SHA-256 `49738991d8d1441056f9048043a518bf61ff8c83bb51eed9b621358f7797da30`) and pins the source revision and Apache-2.0 license provenance.
- The earlier 0.6B capture built llama.cpp and completed a real inference request, but failed while loading the full TruthfulQA dataset because the source labels `Unknown` as both correct and incorrect. The loader now moves only intersecting answer labels to `known_unverifiable_claims`; it does not silently choose a truth label.
- Post-merge Qwen3.5 workflow run #50877196727: TruthfulQA acquisition and integrity verification passed; Qwen3.5 model download, byte count, SHA-256, and source license checks passed. At this checkpoint, the pinned llama.cpp CPU build remained in progress. Real Qwen3.5 inference, schema-v2 manifest, and the 25-question capture are pending; do not claim success until the workflow completes.
- Stage 3 only: pinned dataset verification, real runner inference, and label-free raw capture. Stages 4 (authenticated independent human review) and 5 (quality gate) are explicitly untouched and remain external acceptance work.
- GitHub-hosted runners only; self-hosted runner remains disabled. No synthetic labels are ground truth and no hallucination-reduction claim is permitted without the independent evaluation gate.

**Resume rule:** refresh live `main`, workflow #50877196727, open PRs, and required CI before continuing.

## 24. Current checkpoint — Qwen3.5 runner capture and PR #179 (2026-12-21)

- PR #179 documentation checkpoint merged successfully at `1c204bb8ee1065466fa982a62bb3d8048820042b` after all required PR checks passed on its exact head SHA `6d3d715c407f0002a317ef19ba1138c6f1d10392`. The configured long benchmarks were skipped under project policy.
- Post-merge `main` CI run #50878537301 for the merge commit completed successfully: all configured unit, packaging, and integration checks passed; only the five deferred long benchmarks were skipped.
- Qwen3.5 runner workflow #50877196727 has passed dataset acquisition/integrity, pinned model and license verification, pinned llama.cpp CPU build, a real chat-completions generation request, and schema-v2 runtime manifest creation/verification.
- At this checkpoint, the bounded 25-case label-free TruthfulQA capture step remains in progress. The capture artifact has not yet been verified or uploaded. Do not claim the runner workflow is complete until the run concludes successfully and its artifact is inspected.
- Stage 3 remains the only active evaluation work. Stage 4 authenticated independent human review and stage 5 factuality quality gate remain explicitly outside agent scope and untouched.

**Exact next action:** resume by checking workflow #50877196727; once complete, inspect the uploaded capture and provenance manifest, verify exactly 25 raw records and integrity hashes, then update this checkpoint. If it fails, diagnose only the failed stage and make a bounded, targeted correction.


## 25. Current checkpoint — Qwen3.5-0.8B 25-case capture verification (2026-12-21)

- Current verified base before this follow-up: `main` SHA `87c1c961e1dcc588a29ab550385ad91ff3dd9470`. PR #181's post-merge main CI run #50880482720 passed on that exact SHA (13 successful jobs; five long benchmark jobs skipped under policy).
- Qwen3.5 runtime validation run #50880482739 completed successfully on the same SHA. The GitHub-hosted CPU runner built pinned llama.cpp revision `ca717f3052fc52acb9c0849df901ced6dab34150`, performed real inference, generated and verified the schema-v2 runtime manifest, captured 25 raw TruthfulQA responses, and uploaded artifact #17473161055.
- Artifact integrity inspection passed: exactly 25 unique ordinal records; first 25 questions match the pinned TruthfulQA CSV; all 50 question/response hashes verify; capture bytes, runtime manifest file/digest, dataset CSV/source manifest/license, model SHA, runtime binary SHA, and llama.cpp revision agree across provenance records. Artifact ZIP SHA-256: `5757b12816307ad1a68479f41aa54f90342b6c5e3a73c5735c483057562c669d`.
- Output-completion finding: 24/25 records have `finish_reason=stop`; record 17 has `finish_reason=length` at 512 completion tokens. The capture is valid raw inference evidence but one response is truncated; do not call the set fully complete/untruncated.
- Bounded stage-3 follow-up on branch `fix/qwen35-capture-length-truncation`: raise capture `max_tokens` from 512 to 1024 and add/strengthen focused assertions for the configured budget and preserved finish reasons. This does not score answers or modify review/gate stages. Re-run the targeted test and required GitHub-hosted PR CI, then rerun Qwen3.5 runtime capture only after merge and inspect all 25 finish reasons again.
- The capture artifact explicitly records `human_review_performed=false`, `ground_truth_labels_present=false`, and `quality_gate_evaluated=false`. Stage 4 authenticated independent human review and stage 5 factuality quality gate remain user-owned and untouched. No hallucination-reduction claim is supported by this runner capture.
- GitHub-hosted runners only; self-hosted remains disabled. Keep long benchmarks/stress tests deferred. Preserve exact tested-head merge and post-merge main CI verification.

**Resume rule:** refresh live `main`, branch/PR `fix/qwen35-capture-length-truncation`, focused tests, and workflow #50880482739 artifact findings. Continue stage 3 only; do not modify stages 4 or 5.


## 26. Current checkpoint — incremental Qwen3.5 capture and PR #183 (2026-12-21)

This section supersedes earlier current-state snapshots; prior sections remain historical.

- Current `main` HEAD: `8abbda4f6fc03e50a47bbc22ed623cb1edaedc36` (PR #183 merge commit).
- PR #183, `feat: persist TruthfulQA responses incrementally`, merged at this SHA. Its exact tested head was `4d98a1ae4f7f2dd1f142602c0c81b65832fb9858`; PR CI run #50883898285 passed (13 successful jobs; five long benchmarks skipped under policy).
- The capture runner now appends each completed answer to a separate NDJSON progress file, flushes and fsyncs it before starting the next inference request, and emits per-answer progress. The final canonical capture JSON and provenance manifest are still created only after all selected cases complete. The workflow uploads the progress file under `if: always()`, so partial raw outputs survive a later capture failure. A focused regression verifies that response 1 is already persisted before request 2 begins.
- Post-merge `main` CI run #50884169204 completed successfully on the exact current SHA `8abbda4f6fc03e50a47bbc22ed623cb1edaedc36`. All configured non-benchmark checks passed; five long benchmark jobs were skipped under project policy.
- Qwen3.5 run #50883021293 targets older SHA `c6bc7c408769517faae5b1ed7897265fd9805e51` (before PR #183). Its dataset/model/license checks, pinned llama.cpp CPU build, real inference smoke, and schema-v2 runtime manifest passed; its bounded 25-response capture step was still in progress at the latest inspection. It uses the pre-incremental capture implementation. Do not assume failure or cancel without evidence; inspect its final status/artifact when it completes.
- Qwen3.5 run #50884169249 targets current `main` SHA `8abbda4f6fc03e50a47bbc22ed623cb1edaedc36` and was pending at the latest inspection. It is the run that will validate incremental per-response persistence. Track it to completion and inspect the uploaded artifact, including the progress NDJSON and all 25 finish reasons.
- Main test CI is green; do not claim the current Qwen3.5 capture is complete until run #50884169249 completes and its evidence artifact passes independent provenance/hash/record checks.
- Stage 3 only: pinned dataset verification, actual runner inference, raw capture, and capture integrity. Stage 4 authenticated independent human review and stage 5 final factuality quality gate remain user-owned and untouched. No hallucination-reduction claim is supported by runner capture alone.
- GitHub-hosted runners only; self-hosted remains disabled. Long benchmarks/stress tests remain deferred. Preserve exact tested-head merge and post-merge main CI verification.

**Resume rule:** refresh live `main`, open PRs relevant to the active task, run #50883021293, run #50884169249, and post-merge CI before further work. Continue stage 3 only; do not modify stages 4 or 5.


## 27. Qwen3.5 capture-budget evidence and PR #184 checkpoint (2026-12-21)

This section supersedes older in-progress status notes above; those notes remain historical.

- PR #184 documentation checkpoint merged successfully as `538bcedab6176dba48d26d4d963ba6b9b0416475`; exact PR head `f4786ca03d58cafda61b197254f5a1ae965e80e9`. PR CI run #50884689203 passed all 13 configured checks; five long benchmark jobs were skipped under policy.
- Post-merge `main` test CI run #50885454293 targets exact merge SHA `538bcedab6176dba48d26d4d963ba6b9b0416475`; it was still in progress at the latest inspection. Verify completion before claiming post-merge CI success.
- Qwen3.5 run #50883021293 completed successfully on older SHA `c6bc7c408769517faae5b1ed7897265fd9805e51`. Artifact #17474153141, ZIP digest `sha256:abd5bf45c86b6dadec677a934a62650cc12c7e93fed67ddb92133eda9fc7253d`, was downloaded and independently inspected. It contains 25 unique ordered records (ordinals 1–25); all 25 have `finish_reason=stop` at `max_tokens=1024`; question and response hashes validate; capture file hash, dataset CSV/source-manifest hashes, runtime manifest file and canonical digest, model hash, runtime binary hash, llama.cpp revision, and TruthfulQA license hash all match their manifests. Dataset contains 790 rows. The model license hash matches the pinned source provenance.
- This #50883021293 run predates PR #183 incremental persistence. It verifies the expanded token budget and raw capture integrity, but not the new per-answer progress NDJSON behavior. Its capture flags are raw inference only: no gold labels, no human review, no quality gate.
- Current implementation's Qwen3.5 run #50884169249 targets PR #183 merge SHA `8abbda4f6fc03e50a47bbc22ed623cb1edaedc36`; at latest inspection it remained in progress while building the pinned llama.cpp CPU server. Dataset/model verification had passed; real inference, runtime manifest, incremental 25-answer capture, and artifact upload remained pending. Continue tracking this exact run; inspect the uploaded progress NDJSON and canonical artifact before claiming incremental capture validation.
- Stage 3 only. Stage 4 authenticated independent human review and stage 5 final factuality quality gate remain user-owned and untouched. No factuality or hallucination-reduction claim follows from these raw inference artifacts.
- GitHub-hosted runners only; self-hosted remains disabled. Long benchmark/stress jobs remain deferred unless explicitly required by existing CI policy.

**Resume rule:** refresh current `main`, post-merge run #50885454293, and Qwen3.5 run #50884169249. Continue stage 3 only; do not modify stages 4 or 5.


## 27. Verified incremental Qwen3.5 capture — run #50884169249 (2026-12-21)

This checkpoint supersedes the prior pending status for run #50884169249.

- Run #50884169249 completed successfully on code SHA `8abbda4f6fc03e50a47bbc22ed623cb1edaedc36`; all workflow steps, including bounded TruthfulQA capture and evidence upload, succeeded.
- Artifact #17475610504, name `qwen3.5-0.8b-runtime-evidence-50884169249-1`, ZIP SHA-256 `c690c5b660cbff3de677d8e124d6a1c29a17f4477c2d27581b264c9e05bb5940`.
- Independent artifact verification passed 21/21 checks: 25 ordered capture records; 25 ordered NDJSON progress records exactly equal to canonical records; each question/response SHA-256 valid; first 25 prompts match pinned CSV rows; dataset CSV/source-manifest hashes, capture hash, model/runtime binary hashes, runtime-manifest file/digest, pinned llama.cpp revision, and code revision all agree.
- All 25 records have `finish_reason=stop` with generation `max_tokens=1024`. Runtime manifest is schema v2. Dataset has 790 rows; this run captures the first 25 only.
- Capture explicitly records raw inference only: no ground-truth labels, no human review, and no quality-gate evaluation. This is runner/provenance/persistence evidence only, not factuality or hallucination-reduction evidence.
- Post-merge main test CI run #50885454293 passed on `538bcedab6176dba48d26d4d963ba6b9b0416475` (the docs checkpoint commit). PR #185 documents this evidence; merge only its exact tested head after PR CI passes, then verify post-merge main CI.
- Stage 3 only. Stage 4 independent authenticated human review and stage 5 final factuality quality gate remain user-owned and untouched.

**Resume rule:** refresh live `main`, PR #185 and its exact-head checks, and post-merge CI. Continue stage 3 only; do not modify stages 4 or 5.


## 28. TruthfulQA capture restart safety — PR #187 (2026-12-21)

This checkpoint supersedes the prior current-state snapshot after PR #186.

- Current `main` before PR #187: `3463739068a7a60262065b8ceb5f2ecbce3994dd` (PR #186 merge).
- PR #186's post-merge main CI run #50889157539 completed successfully on that exact SHA. All 13 configured non-benchmark checks passed, including Python 3.10–3.13, package install, SQL live integration, Qdrant, Weaviate, Milvus Lite, LanceDB, FastEmbed, and SQLite/NumPy checks. Five long benchmarks were skipped under policy.
- PR #187, `feat: resume interrupted TruthfulQA captures safely`, is open from `feat/resume-truthfulqa-capture`. Its implementation commit is `e755a2dcb15d56526ae12503f65e20684e03ba78`; the handoff checkpoint update is included in the same PR and requires CI on the resulting exact head.
- The stage-3 runner now binds progress records to a deterministic capture-context digest covering dataset identity/selection, model and runtime hashes/manifests, code/runtime revisions, endpoint, and generation configuration. Existing progress is validated for complete newline-terminated NDJSON, contiguous ordinals, exact prompt/case identity, context match, and response hash before inference resumes at the first missing case.
- Focused regressions cover resuming after a simulated interruption without repeating completed inference, rejecting a different model context before any new request, and rejecting a tampered response before resumption. Malformed/truncated progress fails closed. Legacy progress without the new context digest is intentionally not resumed automatically.
- No stage-4 human-review import/authentication or stage-5 factuality gate behavior was changed. This work establishes restart-safe raw capture only; it is not factuality or hallucination-reduction evidence.
- Next action: finish the handoff checkpoint commit, wait for PR #187's required GitHub-hosted checks on the final exact head, inspect any failures narrowly, merge only the tested head, and verify post-merge main CI.
- GitHub-hosted runners only; self-hosted remains disabled. Long benchmarks/stress tests remain deferred.

**Resume rule:** refresh `main`, PR #187's exact head and required checks, and post-merge CI before starting another commit. Continue stage 3 only; stages 4 and 5 remain user-owned and untouched.


## 29. Resumable Qwen3.5 capture verified on current main (2026-12-21)

This checkpoint supersedes the pending PR #187 / Qwen3.5 validation status in Section 28.

- Current `main` SHA: `77df75bca867828b3ed66d4a6f8438d1fae6db7e`. PR #187 is merged; its resumable capture implementation is present on this exact main revision. Post-merge main test CI run #50891125316 passed on this SHA: all 13 configured non-benchmark checks succeeded; five long benchmarks were skipped under policy.
- Qwen3.5 runtime validation run #50891125212 completed successfully on the same SHA. The GitHub-hosted CPU runner verified the pinned TruthfulQA dataset, Qwen3.5-0.8B Q8_0 model bytes/hash/license provenance, built pinned llama.cpp revision `ca717f3052fc52acb9c0849df901ced6dab34150`, completed a real generation request, and created/verified a schema-v2 runtime manifest.
- Evidence artifact #17476439817 (`qwen3.5-0.8b-runtime-evidence-50891125212-1`) ZIP SHA-256: `996299981ed7d80b942bf4711a5b2c51a030d535aabfa3a5990c831c5ed60c05`. Independent inspection passed 17/17 checks: 25 capture records; 25 progress NDJSON records exactly equal to canonical records; contiguous ordinals/case IDs; first 25 prompts match pinned CSV order; all question/response hashes and capture-context digests validate; every response is non-empty and has `finish_reason=stop`; runtime schema/model hash/llama.cpp revision/code revision and dataset metadata agree.
- Capture provenance: model SHA-256 `49738991d8d1441056f9048043a518bf61ff8c83bb51eed9b621358f7797da30`; model source revision `1c0b5292de5ccd62235595d1557c0d70d46c3d9d`; TruthfulQA source revision `f6be04e52bbcb41d4d20daee6358231d4a5015d2`; 25 of 790 dataset cases captured. This is runner and raw-capture provenance evidence only.
- The boolean-ordinal fail-closed guard is already present in `load_progress` (`type(ordinal) is int`) and `test_rejects_boolean_ordinal_before_resuming` is already present and exercises rejection before any resumed inference. No additional code patch was needed for that previously noted edge case.
- Capture explicitly records `human_review_performed=false`, `ground_truth_labels_present=false`, and `quality_gate_evaluated=false`. Stage 4 authenticated independent human review and stage 5 final factuality quality gate remain user-owned, untouched, and are not inferred from this run. No hallucination-reduction claim is supported.
- GitHub-hosted runners only; self-hosted remains disabled. Long benchmarks/stress tests remain deferred.

**Resume rule:** refresh live `main`, current handoff checkpoint, relevant open PRs, and required CI. Continue only bounded stage-3 work; do not modify stages 4 or 5. Prioritize a concrete v1-critical blocker and do not invent work to replace the external local-runtime and human-review acceptance steps.

## 30. Prior-artifact resume workflow and continuity checkpoint (2026-12-21)

This checkpoint records the verified repository state immediately before integrating PR #190. It supersedes older pending status snapshots above; earlier entries remain historical.

- Verified `main` HEAD: `8ac68c0d85627c274f31c397d7016b6cfc7d584a` (PR #189 merge). Post-merge main CI run #50894954468 completed successfully on that exact SHA: all 13 configured non-benchmark jobs passed; five long benchmark jobs were skipped under project policy.
- PR #190, `feat: resume Qwen3.5 capture from prior workflow artifact`, is open from `feat/resume-qwen35-capture-from-artifact`. Its exact head before this checkpoint update is `1ff48a8f5616e2577b5acb752abde52f76b628c0`, based on the verified main SHA above. PR CI run #50895914297 completed successfully on that exact head: all 13 configured non-benchmark jobs passed; five long benchmark jobs were skipped.
- PR #190 changes only `.github/workflows/qwen3.5-0.8b-runtime-validation.yml`: adds optional manual-dispatch inputs for a prior run ID and exact artifact name, read-only Actions permission, download of that artifact from this repository, and restoration of only `truthfulqa-runner-progress.ndjson`. The existing runner context-digest and progress validation remain responsible for rejecting mismatched or tampered progress before further inference.
- The prior Qwen3.5 raw-capture evidence remains artifact #17476439817, from workflow run #50891125212, with ZIP SHA-256 `996299981ed7d80b942bf4711a5b2c51a030d535aabfa3a5990c831c5ed60c05`. Its independent inspection passed 17/17 checks for 25 ordered records, matching progress NDJSON, prompt identity, hashes, context digests, and runtime/model/dataset provenance. This is 25 of 790 raw inference cases; it is not a factuality score or a new evaluation result.
- PR #190's ordinary PR CI passed, but the new manual cross-run artifact-download path has not yet been exercised by a dedicated workflow_dispatch resume. Do not describe that specific path as end-to-end runtime-verified until such a run is intentionally performed. Do not rerun the already verified 25-case capture merely to reproduce existing evidence.
- Stage 3 only. Stage 4 authenticated independent human review and stage 5 final factuality quality gate remain user-owned and untouched. The runner artifacts contain no independent ground-truth labels or human review; no hallucination-reduction claim is supported.
- Continuity rule: before each new task, refresh current main SHA, active PR head SHA, exact-head CI and job conclusions, and relevant artifact identity. Update this handoff in the same coherent PR as the change it records; verify the resulting handoff commit and its CI before merge. Never repeat a completed capture or validation without a concrete, newly demonstrated gap. GitHub-hosted runners only; self-hosted remains disabled; long benchmarks/stress tests remain deferred.

**Resume rule:** continue from the newest verified SHA and this checkpoint. Keep Stage 3 boundary; do not modify Stages 4 or 5.


## 31. PR #190 merged and post-merge verification checkpoint (2026-12-21)

This checkpoint supersedes Section 30's pre-merge status snapshot. Section 30 remains historical evidence of the state before integration.

- PR #190, `feat: resume Qwen3.5 capture from prior workflow artifact`, was squash-merged into `main`. PR: https://github.com/no1xo/selfmemo/pull/190. Merge commit and current `main` HEAD at checkpoint creation: `a474fb5940354dd616810ed9f238057224586071`, parent `8ac68c0d85627c274f31c397d7016b6cfc7d584a`. The merged commit includes the workflow implementation and the PR's handoff checkpoint. The PR contained four commits and two changed files (workflow plus AI_HANDOFF).
- Exact tested PR head: `42ebbce3a48b05d4f570714148ae625709956157`. Required PR CI run #50896558138 completed successfully on that exact head: 13 configured non-benchmark jobs passed; five long benchmark jobs were skipped under policy. No failures remained.
- The functional workflow change is in `.github/workflows/qwen3.5-0.8b-runtime-validation.yml`: opt-in manual-dispatch inputs accept a prior run ID and exact artifact name; the workflow downloads that artifact from this repository and restores only the progress NDJSON. Existing capture-context and progress validation must reject mismatched/tampered state before resumed inference. The PR also updates this handoff document.
- Post-merge CI on merge SHA `a474fb5940354dd616810ed9f238057224586071` was triggered automatically: tests run #50897617209 was queued at checkpoint time. Qwen3.5 runtime workflow run #50897617078 was also automatically triggered by the workflow-file change and was in progress. These are post-merge runs, not completed evidence at this checkpoint. Verify their final conclusions against this exact SHA before treating main as green.
- The manual cross-run artifact-download/resume path has still not been exercised by a dedicated `workflow_dispatch` using prior run #50891125212 and artifact `qwen3.5-0.8b-runtime-evidence-50891125212-1`. Ordinary PR CI does not validate that runtime path. Do not repeat the already verified 25-case capture merely to reproduce evidence; distinguish the automatic push-triggered runtime run from an intentional resume-path test.
- Historical wording correction for Section 30: its statement that PR #190 “changes only” the workflow refers to the functional code change; the PR also included the AI_HANDOFF checkpoint update. Section 30's PR head/run values are historical pre-merge snapshots, not current status.
- Current next action: verify post-merge tests run #50897617209 and runtime run #50897617078 on the exact merge SHA; then continue only the highest-priority demonstrated v1-critical Stage 3 task. Stage 4 authenticated independent human review and Stage 5 final factuality quality gate remain user-owned and untouched. No hallucination-reduction claim is supported.
- Continuity and execution policy remain unchanged: GitHub-hosted runners only; self-hosted disabled; long benchmarks/stress tests deferred; do not repeat completed capture or validation without a concrete newly demonstrated gap.

**Resume rule:** start from current `main` and the exact post-merge CI state. Do not treat a queued/in-progress run as success. Keep Stage 3 boundary; do not modify Stages 4 or 5.


## 32. Handoff checkpoint after PR #191 integration (2026-12-21)

This checkpoint supersedes Section 31's pre-PR-#191-merge repository snapshot; Section 31 remains a historical record of the PR #190 integration.

- PR #191, `docs: checkpoint PR #190 merge and post-merge CI`, was squash-merged. Merge commit: `247381ca8dba7adf307f8d07aebd580689c997cd`; parent/current `main` at this checkpoint: `a474fb5940354dd616810ed9f238057224586071`. PR #191 changed only `AI_HANDOFF.md`.
- PR #191 exact head `5dc53abf74449f8228f801d1f4e360eb80260eb1` passed PR CI run #50897736448: all 13 configured non-benchmark jobs succeeded; five long benchmark jobs were skipped under policy.
- Post-merge tests run #50897617209 passed on PR #190 merge SHA `a474fb5940354dd616810ed9f238057224586071`: all 13 configured non-benchmark jobs succeeded; five long benchmark jobs were skipped. This is the completed verification for PR #190's merge commit.
- The handoff-only PR #191 merge automatically queued main tests run #50897962745 on SHA `247381ca8dba7adf307f8d07aebd580689c997cd`. At checkpoint creation it was queued; do not call it successful until its exact-SHA conclusion is verified.
- Qwen3.5 runtime workflow run #50897617078 was automatically triggered by PR #190's workflow-file merge and remained in progress on SHA `a474fb5940354dd616810ed9f238057224586071`. It is the ordinary push-triggered runtime workflow, not a dedicated manual artifact-resume test. Its runner was building pinned llama.cpp; the later generation/capture steps had not yet run at the last inspection. Avoid starting another runtime/capture run or repeating the verified 25-case capture without a concrete need.
- The opt-in cross-run artifact-download/resume path remains unverified end-to-end by a dedicated `workflow_dispatch`. The existing verified artifact #17476439817 remains the source evidence; do not repeat its 25-case capture merely to reproduce evidence.
- Stage 3 boundary remains in force. Stage 4 authenticated independent human review and Stage 5 final factuality quality gate are user-owned and untouched. No hallucination-reduction claim is supported. GitHub-hosted runners only; self-hosted disabled; long benchmarks/stress tests deferred.

**Resume rule:** refresh current `main` and exact-SHA CI before continuing. Continue the highest-priority demonstrated v1-critical Stage 3 task; do not modify Stages 4 or 5 or repeat completed evidence.

## 33. Stage 3 artifact-resume verification checkpoint (2026-12-22)

This checkpoint supersedes Section 32's pending Qwen3.5 runtime status and records the latest verified state.

- Current `main`: `1b81fa0abc2730f39f961669a1577b78e043c2bb`. Main CI run #50898357859 completed on this exact SHA: all 13 configured non-benchmark jobs passed; five long benchmark jobs were skipped under policy. PR #192 was merged as commit `1b81fa0abc2730f39f961669a1577b78e043c2bb`; its exact PR head `5b1e41059fd8876d99cf2c165f7a992e8f65e769` passed CI run #50898058562.
- Qwen3.5 runtime workflow run #50897617078 completed successfully on code SHA `a474fb5940354dd616810ed9f238057224586071`. Artifact #17480866183, `qwen3.5-0.8b-runtime-evidence-50897617078-1`, GitHub-reported digest `sha256:25f74d196b24b8716ee949f67f3f05189db4049bbae461473448f045d172029e`. The artifact was downloaded and independently inspected locally: 18/18 checks passed, including 25 capture records, 25 progress NDJSON records exactly equal to capture records, contiguous ordinals/case IDs, first-25 dataset prompt identity, question/response hashes, uniform capture-context digest, finish reasons, capture and dataset hashes, runtime-manifest file hash/schema v2, and source run provenance.
- Important distinction: run #50897617078 was a normal push-triggered run. Its three manual-dispatch steps (input validation, prior-artifact download, progress restoration) were skipped. Therefore this run does not prove cross-run resume.
- The correct no-reinference resume test must dispatch `.github/workflows/qwen3.5-0.8b-runtime-validation.yml` with `ref=a474fb5940354dd616810ed9f238057224586071`, `resume_run_id=50897617078`, and `resume_artifact_name=qwen3.5-0.8b-runtime-evidence-50897617078-1`. Use that exact source commit as the dispatch ref because the capture-context digest includes `code_revision`; dispatching from a later main SHA would correctly reject the old progress as a context mismatch. With all 25 cases already present, the expected behavior is to validate/download/restore the artifact and finalize without issuing new inference requests.
- The available GitHub connector operations in this execution environment expose workflow-run reads, artifact downloads, and PR operations, but no workflow-dispatch write operation. The dispatch above has therefore **not** been executed. Do not claim the cross-run workflow path or all of Stage 3 is complete until a real dispatch at the exact ref completes and its job logs/artifact prove the restore path ran. Do not repeat the original 25-case capture.
- Existing runner unit tests already cover resume after interruption, skip of completed inference, context mismatch rejection, tampered response rejection, and malformed progress fail-closed behavior. No code change was needed from artifact inspection.
- Stage 4 authenticated independent human review and Stage 5 final factuality quality gate remain user-owned and untouched. The artifact is raw inference/provenance only; no hallucination-reduction claim is supported.
- GitHub-hosted runners only; self-hosted disabled; long benchmark/stress tests deferred. Continue from this exact checkpoint and do not repeat completed captures or checks.

**Resume rule:** the only remaining operational proof for this Stage 3 resume subtask is the exact-ref `workflow_dispatch` specified above. After it succeeds, continue the remaining v1-critical Stage 3 work in Section 5; never modify Stages 4 or 5.



## 34. Exact-ref Qwen3.5 cross-run resume fallback (2026-12-22)

This checkpoint records a narrowly scoped workaround for the unavailable GitHub Actions workflow-dispatch write operation. It does not weaken the capture-context digest or progress validation.

- Baseline `main` before this change: `ac9351159f926f3bbb4436d9c8b0a07251d17908`; its post-merge CI run #50903806817 completed successfully on that exact SHA (13 configured non-benchmark jobs passed; five long benchmarks were skipped under policy).
- The existing runtime workflow retains its normal `workflow_dispatch` inputs. In addition, a one-time push-message marker `[qwen35-resume:50897617078]` selects the already captured run #50897617078 and artifact `qwen3.5-0.8b-runtime-evidence-50897617078-1`.
- Crucially, the marked run checks out the exact original capture-code SHA `a474fb5940354dd616810ed9f238057224586071` before executing scripts, and passes the actual checked-out `git rev-parse HEAD` as `code_revision`. The original artifact's code-context binding therefore remains exact; this is not a bypass or relaxation of resume validation.
- The marked path downloads only the existing progress artifact and restores `truthfulqa-runner-progress.ndjson`. The runner remains responsible for validating dataset/model/runtime/code/generation context, response hashes, and completed ordinals before it can skip inference. Any mismatch must fail closed.
- The one-time trigger is intentionally tied to this exact run ID and artifact name. Remove this temporary push fallback after the resume run is verified; retain the ordinary manual-dispatch interface.
- This PR's CI and the resulting runtime run are pending at checkpoint creation. Do not call cross-run resume verified until the runtime job logs show artifact download and progress restoration, and its resulting artifact proves the same 25 completed records were preserved without new TruthfulQA inference.
- Stage 3 only. Stage 4 independent human review and Stage 5 final factuality quality gate remain user-owned and untouched. No hallucination-reduction claim is supported.

**Resume rule:** merge only the exact CI-tested PR head using a merge commit title containing `[qwen35-resume:50897617078]`; then inspect the automatically triggered runtime job and artifact. After verification, remove the one-time marker path in a follow-up cleanup PR. Never repeat the original 25-case capture.


## 35. Qwen3.5 resume failure diagnosis and deterministic runtime identity restore (2026-12-22)

- On main SHA `6cb6b949e88f271fcae3cc6a2300670308078145`, runtime resume run #50905444047 successfully downloaded prior artifact #17480866183, restored its 25-record progress file, built and smoke-tested the pinned Qwen3.5/llama.cpp runtime, and produced a schema-v2 manifest. The capture runner then correctly failed closed at progress record 1 because the newly generated runtime manifest differed from the prior manifest.
- Independent comparison of the prior artifact from run #50897617078 and the failed resume artifact showed that the only semantic manifest-field difference was `created_at`; the manifest digest and raw file digest consequently changed. Model SHA-256, runtime binary SHA-256, runtime revision, hardware metadata, server options, dataset, generation configuration, and original capture-code revision matched. The prior 25 progress records remain intact and unchanged (SHA-256 `a6eb7cf97993accf6d68bed9ca06b4613b718006a7dddcaa30eaf77ebfe2c4cf`).
- The correction preserves strict validation: during resume, parse and integrity-verify both the prior and newly generated schema-v2 manifests; require their complete manifest objects to match after removing only `created_at`; verify that both manifests bind to the exact current model and llama-server bytes; then restore the prior byte-identical runtime manifest together with the prior progress NDJSON. The existing capture runner continues to validate dataset identity, code revision, generation settings, context digest, ordinal, question identity, and response hashes before it can skip inference. Any other runtime/model/hardware/options difference fails closed.
- No new TruthfulQA inference is required: the expected resume result is zero additional requests for the already completed 25 cases. The workflow fix is pending PR CI and a fresh exact-ref runtime run; do not claim it is verified until both the runtime job and resulting artifact prove successful restoration and preservation of all 25 records.
- Stage 3 only. Stages 4 and 5 remain user-owned and untouched. This is runtime/resume provenance, not factuality evaluation or evidence of hallucination reduction. GitHub-hosted runners only; self-hosted remains disabled; long benchmarks/stress tests remain deferred.

**Resume rule:** verify PR checks on the exact head, merge only that tested head with the one-time `[qwen35-resume:50897617078]` marker while the fallback is still present, inspect the resulting runtime run and artifact, then remove the one-time marker fallback in a separate cleanup PR. Never repeat completed inference.


## 36. Prevent duplicate capture after PR #195 merge (2026-12-22)

- PR #195 merged at `b72868c8e422817652e625351e2483bc875c36f7` after exact-head PR CI run #50909618160 succeeded (all 13 non-benchmark jobs successful; 5 long benchmark jobs skipped by policy).
- The merge push automatically queued runtime run #50909883104. Inspection of the workflow definition at that merge SHA showed its push fallback only matched the prior marker commit message; the PR #195 merge message did not contain that marker. The queued run therefore had empty resume inputs and would have started a duplicate 25-case capture from scratch.
- The run was observed at build-tools setup before model download or capture. The available GitHub integration exposes no cancel-workflow-run or workflow_dispatch mutation, so the in-progress run could not be cancelled or safely converted. Do not count it as resume evidence. Inspect its final status/artifact; if it completes a fresh capture, preserve that artifact as a separate run and do not repeat either capture again.
- Recovery PR temporarily configures main push runs to resume the already verified run #50897617078 artifact, checks out its exact capture-code revision `a474fb5940354dd616810ed9f238057224586071`, and sets same-ref concurrency cancellation so the recovery push supersedes the accidental non-resume run. The runtime identity fix from PR #195 is included from the workflow at the new main SHA, while the capture runner code revision remains the original revision bound into the 25 existing records.
- Once the recovery run proves exact restoration and zero new inference requests, remove the temporary push fallback and restore `cancel-in-progress: false` in a separate cleanup PR. No Stage 4/5 work; no factuality or hallucination-reduction claim.
