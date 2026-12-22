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

## Completed checkpoint — Stage 3 runner validation closed

- Stage 3 local runtime smoke and provenance validation is complete and closed. No additional runner work is active, required, or authorized.
- The completed runtime smoke is not independent factuality evaluation and does not establish a hallucination-reduction result.
- Remaining quality acceptance is owner-controlled: exact local model/runtime validation, independently authenticated human review, predeclared thresholds, and the quality-gate artifact. Stages 4 and 5 must not be implemented or modified here.
- GitHub-hosted runners only; self-hosted remains disabled. Long benchmarks and stress tests remain deferred.
- `no1xo/self_memo_storage` remains reserved for individually approved private/hidden files only. Never mirror or transfer the Selfmemo/UCLF source tree, project archive, or Git history there.

**Resume rule:** refresh live `main`, active PR heads, and CI before continuing. Do not invent software tasks to replace owner-controlled external acceptance.

## Completed checkpoint — learning-context confidence input contract (2026-12-22)

- PR #198 merged at `9a3a57a340fe83d6657520e486c44dd259290e71`.
- Exact PR head `77cd463efc7eb3bd8ded068479811133c6798f05`: GitHub-hosted PR CI #50915247863 passed (13 configured checks; 5 long benchmarks skipped).
- Post-merge main CI #50915514706 passed on the exact merge commit (13 configured checks; 5 long benchmarks skipped).
- `LearningContextAssembler.assemble()` now rejects non-mapping `claim_confidences` inputs immediately with `TypeError`; regression tests cover list and string inputs. Existing `None` and mapping behavior, plus calibration semantics, are unchanged.
- Changed paths: `src/selfmemo/learning_context.py`, `tests/test_learning_context.py`, and this handoff checkpoint.
- The provider-neutral persistence/generation vertical slice, offline quickstart, replay path, and local factuality runner CLI already have focused end-to-end or command-dispatch coverage. No further software work should be invented merely to keep development active.
- Next actionable acceptance work requires the exact local model/runtime and independently authenticated human reviewers; Stages 4 and 5 remain owner-controlled.


## Owner-authorized local test console — initial implementation

- The project owner explicitly authorized a simple browser UI whose sole purpose is to exercise Selfmemo application capabilities; it is not a customer-facing product or a new project objective.
- Initial implementation is isolated in `src/selfmemo/web_console.py`, with a `selfmemo-web` entry point and focused tests. It uses only the Python standard library and existing Selfmemo APIs.
- The initial vertical slice exposes persistent learning and rule lifecycle, context assembly, memory lifecycle, evidence/claim verification and assessment, confidence/calibration/abstention, lexical RAG, and loopback-only llama.cpp generation. All exposed operations route to actual package APIs.
- Local SQLite stores are separate and durable under a caller-selected data directory. The HTTP server binds only to loopback, checks loopback clients and same-origin writes, has no CORS allowance, limits request bodies, and uses an explicit operation allowlist.
- Semantic/vector retrieval, optional SQL/vector adapters, multimodal pipelines, training artifacts, and the full evaluation/review CLI workflow are not represented as working UI operations until their real configuration and safe operator contracts are integrated. The UI must label prerequisites rather than simulate success.
- Assessor labels and names remain caller-supplied metadata; the console does not authenticate reviewers or create independent truth labels. It does not replace the factuality runner or owner-controlled Stages 4 and 5.
- Continue only within this explicitly approved test-console scope. Preserve provider neutrality, provenance, evidence integrity, abstention, local-first behavior, and the existing Stage 3 closure. No new factuality claims.


## Local test console — extended feature coverage

- The owner-authorized test-console scope was extended without changing Selfmemo core contracts or the owner-controlled factuality gates.
- The console now exposes the actual provider/backend registries, local SQLite vector CRUD/search, optional cached-only FastEmbed configuration for semantic/hybrid RAG, retrieval evaluation for document and memory retrieval, local backend/provider registry discovery, model/runtime manifest creation and verification, and deterministic multimodal fixture pipeline execution.
- Semantic embedding configuration enforces FastEmbed `local_files_only=True`; no model downloads are started. Raw vector CRUD uses caller-supplied vectors and is not presented as semantic model output.
- Multimodal fixtures validate pipeline routing, partial failures, and provenance but do not decode media or substitute for production OCR/document processors.
- Retrieval evaluation reports only retrieval metrics from caller-supplied relevance IDs. Factuality capture/review/replay and PEFT/QLoRA training remain CLI/operator workflows. Reviewer authentication and Stages 4/5 remain owner-controlled.
- Destructive UI operations now require browser confirmation. HTTP Host/Origin checks require loopback and matching same-origin host/port. IPv4 and IPv6 loopback binding are supported.
- Next validation: targeted console tests plus the existing GitHub-hosted CI matrix on the exact PR head. No benchmark/stress work is added to this phase.

- SQL replication is intentionally not exposed in the local console. The built-in SQLiteStore lacks the durable replication journal, fencing, and lease methods required by SQLReplicationEngine. Do not register it as a replication primary or invent a SQLite replica; validate SQL replication only with a conforming DBAPIStorageProvider and explicit PostgreSQL/MySQL/MariaDB test infrastructure.


## Test Center — owner-authorized console extension

- Added a browser Test Center backed by Python `unittest`, with fixed named groups and an `all_fast` aggregate. The server does not accept arbitrary test paths, module names, shell commands, or subprocess commands.
- The test root is selected at server startup via `--test-root`; the HTTP API can only choose from the static allowlist.
- Live-service integration suites, network acquisition, benchmark/stress suites, the legacy capture workflow, and owner-controlled review gates are excluded. Stage 4/5 review remains outside assistant-owned scope.
- The Test Center runs test code in-process and synchronously; it is an operator tool, not a hosted multi-user service. It must remain loopback-only.


## Embedding-space lifecycle test coverage

- The console now exposes prepare, dry-run, migrate, compare, cutover, and rollback operations for embedding spaces, using the existing RAGEngine lifecycle APIs and durable local vector store.
- A deterministic SHA-256 token-hash provider is available only as a clearly labelled fixture to exercise the lifecycle without model downloads. It is not a semantic model and must never be used to claim semantic retrieval quality.
- Real FastEmbed provider preparation remains cached-only (`local_files_only=True`); no model downloads are started by the console.
- Runtime manifest checks now include both manifest self-integrity and actual model/runtime file-hash verification.
- Cutover, rollback, non-dry-run migration, and vector consistency repair require explicit browser confirmation.


## Session-only diagnostics in the local test console

- Diagnostics are intentionally ephemeral: bounded in-memory buffer (250 events), no log files and no database persistence.
- Captures Python operation exceptions and tracebacks, successful/failed operation metadata and duration, browser JavaScript errors, unhandled promise rejections, and failed HTTP/network requests.
- API and browser events carry request IDs for correlation. The UI provides Copy JSON, Download JSON, Refresh, and Clear actions.
- Credential-like fields and bearer tokens are redacted. Request payloads and successful response bodies are not logged.
- This is a debugging bundle intended to be shared with ChatGPT; do not treat it as a durable audit log.

## Current checkpoint — session diagnostics hardening (2026-12-22)

- Current `main` HEAD: `16176e50eda2649c6ddcf5c13f1124933abdaeec`.
- PR #206 merged at that exact SHA. PR head `64df054b91e8cc166103a2f2e76519c5baccce33`; GitHub-hosted PR CI run #50929504206 completed successfully (13 active jobs passed; 5 long benchmarks skipped).
- Diagnostic recording now redacts sensitive values by key name, including generic tokens, cookies, sessions, client secrets, private keys, and credentials; it also bounds each event to 32 detail fields. Existing 4,000-character per-value and 250-event in-memory limits remain.
- Regression coverage includes named and nested sensitive fields and the per-event field cap.
- Post-merge GitHub-hosted main CI run #50934068473 was created for the exact main SHA above. At checkpoint time it is still queued/in progress; do not report post-merge CI as passed until its conclusion is successful.
- No further assistant-owned Selfmemo core or test-console feature gap is currently evidenced. The console's authorized scope is implemented; Stage 3 is closed. The remaining acceptance tasks require owner-controlled exact local model/runtime validation and independently authenticated human review. Stages 4 and 5 must not be modified here.
- Exact next action: verify main CI run #50934068473 on the exact SHA above. If successful, stop software changes and report the owner-controlled acceptance prerequisites; do not invent new software work to replace them.


## Current checkpoint — PR #215 local embedding model and operator test playground (2026-12-22)

- Active PR: [#215](https://github.com/no1xo/selfmemo/pull/215), branch `feat/local-embedding-model-playground`, implementation commit `08e814a93e8b658b3b98d7de5c6b7dc414d124bc`; base `main` is `40bdbdab8143e1aa7444cb890178aa4fcebbd283`.
- The existing `fastembed` optional dependency remains optional; the Web Console now has an explicit Install & activate action for two Apache-2.0 multilingual FastEmbed models (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` and `sentence-transformers/paraphrase-multilingual-mpnet-base-v2`), plus a cached-only activation action for subsequent starts. No model download occurs on import or startup.
- Semantic E2E uses the currently activated embedding provider and an isolated temporary SQLite workspace. It is deliberately excluded from `all_core` and offline browser smoke; it requires an explicit model installation/activation first.
- Scenario cards include test prompts and sample content; Live Chat has greeting (ordinary chat), factual-query (strict evidence-gated augmented chat), and learning-recall (guidance-only augmented chat) prompt presets; browser smoke asserts these mode boundaries. The model-backed retrieval scenario tests semantic retrieval only and is not factuality evidence.
- Packaging remains dependency-light: install the core normally, or use `python -m pip install ".[fastembed]"` to add the optional embedding runtime. The LLM remains a separately managed llama.cpp/OpenAI-compatible server; model weights are not bundled into the wheel.
- Focused tests cover explicit-download vs cached-only behavior and scenario metadata; browser smoke checks the new controls, both model choices, prompt-mode boundaries, and skips the real-model scenario. GitHub-hosted CI for the current head is pending. No local model download, real-device test, factuality score, or human review has been claimed.
- Next action: wait for all required GitHub-hosted checks on the exact PR head, fix any failures, merge only after success, then verify post-merge main CI. Do not change owner-controlled Stages 4/5.


## Current checkpoint — PR #215 merged (2026-12-22)

- PR #215 is merged. Merge commit on `main`: `035ac52d5cdfeda25d604f9d03703f5e462bcf05`. Source branch head: `76ce8932f6db686fa5f2aac84d8edeb30a6d0d57`. This checkpoint supersedes the earlier “Active PR #215” note above.
- The Web Console provides explicit install/activate and cached-only load actions for the multilingual FastEmbed MiniLM L12 (384d) and MPNet Base (768d) models. `fastembed` remains an optional package extra; no model is downloaded at import or startup.
- E2E scenario cards include prompts and sample content with per-scenario buttons. The model-backed semantic retrieval scenario uses the active provider in an isolated temporary SQLite workspace and is excluded from deterministic `all_core` and offline browser smoke.
- Live Chat prompt presets set explicit modes: greeting → ordinary chat; factual query → strict evidence-gated augmented chat; learning recall → guidance-only augmented chat.
- PR-head validation on `76ce8932f6db686fa5f2aac84d8edeb30a6d0d57`: unit tests Python 3.10–3.13 passed; augmented backend contract 3.10–3.13 passed; real FastEmbed semantic E2E passed; Chromium UI smoke passed; package-install smoke passed; SQL/vector integration and license audit passed. Long benchmarks were intentionally skipped.
- The separate `llama-server ↔ Qwen3.5-0.8B` live integration run `51059397744` was still building llama.cpp at the time of this checkpoint; do not claim it passed until its run concludes successfully.
- Post-merge `main` CI run `51060300894` is queued on merge SHA `035ac52d5cdfeda25d604f9d03703f5e462bcf05`. Verify it before declaring post-merge validation complete.
- Install instructions: from the repository root, run `python -m pip install -e ".[fastembed]"`; start `selfmemo-web` on loopback; click Install & activate (or Load cached model after restart), then click the semantic E2E scenario. Existing documents indexed without embeddings need re-ingestion or the documented embedding-space migration before semantic retrieval.
- The llama.cpp/OpenAI-compatible LLM server remains separately managed; LLM weights are not bundled into the Selfmemo Python wheel. This work does not establish hallucination reduction or independent factuality validation, and does not alter owner-controlled Stages 4/5.
