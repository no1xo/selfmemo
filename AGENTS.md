# Agent Instructions

This repository may be worked on by multiple AI or human contributors. These instructions define the repository-wide agent contract.

## Required initialization
1. Read this file and the mission, invariants, execution policy, escalation policy, and latest checkpoint sections of `AI_HANDOFF.md`.
2. Treat `AI_HANDOFF.md` as the authoritative source for current project state, roadmap, approval boundaries, CI policy, and resumable autonomous operation.
3. Read only the architecture, phase documents, source, tests, and workflow definitions relevant to the active task; expand the inspection when a public contract or subsystem boundary is affected.
4. Refresh the live default-branch SHA, active task branch/head, relevant overlapping PRs, and CI for the active task. Do not perform a repository-wide issue/branch inventory for every bounded change.

## Project invariants
- The only two primary objectives are (1) model-independent persistent learning and (2) measurable reduction of hallucinations/fabricated information.
- Preserve provider neutrality, provenance, evidence quality, confidence calibration, contradiction handling, abstention, and correction-integrity.
- Never claim factuality improvement without independent empirical evidence. Model-generated judgments and synthetic labels are not factuality ground truth.
- Prefer local-first, reproducible, free/open-source implementations. Do not add telemetry, hidden network behavior, paid services, or implicit model downloads without authorization.
- Never fabricate tests, reviews, CI results, benchmark measurements, or completion status.

## v1-first change discipline
- The immediate objective is a usable first release. Finish the smallest coherent end-to-end path before adding optional features or further architecture.
- Do not repeat full repository/history reviews. Inspect only the active task's relevant contracts, callers, tests, and CI; reopen earlier decisions only when new evidence requires it.
- Do not create design documents, phase essays, or speculative abstractions for routine changes. Record material decisions in the PR; write separate design records only for public API, schema, security, or cross-subsystem changes.
- One coherent task per branch and pull request; one accountable owner per task.
- Independent tasks may proceed in parallel only when files and contracts are disjoint. Serialize edits to shared APIs, schemas, persistence contracts, or overlapping files.
- Add targeted regression tests for fixes and positive/negative/boundary tests for new public behavior. Run the smallest relevant tests first; let required GitHub-hosted PR CI provide integration coverage.

## CI and test-selection policy

- **Risk-based verification; no unnecessary CI runs.** Select tests from the changed code, affected contracts, and failure risk—not from a fixed checklist or test-count target.
- For every code change, run focused, fast unit and regression tests covering the changed behavior and relevant invariants.
- Run the full Python 3.10–3.13 matrix only when Python-version compatibility, interpreter-specific behavior, or justified broad compatibility risk is affected.
- Run wheel build/install plus SQLite persistence smoke only when packaging, build metadata, installation, dependencies, or persistence behavior is affected.
- Run integration tests only for the adapter, provider, backend, or integration boundary changed by the task.
- Run license/security audits when dependencies, bundled runtimes, or security policy change.
- Run the full CI matrix for releases, critical architectural changes, or justified broad regression verification—not as a routine default.
- Required PR checks are never optional: do not skip, suppress, or misrepresent them. Merge only after every required check passes on the exact tested PR head SHA.
- Defer long benchmarks, stress tests, large data downloads, and hardware-sensitive validation to final validation unless explicitly authorized.
- Use GitHub-hosted runners only. Keep self-hosted runners disabled; never reactivate or rely on them.

- Do not duplicate the full CI matrix locally. Defer long benchmarks and stress tests as specified in `AI_HANDOFF.md`.
- GitHub-hosted runners only. Self-hosted runners are prohibited.
- Merge only after required checks pass; verify post-merge main CI.
- Defer nonessential adapters, broad refactors, optimization, and polish until the core v1 path is functional.

## Multi-agent contract
Role definitions and coordination procedures live in [docs/multi-agent/README.md](docs/multi-agent/README.md). Those documents supplement, and do not override, `AI_HANDOFF.md`.

## Reporting
Report task ID, role, scope, changed paths, tests actually run, CI evidence, commit/PR references, risks, and PASS/FAIL/BLOCKED/NOT TESTED status. If blocked, record the exact missing prerequisite and next action.
