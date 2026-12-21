# Agent Instructions

This repository may be worked on by multiple AI or human contributors. These instructions define the repository-wide agent contract.

## Required initialization
1. Read this file and `AI_HANDOFF.md` before acting.
2. Treat `AI_HANDOFF.md` as the authoritative source for current project state, roadmap, approval boundaries, CI policy, and resumable autonomous operation.
3. Read the relevant architecture and phase documents before changing code.
4. Inspect the current default branch, open pull requests, issues, branch heads, and CI results. Do not rely on conversation memory or stale handoffs.

## Project invariants
- The only two primary objectives are (1) model-independent persistent learning and (2) measurable reduction of hallucinations/fabricated information.
- Preserve provider neutrality, provenance, evidence quality, confidence calibration, contradiction handling, abstention, and correction-integrity.
- Never claim factuality improvement without independent empirical evidence. Model-generated judgments and synthetic labels are not factuality ground truth.
- Prefer local-first, reproducible, free/open-source implementations. Do not add telemetry, hidden network behavior, paid services, or implicit model downloads without authorization.
- Never fabricate tests, reviews, CI results, benchmark measurements, or completion status.

## Change discipline
- One coherent task per branch and pull request; one accountable owner per task.
- Do not concurrently edit the same files or shared interfaces. Obtain architecture review for shared APIs, schemas, and persistence contracts.
- Add regression tests for fixes and positive/negative/boundary tests for new public behavior.
- Keep routine validation focused and bounded. Defer long benchmarks and stress tests as specified in `AI_HANDOFF.md`.
- GitHub-hosted runners only. Self-hosted runners are prohibited.
- Merge only after required checks pass; verify post-merge main CI.

## Multi-agent contract
Role definitions and coordination procedures live in [docs/multi-agent/README.md](docs/multi-agent/README.md). Those documents supplement, and do not override, `AI_HANDOFF.md`.

## Reporting
Report task ID, role, scope, changed paths, tests actually run, CI evidence, commit/PR references, risks, and PASS/FAIL/BLOCKED/NOT TESTED status. If blocked, record the exact missing prerequisite and next action.
