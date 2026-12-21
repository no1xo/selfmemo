# CI and Runner Strategy

## Runner policy
- GitHub-hosted runners only. Self-hosted runners are prohibited.
- Select runner OS/architecture based on the validation requirement, not on agent role.
- Keep routine PR CI short, deterministic, and focused.
- Defer large benchmarks, stress/soak tests, large dataset downloads, and hardware-sensitive campaigns to final validation or explicitly authorized manual workflows.

## Evidence
For each required workflow, retain the run URL/ID, commit SHA, runner image/OS, relevant toolchain versions, and test/artifact references. A result applies only to the commit that was actually tested.

## Merge gate
Required checks must complete successfully on the PR head. Skipped long benchmarks are acceptable only when they are intentionally deferred by repository policy and are not required for that task's acceptance. After merge, verify main-branch CI.

## Runtime limits
Do not assume GitHub Actions supplies an AI agent. A workflow can schedule or host a worker only when an approved agent runtime and credentials are actually configured. Never create a placeholder workflow and describe it as autonomous agent execution.
