# Durable State and Handoff

GitHub and version-controlled repository artifacts are the coordination source of truth.

## Required checkpoint
Before yielding, record:
- task ID, role, owner/runtime identity, and current lifecycle state;
- branch name and last verified commit SHA;
- changed paths and whether the working tree/PR is complete;
- tests executed, exact outcomes, and workflow/run IDs;
- pending checks, blockers, and unresolved review comments;
- exact next action and any lock/lease expiry.

## Resume procedure
1. Reload `AGENTS.md`, `AI_HANDOFF.md`, and this task's issue/PR.
2. Verify the referenced branch, commit, and workflow runs still exist.
3. Compare current branch head with the checkpoint SHA.
4. Inspect new commits, comments, checks, and conflicting ownership.
5. Continue only from verified state; rerun checks whose result cannot be trusted.

## Durable formats
Prefer Markdown, JSON/JSONL, Git commits, Issues, PRs, and CI artifacts with explicit retention/digests. Do not rely on hidden model memory, chat transcripts, local caches, or ephemeral runner files as the sole copy of project state.

The detailed project-wide checkpoint and scheduler requirements in Section 12 of `AI_HANDOFF.md` remain authoritative.
