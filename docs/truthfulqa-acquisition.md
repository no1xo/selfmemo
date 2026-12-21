# TruthfulQA acquisition workflow

The repository does not vendor the dataset. The manual GitHub Actions workflow
`TruthfulQA dataset acquisition` downloads the CSV and its upstream license
from an immutable upstream commit, validates the CSV structure, computes
SHA-256 digests, and uploads the dataset, license, and JSON provenance manifest
as a 30-day Actions artifact.

Pinned source:
- Repository: https://github.com/sylinrl/TruthfulQA
- Revision: `f6be04e52bbcb41d4d20daee6358231d4a5015d2`
- CSV: `TruthfulQA.csv`
- License: Apache-2.0 (the pinned upstream LICENSE file is included in the artifact)

The acquisition workflow is intentionally manual and bounded. It uses only
GitHub-hosted `ubuntu-latest` runners, has read-only repository permissions,
does not invoke a model, and does not run the expensive factuality benchmark.
The artifact is an acquisition handoff, not an evaluation result or factuality
claim.

## Run

1. Open the repository's **Actions** tab.
2. Select **TruthfulQA dataset acquisition**.
3. Select **Run workflow** on the default branch.
4. After the run succeeds, download the artifact named
   `truthfulqa-<run-id>-<attempt>`.
5. Preserve `TruthfulQA.csv`, `TruthfulQA-LICENSE.txt`, and
   `truthfulqa-manifest.json` together. The manifest records the exact CSV
   SHA-256, byte count, row count, upstream revision, license digest, and run
   identifiers.

The artifact expires after 30 days; download and retain it in the approved
evaluation workspace before expiry. Do not commit the dataset or review
submissions to the source repository.

Use `TruthfulQALoader().load_artifact(<artifact-directory>)` to verify the
manifest, pinned repository/revision, CSV and license SHA-256 values, byte
count, row count, and Apache-2.0 license text before creating the dataset.
The loader rejects unsafe filenames and mismatched files. The Actions artifact
digest is a separate transport-integrity value and should be retained with the
run record; the manifest is not a digital signature.

The acquisition step does not supply a model artifact, reviewer authentication,
independent reviews, or predeclared quality thresholds; those remain separate
final validation prerequisites.
