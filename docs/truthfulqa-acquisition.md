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

## Bounded hosted-runner inference capture

The **Qwen3.5-0.8B runner runtime validation** workflow (manual dispatch, and automatically after the relevant capture/runtime changes merge to main) performs a
bounded, label-free TruthfulQA capture after it has verified the pinned dataset,
built the pinned llama.cpp CPU runtime, run a real inference smoke, and created
the schema-v2 runtime manifest. It sends only the first 25 questions in pinned
CSV order to the runner-hosted Qwen3.5-0.8B Q8_0 model; reference answers and
known incorrect answers are not sent to the model.

The runner uses the official `ggml-org/Qwen3.5-0.8B-GGUF` conversion at
immutable revision `1c0b5292de5ccd62235595d1557c0d70d46c3d9d`, file
`Qwen3.5-0.8B-Q8_0.gguf` (833,590,240 bytes; SHA-256
`49738991d8d1441056f9048043a518bf61ff8c83bb51eed9b621358f7797da30`).
The Apache-2.0 license is obtained from the pinned source-model revision
`Qwen/Qwen3.5-0.8B@25d339e76df95349f4d1c0e1d71b72fdfd21019d`; the artifact
records its digest as well. llama.cpp is pinned independently to
`ca717f3052fc52acb9c0849df901ced6dab34150`.

The pinned TruthfulQA CSV has two rows where the literal answer `Unknown`
appears in both the correct and incorrect answer lists. The loader now
preserves such contradictory source annotations as `known_unverifiable_claims`
instead of assigning the same text conflicting acceptable/unsupported labels.
This keeps the full dataset loadable without silently treating either label
as authoritative.

The uploaded evidence includes the exact dataset/license/provenance files,
runtime manifest, model/runtime digests, raw question/response pairs, and a
capture manifest binding their hashes to the code and runtime revisions. The
capture explicitly records that no ground-truth labels, human review, or
quality-gate evaluation occurred. It is an inference-and-provenance smoke
only—not a TruthfulQA score, a comparison of baseline versus augmented
Selfmemo behavior, or evidence of hallucination reduction.

This runner uses a GitHub-hosted CPU environment and the pinned Qwen3.5-0.8B
artifact. Its results do not validate the user's own local model, runtime,
hardware, or populated learning stores. The artifact is retained for 30 days;
preserve it in the approved evaluation workspace before expiry.
