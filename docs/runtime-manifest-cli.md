# Local model/runtime manifest generation

**Status:** merged via PR #106 (`37bd725b839d98ad945df433e443ee6276f928a6`). PR CI Run #1097 and post-merge main CI Run #1098 passed.

The local CLI creates and verifies a schema-v2 manifest without third-party
dependencies or network access.

## Prepare the private input JSON

Copy runtime-manifest-input.example.json to a local file outside the repository.
Fill in the exact model source URI, full 40/64-character source revision,
license identifier, every model shard, every auxiliary inference file, and the
runtime binary. Relative file paths are resolved from the directory containing
the private input JSON.

The CLI can discover two runtime facts:

- If runtime_version is null, it runs the configured binary with --version.
- If runtime_revision is null and runtime_source_path points to the matching
  llama.cpp Git checkout, it runs git rev-parse HEAD.

If the runtime binary was built from a different source checkout, provide the
full build revision explicitly. The binary SHA-256 is always computed from the
exact binary file. The CLI cannot prove that the binary was built from the
declared source tree; preserve build evidence separately.

## Run

From the repository root:

    python scripts/create_runtime_manifest.py --config /path/to/private-input.json --output /path/to/runtime-manifest.json

The CLI:

1. Validates the input JSON keys and required values.
2. Hashes all model shards, auxiliary artifacts, and the runtime binary.
3. Creates a schema-v2 manifest and verifies the exact local file set.
4. Reloads the written sidecar and verifies all files again.
5. Prints only the schema version, file counts, runtime binary digest, and
   manifest digest.

An existing output is not overwritten unless --force is passed. The temporary
output is verified before it replaces the destination.

## Preserve the evidence

Keep runtime-manifest.json with the evaluation artifacts. Upload only this
sidecar to the approved evaluation workspace; do not upload the private input
JSON because it contains local filesystem paths.

The manifest is an integrity record, not a digital signature. It records the
files that were hashed locally, but it cannot prove the inference server
actually loaded those files or used the declared settings. Preserve the exact
server launch log/config separately.


## GitHub-hosted runner evidence versus a local sidecar

The Qwen runtime-validation workflow also creates and verifies a schema-v2
manifest on a GitHub-hosted runner. That manifest describes only the exact
model file downloaded and runtime binary built inside that ephemeral runner.
It is valid evidence for that workflow run and its uploaded evidence artifact;
it is **not** a manifest of files on a developer workstation.

Do not copy a runner manifest and present it as proof of a local installation.
For a local evaluation, run the CLI above on the machine that owns the exact
model shards, auxiliary inference files, and runtime binary that will be used.
The resulting sidecar must be generated from those files and the actual
runtime options. Keep the private input JSON local; preserve and share only the
verified `runtime-manifest.json`.

The two workflows are complementary:

- **Runner validation:** proves that the pinned, reproducible CI model/runtime
  pair can start, perform a real inference request, and produce a valid
  schema-v2 manifest.
- **Local validation:** binds the actual local model/runtime file set and
  declared options to the evaluation artifacts.

Neither manifest is a digital signature or proof that a particular inference
process loaded the declared files. Preserve the server launch evidence and
runtime configuration separately, and never infer factuality improvement from
a successful runtime smoke test.
