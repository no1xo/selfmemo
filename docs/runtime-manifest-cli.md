# Local runtime manifest CLI

The repository provides a standard-library-only CLI for creating and locally
verifying the schema-v2 model/runtime sidecar.

## 1. Prepare a local input file

Copy runtime-manifest-input.example.json to a private local JSON file. Replace
all placeholder values with the actual model source URI, full immutable model
repository revision, exact license identifier, local model shard paths,
auxiliary artifact paths, and llama.cpp binary/source paths.

- model_paths: every model weight shard; use a one-item list for a single-file model.
- auxiliary_paths: every additional file that can affect inference, such as
  lookup/PLE caches, draft weights, or adapters.
- runtime_binary_path: exact llama-server binary used for evaluation.
- runtime_source_path: optional llama.cpp Git checkout; when supplied, the CLI
  resolves its full HEAD commit with git. Otherwise provide runtime_revision.
- runtime_version: optional; null causes the CLI to execute the binary with
  --version and capture its output.
- hardware and server_options: include GPU/VRAM and exact generation/server
  settings. Do not include secrets or absolute paths in these metadata objects.

The input file may contain local absolute paths because it stays on the local
machine. Those paths are not copied into the generated manifest.

## 2. Generate and verify

From the repository checkout:

    python scripts/create_runtime_manifest.py --config /path/to/private-input.json --output /path/to/runtime-manifest.json

The CLI hashes every model shard, auxiliary artifact, and runtime binary;
creates the manifest; reloads it; and re-hashes the exact file set before
reporting success. It prints only schema version, file counts, runtime binary
SHA-256, and manifest SHA-256. It refuses to overwrite an existing output
unless --force is explicitly supplied.

## 3. Preserve the evidence

Keep the generated runtime-manifest.json with the evaluation artifacts and
upload that sidecar to the approved evaluation workspace. Do not upload the
private input JSON: it contains local filesystem paths.

The manifest is an integrity record, not a digital signature. The local CLI
proves that the declared files matched the manifest when it ran; it does not
prove that the inference server actually loaded those files or settings.
Preserve the exact server launch log/config separately.
