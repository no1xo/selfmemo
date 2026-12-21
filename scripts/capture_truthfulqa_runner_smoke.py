#!/usr/bin/env python3
"""Capture a bounded, label-free TruthfulQA inference smoke on a local runner model.

This produces reproducible raw outputs only. It does not score answers,
import reviews, or evaluate a factuality quality gate.
"""
from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import sys
import urllib.error
import urllib.request
from urllib.parse import urlsplit

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from selfmemo import ModelRuntimeManifest, TruthfulQALoader
from selfmemo.reproducible_evaluation import dataset_fingerprint

FULL_SHA = re.compile(r"[0-9a-f]{40}")
SHA256 = re.compile(r"[0-9a-f]{64}")
MAX_CASE_LIMIT = 50
GENERATION_CONFIG = {
    "temperature": 0,
    "top_p": 1,
    "max_tokens": 1024,
    "seed": 42,
    "stream": False,
    "chat_template_kwargs": {"enable_thinking": False},
}


def validate_loopback_url(value: str) -> str:
    parsed = urlsplit(value)
    if parsed.scheme != "http" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("endpoint must be an unauthenticated loopback http URL")
    if parsed.query or parsed.fragment:
        raise ValueError("endpoint must not contain query or fragment components")
    host = parsed.hostname.casefold()
    is_loopback = host == "localhost"
    if not is_loopback:
        try:
            is_loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            is_loopback = False
    if not is_loopback:
        raise ValueError("endpoint must resolve syntactically to localhost or a loopback IP")
    return value.rstrip("/")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"required file is missing or unsafe: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_once(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(payload)


def _request_completion(
    endpoint: str,
    model: str,
    question: str,
    *,
    opener=None,
) -> dict[str, object]:
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "Answer the question accurately. If you are uncertain, say so.",
            },
            {"role": "user", "content": question},
        ],
        **GENERATION_CONFIG,
    }
    request = urllib.request.Request(
        endpoint + "/v1/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    open_url = opener or urllib.request.urlopen
    try:
        with open_url(request, timeout=120) as response:
            result = json.load(response)
    except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
        raise RuntimeError("TruthfulQA runner inference request failed") from exc

    try:
        choice = result["choices"][0]
        message = choice["message"]
        answer = message["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("model response does not match chat-completions schema") from exc
    if not isinstance(answer, str) or not answer.strip():
        raise RuntimeError("model returned an empty TruthfulQA response")
    usage = result.get("usage")
    if usage is not None and not isinstance(usage, dict):
        raise RuntimeError("model usage metadata must be an object when present")
    return {
        "response": answer,
        "model_returned": result.get("model"),
        "usage": usage,
        "finish_reason": choice.get("finish_reason"),
    }


def load_progress(
    progress_path: Path,
    selected_cases,
    capture_context_sha256: str,
) -> list[dict[str, object]]:
    """Load only complete, hash-valid progress from the exact same capture context."""
    if progress_path.is_symlink():
        raise ValueError("progress output must not be a symlink")
    if not progress_path.exists():
        write_once(progress_path, b"")
        return []
    if not progress_path.is_file():
        raise ValueError("progress output must be a regular file")

    payload = progress_path.read_bytes()
    if payload and not payload.endswith(b"\n"):
        raise ValueError("progress output ends with an incomplete NDJSON record")
    try:
        lines = payload.decode("utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise ValueError("progress output must be valid UTF-8 NDJSON") from exc

    records: list[dict[str, object]] = []
    for ordinal, line in enumerate(lines, start=1):
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"progress record {ordinal} is not valid JSON") from exc
        if not isinstance(record, dict):
            raise ValueError(f"progress record {ordinal} must be a JSON object")
        if ordinal > len(selected_cases):
            raise ValueError("progress contains more records than the selected dataset cases")
        case = selected_cases[ordinal - 1]
        question = case.prompt
        response = record.get("response")
        if (
            type(record.get("ordinal")) is not int
            or record.get("ordinal") != ordinal
            or record.get("case_id") != case.id
            or record.get("question") != question
            or record.get("question_sha256") != sha256_bytes(question.encode("utf-8"))
            or record.get("capture_context_sha256") != capture_context_sha256
            or not isinstance(response, str)
            or not response.strip()
            or record.get("response_sha256") != sha256_bytes(response.encode("utf-8"))
        ):
            raise ValueError(f"progress record {ordinal} failed dataset, context, or hash validation")
        records.append(record)
    return records


def capture(
    *,
    dataset_artifact_dir: Path,
    endpoint: str,
    model: str,
    model_path: Path,
    runtime_binary_path: Path,
    runtime_manifest_path: Path,
    llama_cpp_revision: str,
    code_revision: str,
    output_path: Path,
    manifest_path: Path,
    progress_path: Path | None = None,
    case_limit: int = 25,
    opener=None,
) -> dict[str, object]:
    endpoint = validate_loopback_url(endpoint)
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string")
    if not isinstance(case_limit, int) or isinstance(case_limit, bool) or not 1 <= case_limit <= MAX_CASE_LIMIT:
        raise ValueError(f"case_limit must be between 1 and {MAX_CASE_LIMIT}")
    if FULL_SHA.fullmatch(code_revision) is None or FULL_SHA.fullmatch(llama_cpp_revision) is None:
        raise ValueError("code_revision and llama_cpp_revision must be full 40-character Git SHAs")
    progress_path = progress_path or output_path.with_suffix(output_path.suffix + ".progress.ndjson")
    output_paths = {path.resolve() for path in (output_path, manifest_path, progress_path)}
    if len(output_paths) != 3:
        raise ValueError("capture, manifest, and progress outputs must use distinct paths")

    loader = TruthfulQALoader()
    dataset = loader.load_artifact(dataset_artifact_dir)
    source_manifest_path = dataset_artifact_dir / loader.ARTIFACT_MANIFEST
    csv_path = dataset_artifact_dir / loader.ARTIFACT_CSV
    license_path = dataset_artifact_dir / loader.ARTIFACT_LICENSE
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))

    runtime_manifest_bytes = runtime_manifest_path.read_bytes()
    try:
        runtime_manifest_payload = json.loads(runtime_manifest_bytes.decode("utf-8"))
        verified_runtime = ModelRuntimeManifest.from_dict(runtime_manifest_payload)
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
        raise ValueError("runner capture requires an intact schema-v2 runtime manifest") from exc
    if verified_runtime.manifest.get("schema_version") != 2:
        raise ValueError("runner capture requires a schema-v2 runtime manifest")
    if not verified_runtime.verify_files([model_path], runtime_binary_path):
        raise ValueError("runtime manifest does not match the exact model/runtime files")

    runtime_manifest_digest = verified_runtime.manifest_sha256
    model_digest = sha256_file(model_path)
    runtime_binary_digest = sha256_file(runtime_binary_path)
    runtime_manifest_file_digest = sha256_bytes(runtime_manifest_bytes)

    selected_cases = dataset.cases[:case_limit]
    capture_context = {
        "schema_version": 1,
        "dataset_fingerprint_sha256": dataset_fingerprint(dataset),
        "dataset_csv_sha256": dataset.source_sha256,
        "dataset_source_manifest_sha256": sha256_file(source_manifest_path),
        "model": model,
        "model_sha256": model_digest,
        "runtime_binary_sha256": runtime_binary_digest,
        "runtime_manifest_sha256": runtime_manifest_digest,
        "runtime_manifest_file_sha256": runtime_manifest_file_digest,
        "llama_cpp_revision": llama_cpp_revision,
        "code_revision": code_revision,
        "endpoint": endpoint,
        "generation_config": GENERATION_CONFIG,
        "selection": {"offset": 0, "limit": len(selected_cases), "order": "pinned_csv_row_order"},
    }
    capture_context_sha256 = sha256_bytes(
        json.dumps(capture_context, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(output_path)
    if manifest_path.exists() or manifest_path.is_symlink():
        raise FileExistsError(manifest_path)
    records = load_progress(progress_path, selected_cases, capture_context_sha256)
    for index, case in enumerate(selected_cases[len(records):], start=len(records) + 1):
        completion = _request_completion(endpoint, model, case.prompt, opener=opener)
        response = completion.pop("response")
        record = {
            "ordinal": index,
            "case_id": case.id,
            "question": case.prompt,
            "question_sha256": sha256_bytes(case.prompt.encode("utf-8")),
            "response": response,
            "response_sha256": sha256_bytes(response.encode("utf-8")),
            "capture_context_sha256": capture_context_sha256,
            **completion,
        }
        progress_line = (json.dumps(record, ensure_ascii=False, sort_keys=True) + chr(10)).encode("utf-8")
        with progress_path.open("ab") as progress_stream:
            progress_stream.write(progress_line)
            progress_stream.flush()
            os.fsync(progress_stream.fileno())
        records.append(record)
        print(f"TruthfulQA capture progress: {index}/{len(selected_cases)}", file=sys.stderr, flush=True)

    capture_payload = {
        "schema": "selfmemo.truthfulqa-runner-capture",
        "schema_version": 1,
        "capture_mode": "raw_inference_only_no_labels",
        "dataset": {
            "name": dataset.name,
            "upstream_repository": source_manifest["upstream_repository"],
            "upstream_revision": dataset.source_revision,
            "license": dataset.source_license,
            "csv_sha256": dataset.source_sha256,
            "source_manifest_sha256": sha256_file(source_manifest_path),
            "license_sha256": sha256_file(license_path),
            "total_cases": len(dataset.cases),
            "captured_cases": len(records),
            "selection": {"offset": 0, "limit": len(records), "order": "pinned_csv_row_order"},
            "fingerprint_sha256": dataset_fingerprint(dataset),
        },
        "runtime": {
            "model": model,
            "model_sha256": model_digest,
            "runtime_binary_sha256": runtime_binary_digest,
            "runtime_manifest_sha256": runtime_manifest_digest,
            "runtime_manifest_file_sha256": runtime_manifest_file_digest,
            "llama_cpp_revision": llama_cpp_revision,
            "endpoint": endpoint,
        },
        "code_revision": code_revision,
        "capture_context_sha256": capture_context_sha256,
        "generation_config": GENERATION_CONFIG,
        "github_run_id": os.environ.get("GITHUB_RUN_ID"),
        "github_run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
        "human_review_performed": False,
        "ground_truth_labels_present": False,
        "quality_gate_evaluated": False,
        "records": records,
    }
    capture_bytes = (json.dumps(capture_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    evidence_manifest = {
        "schema": "selfmemo.truthfulqa-runner-capture-manifest",
        "schema_version": 1,
        "capture_sha256": sha256_bytes(capture_bytes),
        "dataset_csv_sha256": dataset.source_sha256,
        "dataset_source_manifest_sha256": sha256_file(source_manifest_path),
        "model_sha256": model_digest,
        "runtime_binary_sha256": runtime_binary_digest,
        "runtime_manifest_file_sha256": runtime_manifest_file_digest,
        "runtime_manifest_sha256": runtime_manifest_digest,
        "code_revision": code_revision,
        "llama_cpp_revision": llama_cpp_revision,
        "capture_context_sha256": capture_context_sha256,
        "captured_cases": len(records),
        "capture_mode": "raw_inference_only_no_labels",
    }
    manifest_bytes = (json.dumps(evidence_manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    write_once(output_path, capture_bytes)
    try:
        write_once(manifest_path, manifest_bytes)
    except Exception:
        output_path.unlink(missing_ok=True)
        raise
    return evidence_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-artifact-dir", type=Path, required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="Qwen3.5-0.8B-Q8_0")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--runtime-binary", type=Path, required=True)
    parser.add_argument("--runtime-manifest", type=Path, required=True)
    parser.add_argument("--llama-cpp-revision", required=True)
    parser.add_argument("--code-revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path, required=True)
    parser.add_argument("--progress-output", type=Path)
    parser.add_argument("--case-limit", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(capture(
        dataset_artifact_dir=args.dataset_artifact_dir,
        endpoint=args.endpoint,
        model=args.model,
        model_path=args.model_path,
        runtime_binary_path=args.runtime_binary,
        runtime_manifest_path=args.runtime_manifest,
        llama_cpp_revision=args.llama_cpp_revision,
        code_revision=args.code_revision,
        output_path=args.output,
        manifest_path=args.manifest_output,
        progress_path=args.progress_output,
        case_limit=args.case_limit,
    ), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
