from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import time
import traceback
import urllib.request
from pathlib import Path


def request_json(url: str, payload: dict | None = None, timeout: float = 240) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def wait_ready(url: str, process: subprocess.Popen, label: str, timeout: float = 180) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"{label} exited with code {process.returncode}")
        try:
            request_json(url, timeout=3)
            return
        except Exception:
            time.sleep(1)
    raise TimeoutError(f"{label} did not become ready")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llama-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--console-port", type=int, default=8765)
    parser.add_argument("--report", default="live-llama-integration-report.json")
    args = parser.parse_args()

    report = {
        "test": "selfmemo-client-to-llama-server-real-model",
        "model_repository": "ggml-org/Qwen3.5-0.8B-GGUF",
        "quantization": "Q4_0",
        "transport": "HTTP OpenAI-compatible API",
        "checks": [],
        "status": "failed",
    }
    started = time.monotonic()
    console = None
    try:
        with tempfile.TemporaryDirectory(prefix="selfmemo-llama-live-") as data_dir:
            console = subprocess.Popen(
                [
                    "selfmemo-web", "--host", "127.0.0.1",
                    "--port", str(args.console_port), "--data-dir", data_dir,
                    "--test-root", "./tests",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
            )
            try:
                root = f"http://127.0.0.1:{args.console_port}"
                wait_ready(root + "/api/status", console, "Selfmemo console")

                models = request_json(args.llama_url + "/models").get("data", [])
                model = next(
                    (item.get("id") for item in models
                     if isinstance(item, dict) and item.get("id")),
                    None,
                )
                if not model:
                    raise AssertionError(f"llama-server returned no model ID: {models}")
                report["model_id"] = model
                report["checks"].append({"name": "llama_server_models_endpoint", "status": "passed"})

                def action(operation: str, values: dict) -> dict:
                    result = request_json(
                        root + "/api/action",
                        {"operation": operation, "args": values},
                    )
                    if result.get("ok") is not True:
                        raise AssertionError(f"{operation} failed: {result}")
                    return result["result"]

                common = {
                    "base_url": args.llama_url,
                    "model": model,
                    "temperature": 0,
                    "max_tokens": 192,
                }
                discovery = action("generation.models", common)
                if model not in discovery.get("models", []):
                    raise AssertionError(f"Selfmemo model discovery failed: {discovery}")
                report["checks"].append({"name": "selfmemo_model_discovery", "status": "passed"})

                direct_started = time.monotonic()
                direct = action(
                    "generation.chat",
                    {
                        **common,
                        "system_prompt": "Answer the user directly in plain text. Do not think aloud.",
                        "messages": [{
                            "role": "user",
                            "content": "Reply with the exact token QWEN35_LIVE_OK.",
                        }],
                    },
                )
                direct_elapsed = time.monotonic() - direct_started
                direct_text = direct.get("text")
                if (
                    direct.get("provider") != "llama.cpp"
                    or not isinstance(direct_text, str)
                    or not direct_text.strip()
                    or direct.get("finish_reason") == "length"
                ):
                    raise AssertionError(f"Real inference returned no complete answer: {direct}")
                report["direct_inference"] = {
                    "provider": direct.get("provider"),
                    "model": direct.get("model"),
                    "finish_reason": direct.get("finish_reason"),
                    "usage": direct.get("usage"),
                    "elapsed_seconds": round(direct_elapsed, 3),
                    "response_text": direct_text[:500],
                }
                report["checks"].append({"name": "selfmemo_direct_real_inference", "status": "passed"})

                multi_started = time.monotonic()
                first_turn = action(
                    "generation.chat",
                    {
                        **common,
                        "system_prompt": "Answer directly in plain text. Follow exact-token instructions.",
                        "messages": [{
                            "role": "user",
                            "content": "Reply with the exact token MULTITURN_QWEN_35 and nothing else.",
                        }],
                    },
                )
                first_turn_text = first_turn.get("text")
                if (
                    first_turn.get("provider") != "llama.cpp"
                    or not isinstance(first_turn_text, str)
                    or "MULTITURN_QWEN_35" not in first_turn_text
                    or first_turn.get("finish_reason") == "length"
                ):
                    raise AssertionError(
                        f"First real conversation turn did not produce the required token: {first_turn}"
                    )

                multi = action(
                    "generation.chat",
                    {
                        **common,
                        "system_prompt": "Answer directly in plain text. Repeat requested tokens exactly.",
                        "messages": [
                            {"role": "user", "content": "Reply with the exact token MULTITURN_QWEN_35 and nothing else."},
                            {"role": "assistant", "content": first_turn_text},
                            {"role": "user", "content": "Repeat the token from your previous answer exactly."},
                        ],
                    },
                )
                multi_text = multi.get("text")
                if (
                    multi.get("provider") != "llama.cpp"
                    or not isinstance(multi_text, str)
                    or "MULTITURN_QWEN_35" not in multi_text
                    or multi.get("finish_reason") == "length"
                ):
                    raise AssertionError(
                        f"Second real conversation turn did not recall the prior model response: {multi}"
                    )
                report["multi_turn"] = {
                    "provider": multi.get("provider"),
                    "model": multi.get("model"),
                    "finish_reason": multi.get("finish_reason"),
                    "usage": multi.get("usage"),
                    "elapsed_seconds": round(time.monotonic() - multi_started, 3),
                    "first_turn_response": first_turn_text[:500],
                    "second_turn_response": multi_text[:500],
                    "history_message_count": 3,
                    "history_token_recall_observed": True,
                }
                report["checks"].append({"name": "selfmemo_multiturn_real_inference", "status": "passed"})

                augmented = action(
                    "generation.chat_augmented",
                    {
                        **common,
                        "context_budget": 1024,
                        "memory_limit": 0,
                        "rag_limit": 0,
                        "retrieval_mode": "lexical",
                        "messages": [{"role": "user", "content": "What is the capital of France?"}],
                    },
                )
                if augmented.get("abstained") is not True or augmented.get("response") is not None:
                    raise AssertionError(f"Expected evidence-gate abstention: {augmented}")
                report["augmented_abstention"] = {
                    "abstained": True,
                    "response": None,
                    "reasons": augmented.get("abstention_reasons", []),
                }
                report["checks"].append({"name": "augmented_evidence_gate_abstention", "status": "passed"})
                report["status"] = "passed"
            finally:
                console.terminate()
                try:
                    console.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    console.kill()
                    console.wait(timeout=5)
                if console.stdout:
                    output = console.stdout.read()
                    if output:
                        report["console_log_tail"] = output[-4000:]
    except Exception as exc:
        report["failure"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()[-8000:]
        if console is not None and console.poll() is None:
            console.terminate()
            try:
                console.wait(timeout=5)
            except subprocess.TimeoutExpired:
                console.kill()
                console.wait(timeout=5)
        if console is not None and console.stdout:
            try:
                output = console.stdout.read()
                if output:
                    report["console_log_tail"] = output[-4000:]
            except Exception:
                pass
    report["elapsed_seconds"] = round(time.monotonic() - started, 3)
    Path(args.report).write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
