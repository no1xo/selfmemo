from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback
from urllib.request import urlopen

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = Path(os.environ.get("UI_ARTIFACT_DIR", "ui-chat-artifacts"))
ARTIFACTS.mkdir(parents=True, exist_ok=True)
CONSOLE_URL = "http://127.0.0.1:8765"
MODEL_REQUESTS: list[dict] = []
REQUEST_LOCK = threading.Lock()


class ModelHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, _format: str, *args) -> None:
        return

    def _send(self, status: int, payload: dict) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path in {"/models", "/v1/models"}:
            self._send(200, {"object": "list", "data": [{"id": "fixture-model", "object": "model"}]})
        else:
            self._send(404, {"error": {"message": "not found"}})

    def do_POST(self) -> None:
        if self.path not in {"/chat/completions", "/v1/chat/completions"}:
            self._send(404, {"error": {"message": "not found"}})
            return
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        with REQUEST_LOCK:
            MODEL_REQUESTS.append({
                "payload": payload,
                "authorization": self.headers.get("Authorization"),
            })
            turn = len(MODEL_REQUESTS)
        self._send(200, {
            "id": f"chatcmpl-fixture-{turn}",
            "object": "chat.completion",
            "model": "fixture-model",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": f"Fixture response {turn}"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 8, "completion_tokens": 3, "total_tokens": 11},
        })


def wait_for_console(process: subprocess.Popen) -> None:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Selfmemo console exited with code {process.returncode}")
        try:
            with urlopen(CONSOLE_URL + "/api/status", timeout=1) as response:
                if response.status == 200:
                    return
        except Exception:
            time.sleep(0.25)
    raise TimeoutError("Selfmemo console did not become ready")


def main() -> int:
    model_server = ThreadingHTTPServer(("127.0.0.1", 0), ModelHandler)
    model_thread = threading.Thread(target=model_server.serve_forever, daemon=True)
    model_thread.start()
    model_url = f"http://127.0.0.1:{model_server.server_port}/v1"
    data_dir = ARTIFACTS.parent / "selfmemo-chat-sqlite-data"
    process = subprocess.Popen(
        [
            sys.executable, "-m", "selfmemo.web_console",
            "--host", "127.0.0.1", "--port", "8765",
            "--data-dir", str(data_dir), "--test-root", str(ROOT / "tests"),
        ],
        cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
    )
    failures: list[str] = []
    page_errors: list[str] = []
    console_errors: list[str] = []
    expected_console_errors: list[str] = []
    failed_requests: list[str] = []
    http_failures: list[str] = []
    expected_http_failures: list[str] = []
    expecting_connection_failure = False
    screenshots: list[str] = []
    browser = context = page = None
    tracing = False
    try:
        wait_for_console(process)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=False)
            context = browser.new_context(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
            context.tracing.start(screenshots=True, snapshots=True, sources=True)
            tracing = True
            page = context.new_page()
            page.on("pageerror", lambda error: page_errors.append(str(error)))
            page.on(
                "console",
                lambda message: (
                    expected_console_errors.append(message.text)
                    if expecting_connection_failure and "status of a 400" in message.text
                    else console_errors.append(message.text)
                ) if message.type == "error" else None,
            )
            page.on("requestfailed", lambda request: failed_requests.append(f"{request.method} {request.url}: {request.failure}"))
            page.on(
                "response",
                lambda response: (
                    expected_http_failures.append(f"{response.status} {response.url}")
                    if expecting_connection_failure and response.status == 400 and response.url.endswith("/api/action")
                    else http_failures.append(f"{response.status} {response.url}")
                ) if response.status >= 400 else None,
            )
            response = page.goto(CONSOLE_URL, wait_until="domcontentloaded", timeout=20_000)
            assert response is not None and response.status == 200
            page.get_by_text("Selfmemo / Test Console").wait_for(state="visible")
            page.get_by_text("Live Model Chat", exact=True).wait_for(state="visible")
            page.locator("#chatBaseUrl").fill(model_url)
            page.locator("#chatApiKey").fill("browser-fixture-secret")
            page.locator("#chatModel").fill("fixture-model")
            page.screenshot(path=str(ARTIFACTS / "01-live-chat-default.png"), full_page=True)
            screenshots.append("01-live-chat-default.png")

            page.locator("#testChatConnection").click()
            page.get_by_text("Connected · fixture-model · selected model found", exact=False).wait_for(timeout=10_000)
            assert page.locator("#chatConnection").inner_text() == "Connected"
            page.screenshot(path=str(ARTIFACTS / "02-model-connection.png"), full_page=True)
            screenshots.append("02-model-connection.png")

            page.locator("#chatInput").fill("First turn: explain the fixture.")
            page.locator("#sendChat").click()
            page.get_by_text("Fixture response 1", exact=True).wait_for(timeout=10_000)
            page.locator("#chatInput").fill("Second turn: continue.")
            page.locator("#sendChat").click()
            page.get_by_text("Fixture response 2", exact=True).wait_for(timeout=10_000)
            with REQUEST_LOCK:
                direct_requests = list(MODEL_REQUESTS)
            assert len(direct_requests) == 2, direct_requests
            second_messages = direct_requests[1]["payload"]["messages"]
            assert [item["role"] for item in second_messages[-3:]] == ["user", "assistant", "user"], second_messages
            assert second_messages[-2]["content"] == "Fixture response 1"
            assert all(item["authorization"] == "Bearer browser-fixture-secret" for item in direct_requests)
            page.screenshot(path=str(ARTIFACTS / "03-multiturn-chat.png"), full_page=True)
            screenshots.append("03-multiturn-chat.png")

            page.locator("#chatAugmented").check()
            assert not page.locator("#chatAugmentedOptions").is_hidden()
            page.locator("#chatRetrievalMode").select_option("hybrid")
            assert page.locator("#chatRetrievalMode").input_value() == "hybrid"
            page.locator("#chatRetrievalMode").select_option("lexical")
            page.locator("#chatMemoryLimit").fill("0")
            page.locator("#chatRagLimit").fill("0")
            page.locator("#chatContextBudget").fill("1024")
            page.locator("#chatInput").fill("What is the verified answer to an unsupported factual question?")
            page.locator("#sendChat").click()
            page.get_by_text("No model response was generated because the evidence gate required abstention.", exact=False).wait_for(timeout=10_000)
            page.get_by_text("No provider inference was performed.", exact=False).wait_for(timeout=10_000)
            with REQUEST_LOCK:
                assert len(MODEL_REQUESTS) == 2, "Abstention must happen before provider inference."
            page.screenshot(path=str(ARTIFACTS / "04-augmented-abstention.png"), full_page=True)
            screenshots.append("04-augmented-abstention.png")

            page.locator("#clearChat").click()
            assert "Conversation cleared." in page.locator("#chatMessages").inner_text()
            assert page.locator("#chatMessages").inner_text().count("Fixture response") == 0
            page.screenshot(path=str(ARTIFACTS / "05-cleared-conversation.png"), full_page=True)
            screenshots.append("05-cleared-conversation.png")

            page.locator("#chatAugmented").uncheck()
            page.locator("#chatBaseUrl").fill("http://127.0.0.1:1/v1")
            expecting_connection_failure = True
            page.locator("#testChatConnection").click()
            page.get_by_text("Connection failed", exact=True).wait_for(timeout=10_000)
            assert "could not connect" in page.locator("#chatProbeResult").inner_text().lower()
            expecting_connection_failure = False
            assert len(expected_http_failures) == 1, expected_http_failures
            page.screenshot(path=str(ARTIFACTS / "06-connection-error.png"), full_page=True)
            screenshots.append("06-connection-error.png")

            context.tracing.stop()
            tracing = False
            context.close()
            context = None
            browser.close()
            browser = None

        failures.extend(f"Browser page error: {item}" for item in page_errors)
        failures.extend(f"Browser console error: {item}" for item in console_errors)
        failures.extend(f"Browser request failed: {item}" for item in failed_requests)
        report = {
            "browser": "Chromium",
            "display": os.environ.get("DISPLAY", "unset"),
            "viewport": {"width": 1440, "height": 1000},
            "checks": [
                "live chat panel renders",
                "OpenAI-compatible model discovery succeeds",
                "API key is sent as Bearer authorization",
                "two-turn conversation history is preserved",
                "augmented controls and retrieval modes are interactive",
                "evidence gate abstains before provider inference",
                "clear conversation removes rendered transcript",
                "connection failure is surfaced without an uncaught browser error",
            ],
            "model_requests": len(MODEL_REQUESTS),
            "page_errors": page_errors,
            "console_errors": console_errors,
            "expected_console_errors": expected_console_errors,
            "failed_requests": failed_requests,
            "http_failures": http_failures,
            "expected_http_failures": expected_http_failures,
            "failures": failures,
            "screenshots": screenshots,
        }
        (ARTIFACTS / "ui-chat-report.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        return 1 if failures else 0
    except Exception as exc:
        failures.append(f"{type(exc).__name__}: {exc}")
        failures.append(traceback.format_exc(limit=10))
        if context is not None and tracing:
            try:
                context.tracing.stop(path=str(ARTIFACTS / "99-failure-trace.zip"))
                tracing = False
            except Exception as trace_error:
                failures.append(f"Could not save Playwright trace: {trace_error}")
        if page is not None and not page.is_closed():
            try:
                page.screenshot(path=str(ARTIFACTS / "99-failure-state.png"), full_page=True)
            except Exception:
                pass
        report = {
            "browser": "Chromium",
            "display": os.environ.get("DISPLAY", "unset"),
            "model_requests": len(MODEL_REQUESTS),
            "page_errors": page_errors,
            "console_errors": console_errors,
            "failed_requests": failed_requests,
            "failures": failures,
            "screenshots": sorted(item.name for item in ARTIFACTS.glob("*.png")),
        }
        (ARTIFACTS / "ui-chat-report.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        return 1
    finally:
        if context is not None:
            if tracing:
                try:
                    context.tracing.stop()
                except Exception:
                    pass
            context.close()
        if browser is not None:
            browser.close()
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
        model_server.shutdown()
        model_server.server_close()
        model_thread.join(timeout=5)


if __name__ == "__main__":
    raise SystemExit(main())
