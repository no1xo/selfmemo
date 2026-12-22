from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import subprocess
import sys
import time
from threading import Thread
import traceback
from urllib.request import urlopen

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = Path(os.environ.get("UI_ARTIFACT_DIR", "ui-artifacts"))
ARTIFACTS.mkdir(parents=True, exist_ok=True)
BASE_URL = "http://127.0.0.1:8765"



class _MockOpenAIHandler(BaseHTTPRequestHandler):
    requests: list[dict[str, object]] = []

    def log_message(self, _format: str, *args: object) -> None:
        return

    def do_GET(self) -> None:
        if self.path != "/v1/models":
            self.send_error(404)
            return
        payload = {"data": [{"id": "mock-model", "object": "model"}]}
        raw = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        request = json.loads(self.rfile.read(length))
        self.requests.append({"authorization": self.headers.get("Authorization"), **request})
        payload = {
            "id": "chatcmpl-browser-fixture",
            "object": "chat.completion",
            "model": "mock-model",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": f"fixture reply {len(self.requests)}"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        }
        raw = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def wait_for_server(process: subprocess.Popen[bytes]) -> None:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Selfmemo server exited early with code {process.returncode}")
        try:
            with urlopen(BASE_URL + "/api/status", timeout=1) as response:
                if response.status == 200:
                    return
        except Exception:
            time.sleep(0.25)
    raise TimeoutError("Selfmemo web console did not become ready")


def main() -> int:
    data_dir = ARTIFACTS.parent / "selfmemo-ui-sqlite-data"
    process = subprocess.Popen(
        [
            sys.executable, "-m", "selfmemo.web_console",
            "--host", "127.0.0.1", "--port", "8765",
            "--data-dir", str(data_dir), "--test-root", str(ROOT / "tests"),
        ],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
    )
    _MockOpenAIHandler.requests = []
    mock_server = ThreadingHTTPServer(("127.0.0.1", 8766), _MockOpenAIHandler)
    mock_thread = Thread(target=mock_server.serve_forever, daemon=True)
    mock_thread.start()
    failures: list[str] = []
    page_errors: list[str] = []
    console_errors: list[str] = []
    expected_console_errors: list[str] = []
    failed_requests: list[str] = []
    http_failures: list[str] = []
    expected_http_failures: list[str] = []
    expecting_connection_failure = False
    trace_artifacts: list[str] = []
    page = None
    browser = None
    context = None
    tracing_started = False
    scenario_count = 0
    try:
        wait_for_server(process)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=False)
            try:
                context = browser.new_context(
                    viewport={"width": 1440, "height": 1000},
                    device_scale_factor=1,
                )
                context.tracing.start(screenshots=True, snapshots=True, sources=True)
                tracing_started = True
                page = context.new_page()
                page.on("pageerror", lambda error: page_errors.append(str(error)))
                page.on(
                    "console",
                    lambda message: (
                        expected_console_errors.append(message.text)
                        if expecting_connection_failure and "status of 400" in message.text
                        else console_errors.append(message.text)
                    ) if message.type == "error" else None,
                )
                page.on(
                    "requestfailed",
                    lambda request: failed_requests.append(
                        f"{request.method} {request.url}: {request.failure}"
                    ),
                )
                page.on(
                    "response",
                    lambda response: (
                        expected_http_failures.append(f"{response.status} {response.url}")
                        if expecting_connection_failure and response.status == 400 and response.url.endswith("/api/action")
                        else http_failures.append(f"{response.status} {response.request.method} {response.url}")
                    ) if response.status >= 400 else None,
                )
                response = page.goto(BASE_URL, wait_until="domcontentloaded", timeout=20_000)
                if response is None or response.status != 200:
                    raise RuntimeError(
                        f"Console navigation returned HTTP {None if response is None else response.status}"
                    )
                page.get_by_text("Selfmemo / Test Console").wait_for(state="visible", timeout=15_000)
                page.locator("#installEmbedding").wait_for(state="visible", timeout=5_000)
                page.locator("#loadCachedEmbedding").wait_for(state="visible", timeout=5_000)
                if page.locator("#embeddingModel option").count() < 2:
                    failures.append("Expected both supported multilingual embedding model choices.")
                if page.locator("#promptGreeting").count() != 1 or page.locator("#promptFactual").count() != 1:
                    failures.append("Live Chat test prompt presets are missing.")
                page.locator("#promptFactual").click()
                if not page.locator("#chatAugmented").is_checked() or page.locator("#chatAllowGuidanceOnly").is_checked():
                    failures.append("Factual test prompt should enable strict evidence-gated augmented mode.")
                page.locator("#promptGreeting").click()
                if page.locator("#chatAugmented").is_checked():
                    failures.append("Greeting test prompt should use ordinary chat mode.")
                page.locator("#promptLearning").click()
                if not page.locator("#chatAugmented").is_checked() or not page.locator("#chatAllowGuidanceOnly").is_checked():
                    failures.append("Learning-recall preset should enable augmented guidance-only mode.")
                page.wait_for_function(
                    "() => document.querySelector('#connection')?.textContent.trim() === 'API connected'",
                    timeout=20_000,
                )
                page.wait_for_function(
                    "() => document.querySelectorAll('#e2eScenarios button').length >= 5",
                    timeout=20_000,
                )
                runtime_details = page.locator("#runtimeDetails")
                if runtime_details.get_attribute("open") is not None:
                    failures.append("Verbose runtime JSON should be collapsed on initial load")
                page.get_by_text("Runtime details", exact=True).click()
                if runtime_details.get_attribute("open") is None or not page.locator("#status").is_visible():
                    failures.append("Runtime details disclosure did not reveal the status payload")
                page.get_by_text("Runtime details", exact=True).click()
                if runtime_details.get_attribute("open") is not None:
                    failures.append("Runtime details disclosure did not collapse after activation")
                page.screenshot(path=str(ARTIFACTS / "01-console-overview.png"), full_page=False)

                # Exercise operator text entry, multipart file upload, and lexical retrieval.
                page.locator("#ragTextTitle").fill("Browser RAG text note")
                page.locator("#ragTextContent").fill("Distinctive browser RAG content for local lexical search.")
                page.locator("#ragAddText").click()
                page.wait_for_function(
                    "() => document.querySelector('#ragWorkspaceResult').textContent.includes('Browser RAG text note')"
                )
                page.wait_for_function(
                    "() => document.querySelector('#ragDocumentList').textContent.includes('Browser RAG text note')",
                    timeout=10_000,
                )
                if "Browser RAG text note" not in page.locator("#ragDocumentList").inner_text():
                    failures.append("Pasted text was not added to the indexed document list.")
                page.locator("#ragFileInput").set_input_files({
                    "name": "browser-upload.txt",
                    "mimeType": "text/plain",
                    "buffer": b"Multipart browser upload contains a distinctive local indexing phrase.",
                })
                page.locator("#ragUploadFile").click()
                page.wait_for_function(
                    "() => !document.querySelector('#ragUploadFile').disabled && document.querySelector('#ragWorkspaceResult').textContent.includes('browser-upload.txt')",
                    timeout=20_000,
                )
                if "browser-upload.txt" not in page.locator("#ragDocumentList").inner_text():
                    failures.append("Uploaded source file was not added to the indexed document list.")
                page.locator("#ragSearchMode").select_option("lexical")
                page.locator("#ragSearchQuery").fill("distinctive local indexing phrase")
                page.locator("#ragSearch").click()
                page.wait_for_function(
                    "() => document.querySelector('#ragWorkspaceResult').textContent.includes('distinctive local indexing phrase')",
                    timeout=10_000,
                )
                page.screenshot(path=str(ARTIFACTS / "02-rag-document-workspace.png"), full_page=False)

                page.get_by_role("button", name="Test Center", exact=True).click()
                operation = page.locator("#operation")
                operation.select_option("test.catalog")
                page.locator("#execute").click()
                page.wait_for_function(
                    "() => document.querySelector('#result').textContent !== 'No operation executed.'"
                )
                catalog_text = page.locator("#result").inner_text()
                json.loads(catalog_text)
                page.screenshot(path=str(ARTIFACTS / "02-test-center-catalog.png"), full_page=False)

                operation.select_option("test.run")
                page.locator("#args").fill(json.dumps({"group": "console"}))
                previous_result = page.locator("#result").inner_text()
                page.locator("#execute").click()
                page.wait_for_function(
                    "(previous) => { const b = document.querySelector('#execute'); const t = document.querySelector('#result').textContent; return !b.disabled && t && t !== previous; }",
                    arg=previous_result,
                    timeout=120_000,
                )
                run_result = json.loads(page.locator("#result").inner_text())
                group_result = run_result.get("result", {})
                if not run_result.get("ok") or not group_result.get("successful", False):
                    failures.append(f"Test Center console group reported failures: {run_result}")
                page.screenshot(path=str(ARTIFACTS / "03-test-center-run.png"), full_page=False)

                page.wait_for_function(
                    "() => document.querySelectorAll('#e2eScenarios button').length > 0",
                    timeout=20_000,
                )
                scenario_buttons = page.locator("#e2eScenarios button")
                scenario_count = scenario_buttons.count()
                if scenario_count < 4:
                    failures.append(f"Expected at least four E2E scenarios, found {scenario_count}")
                for index in range(scenario_count):
                    button = scenario_buttons.nth(index)
                    label = button.inner_text()
                    if button.get_attribute("data-requires-model") == "true":
                        continue
                    button.click()
                    page.wait_for_function(
                        "(target) => { const b = [...document.querySelectorAll('#e2eScenarios button')].find(item => item.textContent.trim() === target.trim()); const t = document.querySelector('#e2eResult').textContent; return b && !b.disabled && t && !t.startsWith('Running '); }",
                        arg=label,
                        timeout=60_000,
                    )
                    result = json.loads(page.locator("#e2eResult").inner_text())
                    if result.get("status") != "passed":
                        failures.append(f"E2E scenario {label!r} failed: {result}")
                    safe_label = "".join(
                        ch.lower() if ch.isalnum() else "-" for ch in label
                    ).strip("-")
                    page.screenshot(
                        path=str(ARTIFACTS / f"04-e2e-{index + 1}-{safe_label}.png"),
                        full_page=False,
                    )

                # Restore ordinary chat after validating the preset toggles, then exercise the fixture endpoint.
                page.locator("#chatAllowGuidanceOnly").uncheck()
                page.locator("#chatAugmented").uncheck()
                # Exercise the Live Model Chat UI against a deterministic local OpenAI-compatible fixture.
                page.locator("#chatBaseUrl").fill("http://127.0.0.1:8766/v1")
                page.locator("#chatApiKey").fill("browser-fixture-secret")
                page.locator("#chatModel").fill("mock-model")
                page.locator("#testChatConnection").click()
                page.get_by_text("Connected · mock-model", exact=False).wait_for(timeout=15_000)
                page.locator("#chatInput").fill("first turn")
                page.locator("#sendChat").click()
                page.get_by_text("fixture reply 1", exact=False).wait_for(timeout=15_000)
                page.locator("#chatInput").fill("second turn")
                page.locator("#sendChat").click()
                page.get_by_text("fixture reply 2", exact=False).wait_for(timeout=15_000)
                if len(_MockOpenAIHandler.requests) != 2:
                    failures.append(f"Expected two direct chat requests, got {len(_MockOpenAIHandler.requests)}")
                else:
                    second_messages = _MockOpenAIHandler.requests[1].get("messages", [])
                    if [item.get("role") for item in second_messages] != ["user", "assistant", "user"]:
                        failures.append(f"Multi-turn history was not preserved: {second_messages}")
                    if any(item.get("authorization") != "Bearer browser-fixture-secret" for item in _MockOpenAIHandler.requests):
                        failures.append("Configured API key was not sent as a Bearer authorization header")
                page.screenshot(path=str(ARTIFACTS / "05-live-chat-multiturn.png"), full_page=False)

                page.locator("#chatAugmented").check()
                page.locator("#chatAugmentedOptions").wait_for(state="visible")
                page.locator("#chatRetrievalMode").select_option("hybrid")
                if page.locator("#chatRetrievalMode").input_value() != "hybrid":
                    failures.append("Hybrid retrieval mode was not selectable")
                page.locator("#chatRetrievalMode").select_option("lexical")
                page.locator("#chatMemoryLimit").fill("0")
                page.locator("#chatRagLimit").fill("0")
                page.locator("#chatContextBudget").fill("1024")
                page.locator("#chatInput").fill("What is the capital of France?")
                page.locator("#sendChat").click()
                page.get_by_text("No model response was generated because the evidence gate required abstention.", exact=False).wait_for(timeout=20_000)
                if len(_MockOpenAIHandler.requests) != 2:
                    failures.append("Evidence-gate abstention unexpectedly invoked the model provider")
                if "No provider inference was performed" not in page.locator("#chatMeta").inner_text():
                    failures.append("Abstention UI did not disclose that provider inference was skipped")
                page.screenshot(path=str(ARTIFACTS / "06-live-chat-augmented-abstention.png"), full_page=False)

                page.locator("#clearChat").click()
                if page.locator("#chatMessages").inner_text().strip() != "Conversation cleared.":
                    failures.append("Clear conversation did not reset the chat transcript")
                if page.locator("#chatConnection").inner_text() != "Not connected":
                    failures.append("Clear conversation did not reset connection status")

                page.locator("#chatBaseUrl").fill("http://127.0.0.1:1/v1")
                expecting_connection_failure = True
                page.locator("#testChatConnection").click()
                page.get_by_text("Connection failed", exact=True).wait_for(timeout=10_000)
                if "could not connect" not in page.locator("#chatProbeResult").inner_text().lower():
                    failures.append("Connection failure did not expose a useful diagnostic")
                # The UI status update can precede Chromium's console event for the
                # same failed fetch. Keep the probe classified as expected until
                # both browser events have had a bounded chance to arrive.
                event_deadline = time.monotonic() + 3
                while time.monotonic() < event_deadline and (
                    not expected_http_failures or not expected_console_errors
                ):
                    time.sleep(0.05)
                expecting_connection_failure = False
                if len(expected_http_failures) != 1:
                    failures.append(f"Expected one handled connection-probe HTTP 400, got {expected_http_failures}")
                if len(expected_console_errors) != 1:
                    failures.append(f"Expected one classified connection-probe console error, got {expected_console_errors}")

                # Validate tablet navigation, keyboard focus visibility, and page geometry.
                page.set_viewport_size({"width": 768, "height": 1024})
                nav = page.get_by_role("navigation", name="Console capabilities")
                nav.wait_for(state="visible")
                page.locator("nav button[aria-current='page']").focus()
                page.keyboard.press("Tab")
                keyboard_focus_visible = page.evaluate(
                    "document.activeElement.matches(':focus-visible') && "
                    "document.activeElement.closest('nav') !== null"
                )
                if not keyboard_focus_visible:
                    failures.append("Keyboard navigation did not expose a visible focus target inside capability navigation")
                tablet_width = page.evaluate("document.documentElement.scrollWidth")
                tablet_viewport_width = page.evaluate("window.innerWidth")
                if tablet_width > tablet_viewport_width + 1:
                    failures.append(f"Tablet layout has horizontal page overflow: {tablet_width}px > {tablet_viewport_width}px")
                page.screenshot(path=str(ARTIFACTS / "08-tablet-navigation.png"), full_page=False)

                # Validate the responsive navigation and page geometry at a phone viewport.
                page.set_viewport_size({"width": 390, "height": 844})
                page.get_by_role("navigation", name="Console capabilities").wait_for(state="visible")
                page.get_by_role("button", name="Memory lifecycle", exact=True).click()
                if page.locator("#heading").inner_text() != "Memory lifecycle":
                    failures.append("Mobile capability navigation did not switch the workspace")
                if page.locator("nav button[aria-current='page']").count() != 1:
                    failures.append("Active mobile navigation item is not exposed with aria-current")
                page_width = page.evaluate("document.documentElement.scrollWidth")
                viewport_width = page.evaluate("window.innerWidth")
                if page_width > viewport_width + 1:
                    failures.append(f"Mobile layout has horizontal page overflow: {page_width}px > {viewport_width}px")
                page.screenshot(path=str(ARTIFACTS / "07-mobile-navigation.png"), full_page=False)
                page.set_viewport_size({"width": 1440, "height": 1000})
            except Exception as exc:
                failures.append(f"Browser UI smoke failed: {type(exc).__name__}: {exc}")
                if context is not None and tracing_started:
                    try:
                        trace_path = ARTIFACTS / "99-failure-trace.zip"
                        context.tracing.stop(path=str(trace_path))
                        trace_artifacts.append(trace_path.name)
                        tracing_started = False
                    except Exception as trace_error:
                        failures.append(f"Could not save Playwright trace: {trace_error}")
                if page is not None and not page.is_closed():
                    try:
                        page.screenshot(
                            path=str(ARTIFACTS / "99-failure-state.png"),
                            full_page=False,
                        )
                    except Exception:
                        pass
            finally:
                if context is not None:
                    if tracing_started:
                        context.tracing.stop()
                        tracing_started = False
                    context.close()
                    context = None
                if browser is not None:
                    browser.close()
                    browser = None

        failures.extend(f"Browser JavaScript error: {error}" for error in page_errors)
        failures.extend(f"Browser console error: {error}" for error in console_errors)
        failures.extend(f"Browser request failed: {error}" for error in failed_requests)
        failures.extend(f"Browser HTTP failure: {error}" for error in http_failures)
        report = {
            "browser": "Chromium",
            "display": os.environ.get("DISPLAY", "unset"),
            "viewport": {"width": 1440, "height": 1000},
            "e2e_scenarios": scenario_count,
            "browser_errors": page_errors,
            "console_errors": console_errors,
            "expected_console_errors": expected_console_errors,
            "failed_requests": failed_requests,
            "http_failures": http_failures,
            "expected_http_failures": expected_http_failures,
            "trace_artifacts": trace_artifacts,
            "failures": failures,
            "screenshots": sorted(path.name for path in ARTIFACTS.glob("*.png")),
        }
        (ARTIFACTS / "ui-smoke-report.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        return 1 if failures else 0
    except Exception as exc:
        failures.append(f"UI runner setup failed: {type(exc).__name__}: {exc}")
        failures.append(traceback.format_exc(limit=8))
        if context is not None and tracing_started:
            try:
                trace_path = ARTIFACTS / "99-failure-trace.zip"
                context.tracing.stop(path=str(trace_path))
                trace_artifacts.append(trace_path.name)
                tracing_started = False
            except Exception as trace_error:
                failures.append(f"Could not save Playwright trace: {trace_error}")
        report = {
            "browser": "Chromium",
            "display": os.environ.get("DISPLAY", "unset"),
            "e2e_scenarios": scenario_count,
            "browser_errors": page_errors,
            "failures": failures,
            "screenshots": sorted(path.name for path in ARTIFACTS.glob("*.png")),
        }
        (ARTIFACTS / "ui-smoke-report.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        return 1
    finally:
        if context is not None:
            context.close()
            context = None
        if browser is not None:
            browser.close()
        mock_server.shutdown()
        mock_server.server_close()
        mock_thread.join(timeout=5)
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


if __name__ == "__main__":
    raise SystemExit(main())
