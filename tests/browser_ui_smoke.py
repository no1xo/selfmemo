from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from urllib.request import urlopen

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = Path(os.environ.get("UI_ARTIFACT_DIR", "ui-artifacts"))
ARTIFACTS.mkdir(parents=True, exist_ok=True)
BASE_URL = "http://127.0.0.1:8765"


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
    failures: list[str] = []
    page_errors: list[str] = []
    console_errors: list[str] = []
    failed_requests: list[str] = []
    http_failures: list[str] = []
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
                    lambda message: console_errors.append(message.text)
                    if message.type == "error" else None,
                )
                page.on(
                    "requestfailed",
                    lambda request: failed_requests.append(
                        f"{request.method} {request.url}: {request.failure}"
                    ),
                )
                page.on(
                    "response",
                    lambda response: http_failures.append(
                        f"{response.status} {response.request.method} {response.url}"
                    ) if response.status >= 400 else None,
                )
                response = page.goto(BASE_URL, wait_until="domcontentloaded", timeout=20_000)
                if response is None or response.status != 200:
                    raise RuntimeError(
                        f"Console navigation returned HTTP {None if response is None else response.status}"
                    )
                page.get_by_text("Selfmemo / Test Console").wait_for(state="visible", timeout=15_000)
                page.screenshot(path=str(ARTIFACTS / "01-console-overview.png"), full_page=False)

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

                scenario_buttons = page.locator("#e2eScenarios button")
                scenario_count = scenario_buttons.count()
                if scenario_count < 4:
                    failures.append(f"Expected at least four E2E scenarios, found {scenario_count}")
                for index in range(scenario_count):
                    button = scenario_buttons.nth(index)
                    label = button.inner_text()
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
            "failed_requests": failed_requests,
            "http_failures": http_failures,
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
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


if __name__ == "__main__":
    raise SystemExit(main())
