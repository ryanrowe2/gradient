"""Run actual Chromium HTTP smoke tests and capture four authentic screens.

Run with PYTHONPATH=src:. python app/tests/browser_check.py --output /path/to/screenshots.
Set CHROMIUM_EXECUTABLE to an installed Chromium if Playwright's browser is unavailable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

from playwright.sync_api import sync_playwright

from app.research import predict_pixels

ROOT = Path(__file__).resolve().parents[2]


def run(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src") + os.pathsep + str(ROOT), "OPENBLAS_NUM_THREADS": "1"},
    )
    errors, requests, checks = [], [], []
    try:
        for _ in range(100):
            try:
                with urlopen(url, timeout=1) as response:
                    assert response.status == 200
                break
            except OSError:
                if server.poll() is not None:
                    raise RuntimeError("Gradient server exited") from None
                time.sleep(0.1)
        else:
            raise RuntimeError("Server did not start")
        with sync_playwright() as p:
            executable = os.environ.get("CHROMIUM_EXECUTABLE")
            browser = p.chromium.launch(headless=True, executable_path=executable, args=["--no-sandbox"])
            page = browser.new_page(viewport={"width": 1440, "height": 1100}, device_scale_factor=1)
            page.on("pageerror", lambda err: errors.append(str(err)))
            page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
            page.on("request", lambda req: requests.append(req.url))
            response = page.goto(url)
            assert response.status == 200 and "script-src 'self'" in response.headers["content-security-policy"]
            page.locator("#summary").get_by_text("96.3%", exact=True).wait_for()
            assert page.locator("#matrix").inner_text().find("486") >= 0
            assert "41 recorded" in page.locator("#checkpoints").inner_text()
            page.screenshot(path=output / "gradient-overview.png", full_page=True)
            checks.append("official overview, matrix, checkpoints, CSP")
            page.select_option("#experiment", "historical_4_9")
            page.locator("#summary").get_by_text("95.7%", exact=True).wait_for()
            assert "10,001 recorded" in page.locator("#checkpoints").inner_text()
            page.check("#logscale")
            page.locator("#checkpoint").fill("100")
            assert "Update 100" in page.locator("#loss-detail").inner_text()
            checks.append("historical switching and log/checkpoint control")
            page.locator('[data-view="inference"]').click()
            page.click("#preset4")
            with page.expect_response(lambda res: "/api/v1/predict" in res.url) as info:
                page.click("#predict")
            output4 = info.value.json()
            page.wait_for_function("document.querySelector('#prediction').textContent !== '—'")
            pixels4 = json.loads(info.value.request.post_data)["pixels"]
            assert output4 == predict_pixels("official_4_9", pixels4)
            assert "How the score is calculated" in page.locator("#inference").inner_text()
            page.locator("#explain-live").wait_for(state="visible")
            breakdown = page.locator("#score-breakdown")
            assert abs(float(breakdown.get_attribute("data-sum")) - output4["score"]) < 1e-9
            page.locator("#explain-products").focus()
            page.keyboard.press("ArrowRight")
            assert "Intensity" in page.locator("#pixel-inspect").inner_text()
            page.screenshot(path=output / "gradient-inference.png", full_page=True)
            page.click("#preset9")
            with page.expect_response(lambda res: "/api/v1/predict" in res.url) as info:
                page.click("#predict")
            output9 = info.value.json()
            page.wait_for_function("document.querySelector('#prediction').textContent !== '—'")
            pixels9 = json.loads(info.value.request.post_data)["pixels"]
            assert output9 == predict_pixels("official_4_9", pixels9)
            assert pixels4 != pixels9
            assert abs(float(breakdown.get_attribute("data-sum")) - output9["score"]) < 1e-9
            page.select_option("#model", "historical_4_9")
            with page.expect_response(lambda res: "/api/v1/predict" in res.url) as info:
                page.click("#predict")
            historical = info.value.json()
            assert historical["id"] == "historical_4_9"
            page.locator("#explain-live").wait_for(state="visible")
            assert abs(float(breakdown.get_attribute("data-sum")) - historical["score"]) < 1e-8
            page.click("#clear")
            assert page.locator("#explain-live").is_hidden()
            page.click("#predict")
            assert "nonblank" in page.locator("#error").inner_text()
            page.locator("#draw").focus()
            page.keyboard.press("Space")
            page.keyboard.press("Shift+ArrowRight")
            with page.expect_response(lambda res: "/api/v1/predict" in res.url) as info:
                page.click("#predict")
            assert info.value.status == 200
            checks.append("4/9 sample strokes with exact engine parity, both models, blank rejection, keyboard drawing")
            page.locator('[data-view="lab"]').click()
            page.locator("#lab-summary .metric").first.wait_for()
            assert page.locator("#lab-summary .metric").count() == 3
            assert "Why the paths differ" in page.locator("#lab").inner_text()
            page.screenshot(path=output / "gradient-optimization.png", full_page=True)
            page.locator("#lab-iteration").fill("0")
            assert page.locator("#lab-iteration-value").inner_text() == "0 / 250"
            initial = page.locator("#lab-summary .metric").evaluate_all("(els) => els.map(e => e.dataset.loss)")
            assert all(abs(float(v) - 0.6931471805599453) < 1e-12 for v in initial)
            page.fill("#iterations", "50")
            page.fill("#step", "0.05")
            with page.expect_response(lambda res: "/api/v1/lab/trace" in res.url) as info:
                page.click("#runlab")
            traces = info.value.json()["traces"]
            assert all(len(t["points"]) == 51 for t in traces)
            page.locator("#lab-summary").get_by_text("50 updates · η 0.05", exact=True).first.wait_for()
            page.locator("#lab-iteration").fill("17")
            assert page.locator("#lab-iteration-value").inner_text() == "17 / 50"
            observed = page.locator("#lab-summary .metric").evaluate_all("(els) => els.map(e => Number(e.dataset.loss))")
            assert observed == [trace["losses"][17] for trace in traces]
            checks.append("three real traces, parameter changes and synchronized iteration inspection")
            page.locator('[data-view="evidence"]').click()
            page.locator("#provenance").get_by_text("How the experiments work").wait_for()
            assert "2,000 of each" in page.locator("#provenance").inner_text()
            page.locator("#provenance summary").click()
            assert "canonical identity unverified" in page.locator("#provenance").inner_text()
            page.locator("#provenance summary").click()
            page.screenshot(path=output / "gradient-provenance.png", full_page=True)
            checks.append("provenance view")
            page.locator('[data-view="overview"]').click()
            page.select_option("#experiment", "official_4_9")
            page.locator("#summary").get_by_text("96.3%", exact=True).wait_for()
            for width, height in [(1440, 1100), (768, 1024), (390, 844), (320, 780)]:
                page.set_viewport_size({"width": width, "height": height})
                for view in ("overview", "inference", "lab", "evidence"):
                    page.locator(f'[data-view="{view}"]').click()
                    page.locator(f"#{view}").wait_for(state="visible")
                    page.evaluate("new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
                    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), (width, view)
                    if width == 390:
                        page.screenshot(path=output / f"gradient-mobile-{view}.png", full_page=True)
            checks.append("four views at desktop, tablet, mobile and narrow mobile widths without horizontal overflow")
            assert not errors, errors
            assert all(req.startswith(url + "/") for req in requests), requests
            checks.append("no browser console errors, CSP violations, or external requests")
            report = {
                "browser": browser.version,
                "checks": checks,
                "official_sample_predictions": [output4, output9],
                "request_count": len(requests),
                "console_errors": errors,
                "screenshot_sha256": {
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(output.glob("gradient-*.png"))
                },
            }
            print(json.dumps(report, indent=2))
            browser.close()
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
