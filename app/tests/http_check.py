"""Real local Uvicorn HTTP integration smoke test (without Chromium)."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from app.research import predict_pixels

ROOT = Path(__file__).resolve().parents[2]


def main():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src") + os.pathsep + str(ROOT)},
    )
    checks = []

    def request(path, *, data=None, headers=None):
        body = json.dumps(data).encode() if data is not None else None
        actual = {**({"content-type": "application/json"} if data is not None else {}), **(headers or {})}
        try:
            response = urlopen(Request(base + path, data=body, headers=actual), timeout=10)
        except HTTPError as exc:
            response = exc
        with response:
            return response.status, response.headers, response.read()

    try:
        for _ in range(100):
            try:
                status, _, _ = request("/")
                assert status == 200
                break
            except OSError:
                if server.poll() is not None:
                    raise RuntimeError("Application exited") from None
                time.sleep(0.1)
        else:
            raise RuntimeError("Application did not start")
        for path, expected in [
            ("/", "text/html"),
            ("/assets/style.css", "text/css"),
            ("/assets/main.js", "text/javascript"),
            ("/api/v1/experiments", "application/json"),
            ("/api/v1/evidence", "application/json"),
        ]:
            status, headers, raw = request(path)
            assert status == 200 and expected in headers["Content-Type"] and raw
            assert "script-src 'self'" in headers["Content-Security-Policy"]
            assert headers["X-Content-Type-Options"] == "nosniff"
            checks.append(path)
        for model, correct, count in [("historical_4_9", 957, 10001), ("official_4_9", 963, 41)]:
            status, _, raw = request("/api/v1/experiments/" + model)
            report = json.loads(raw)
            assert status == 200 and report["evaluation"]["correct"] == correct
            assert len(report["objective"]) == count
            status, _, raw = request("/api/v1/experiments/" + model + "/weights")
            assert status == 200 and len(json.loads(raw)["weights"]) == 28
            pixels = list(range(256)) * 3 + list(range(16))
            status, _, raw = request("/api/v1/predict", data={"model": model, "pixels": pixels})
            assert status == 200 and json.loads(raw) == predict_pixels(model, pixels)
            checks.append(model + " metrics, coefficients, actual prediction")
        status, _, raw = request("/api/v1/lab/trace", data={"step": 0.02, "iterations": 250})
        traces = json.loads(raw)["traces"]
        assert status == 200 and all(len(t["points"]) == 251 for t in traces)
        checks.append("three full live synthetic traces")
        assert request("/api/v1/predict", data={"model": "bad", "pixels": [0] * 784})[0] == 422
        assert (
            request(
                "/api/v1/predict",
                data={"model": "official_4_9", "pixels": [0] * 784},
                headers={"origin": "https://example.invalid"},
            )[0]
            == 403
        )
        assert request("/assets/unknown")[0] == 404
        checks.append("invalid request, cross-origin and asset rejection")
        print(json.dumps({"passed": len(checks), "checks": checks}, indent=2))
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


if __name__ == "__main__":
    main()
