"""Local Gradient API, fixed asset routes, bounded JSON, no external requests."""

from __future__ import annotations

import json
import re
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.types import ASGIApp, Receive, Scope, Send

from . import research as r

STATIC = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(_app):
    r.load_experiments()
    yield


app = FastAPI(title="Gradient", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)


class LocalRequestGuard:
    """Validate raw authority and resource limits before framework URL parsing."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        pairs = scope.get("headers", [])
        hosts = [value for name, value in pairs if name.lower() == b"host"]
        origins = [value for name, value in pairs if name.lower() == b"origin"]
        status, detail = 0, ""
        if len(pairs) > 100 or sum(len(k) + len(v) for k, v in pairs) > 16384:
            status, detail = 431, "Request headers too large"
        elif len(scope.get("query_string", b"")) > 8192 or len(scope.get("raw_path") or b"") > 8192:
            status, detail = 414, "Request target too large"
        elif not scope.get("path", "").startswith("/"):
            status, detail = 400, "Invalid request path"
        elif len(hosts) != 1 or len(origins) > 1:
            status, detail = 400, "Invalid authority or duplicate Origin"
        else:
            authority = hosts[0].lower()
            match = re.fullmatch(rb"(?:127\.0\.0\.1|localhost|\[::1\]|testserver)(?::([0-9]{1,5}))?", authority)
            if match is None or (match[1] is not None and not 1 <= int(match[1]) <= 65535):
                status, detail = 400, "Invalid host header"
            elif origins and origins[0] != scope["scheme"].encode("ascii") + b"://" + authority:
                status, detail = 403, "Cross-origin request rejected"
        if status:
            await JSONResponse({"detail": detail}, status_code=status)(scope, receive, send)
            return
        await self.app(scope, receive, send)


@app.middleware("http")
async def headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["Content-Security-Policy"] = (
        "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
        "connect-src 'self'; font-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'"
    )
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(ValueError)
async def value_error(_request, exc):
    return JSONResponse({"detail": str(exc)}, status_code=422)


@app.exception_handler(FloatingPointError)
async def numerical_error(_request, _exc):
    return JSONResponse({"detail": "Numerical operation exceeded the supported range"}, status_code=422)


async def body(request: Request, fields: set[str]) -> dict:
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
        raise HTTPException(415, "JSON required")
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > 8192:
            raise HTTPException(413, "Request too large")
        data.extend(chunk)

    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Duplicate JSON key")
        return obj

    try:
        value = json.loads(
            data, object_pairs_hook=unique, parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Nonfinite JSON"))
        )
    except (ValueError, UnicodeError, RecursionError):
        raise HTTPException(400, "Malformed JSON") from None
    if not isinstance(value, dict) or set(value) != fields:
        raise HTTPException(422, "Unexpected request fields")
    return value


@app.get("/")
def home():
    return FileResponse(STATIC / "index.html", media_type="text/html")


@app.get("/assets/{name}")
def asset(name: str):
    if name not in {"main.js", "style.css"}:
        raise HTTPException(404)
    return FileResponse(STATIC / name, media_type={"main.js": "text/javascript", "style.css": "text/css"}[name])


@app.get("/api/v1/experiments")
def experiments():
    return [r.summary(name) for name in r.IDS]


@app.get("/api/v1/experiments/{name}")
def experiment(name: str):
    _, arr = r.experiment(name)
    return {**r.summary(name), "iteration": arr["iteration"].tolist(), "objective": arr["objective"].tolist()}


@app.get("/api/v1/experiments/{name}/weights")
def weights(name: str):
    _, arr = r.experiment(name)
    w = arr["weights"]
    return {"weights": w[:784].reshape(28, 28).tolist(), "bias": float(w[-1]) if len(w) == 785 else None}


@app.post("/api/v1/predict")
async def predict(request: Request):
    values = await body(request, {"model", "pixels"})
    return await run_in_threadpool(r.predict_pixels, values["model"], values["pixels"])


@app.post("/api/v1/lab/trace")
async def lab(request: Request):
    values = await body(request, {"step", "iterations"})
    return await run_in_threadpool(r.lab, values["step"], values["iterations"])


@app.get("/api/v1/evidence")
def evidence():
    return {
        "baseline": "62410bdf35133cac93c2eebb9ddce14725a30c05",
        "execution_commit": "bc5bb830ebbc33a42bac24f56e28b94310cb6842",
        "source_sha256": r.SOURCE_SHA,
        "scientific_run": 43321505201,
        "regression_run": 43725482375,
        "manifest": r.verify_evidence(),
        "dataset": "OpenML 554 loader observed; canonical identity unverified",
        "historical_report": "July 18, 2024; rounded 96% reported, original shuffle not recorded",
        "hosted_regression": "294 passed on each of Python 3.10, 3.12 and 3.13 at baseline",
        "boundary": (
            "Recovered trained weights and predictions; no fresh full MNIST retraining "
            "or independent re-scoring of archived images."
        ),
    }


# Register last so raw authority checks run before other application middleware.
app.add_middleware(LocalRequestGuard)
