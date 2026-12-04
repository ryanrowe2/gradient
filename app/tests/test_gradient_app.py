"""Numerical parity, evidence integrity, HTTP and input contracts."""

import shutil

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import research as r
from app.main import app
from mnist_optimization.evaluation import metrics
from mnist_optimization.logistic import logistic_loss, predict, scores
from mnist_optimization.optimizers import optimize


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.mark.parametrize("name,correct,count,updates", [(r.IDS[0], 957, 1000, 10000), (r.IDS[1], 963, 4000, 2000)])
def test_archived_results(name, correct, count, updates):
    report, arr = r.experiment(name)
    assert metrics(arr["y_test"], arr["y_pred_test"]) == report["evaluation"]
    assert report["evaluation"]["correct"] == correct
    assert len(arr["train_indices"]) == count
    assert arr["iteration"][-1] == updates
    assert not arr["weights"].flags.writeable


@pytest.mark.parametrize("name", r.IDS)
@pytest.mark.parametrize("pixels", [[0] * 784, [255] * 784, list(range(256)) * 3 + list(range(16))])
def test_prediction_parity(name, pixels):
    _, arr = r.experiment(name)
    x = np.array(pixels, dtype=float).reshape(1, -1)
    historical = name == r.IDS[0]
    if not historical:
        x = np.column_stack((x * (1 / 255), np.ones(1)))
    out = r.predict_pixels(name, pixels)
    assert out["score"] == scores(x, arr["weights"])[0]
    assert out["label"] == {-1: 4, 0: None, 1: 9}[predict(x, arr["weights"], historical_sign=historical)[0]]


@pytest.mark.parametrize("method", r.METHODS)
@pytest.mark.parametrize("step,iterations", [(0.02, 250), (0.001, 1), (0.2, 30)])
def test_trace_parity(method, step, iterations):
    x, y = r.synthetic_data()
    trace = r.trace(method, step, iterations)
    expected = optimize(x, y, method=method, step_size=step, iterations=iterations, record_every=1)
    np.testing.assert_array_equal(trace["points"][-1], expected.weights)
    np.testing.assert_array_equal(trace["losses"], expected.losses)
    assert len(trace["points"]) == iterations + 1


def test_field_is_actual_loss():
    data = r.lab(0.02, 15)
    x, y = r.synthetic_data()
    grid = data["grid"]
    assert grid["loss"][10][19] == logistic_loss([grid["x"][19], grid["y"][10]], x, y)
    assert len(grid["loss"]) == 31


@pytest.mark.parametrize("filename", list(r.EXPECTED) + ["manifest.json"])
def test_evidence_tamper(tmp_path, filename):
    root = tmp_path / "evidence"
    shutil.copytree(r.EVIDENCE, root)
    path = root / filename
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ValueError):
        r.verify_evidence(root)


def test_extra_evidence(tmp_path):
    root = tmp_path / "evidence"
    shutil.copytree(r.EVIDENCE, root)
    (root / "extra").write_text("no")
    with pytest.raises(ValueError):
        r.verify_evidence(root)


@pytest.mark.parametrize(
    "path",
    [
        "/",
        "/assets/style.css",
        "/assets/main.js",
        "/api/v1/experiments",
        "/api/v1/experiments/historical_4_9",
        "/api/v1/experiments/official_4_9/weights",
        "/api/v1/evidence",
    ],
)
def test_http_get(client, path):
    response = client.get(path)
    assert response.status_code == 200
    assert "script-src 'self'" in response.headers["Content-Security-Policy"]
    assert "unsafe-inline" not in response.headers["Content-Security-Policy"]
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["cache-control"] == "no-store"


@pytest.mark.parametrize("path", ["/assets/unknown", "/assets/../evidence/manifest.json", "/docs", "/openapi.json"])
def test_no_unlisted_assets(client, path):
    assert client.get(path).status_code == 404


def test_host_and_origin(client):
    assert client.get("/", headers={"host": "evil.example"}).status_code == 400
    assert (
        client.post(
            "/api/v1/predict", json={"model": r.IDS[0], "pixels": [0] * 784}, headers={"origin": "https://evil.example"}
        ).status_code
        == 403
    )


@pytest.mark.parametrize(
    "pixels", [[], [0] * 783, [0] * 785, [True] * 784, [0.0] * 784, [-1] * 784, [256] * 784, ["0"] * 784]
)
def test_invalid_pixels(client, pixels):
    assert client.post("/api/v1/predict", json={"model": r.IDS[0], "pixels": pixels}).status_code == 422


@pytest.mark.parametrize("name", ["../official_4_9", "x", 9, [], {}])
def test_invalid_model(client, name):
    assert client.post("/api/v1/predict", json={"model": name, "pixels": [0] * 784}).status_code == 422


@pytest.mark.parametrize(
    "step,iterations",
    [(0, 1), (0.21, 1), (True, 1), ("0.02", 1), (0.02, 0), (0.02, 251), (0.02, True), (0.02, 1.0), (10**100, 1)],
)
def test_invalid_lab(client, step, iterations):
    assert client.post("/api/v1/lab/trace", json={"step": step, "iterations": iterations}).status_code == 422


def test_http_request_limits(client):
    h = {"content-type": "application/json"}
    assert client.post("/api/v1/predict", content=b"x" * 8193, headers=h).status_code == 413
    assert client.post("/api/v1/predict", content=b"{}").status_code == 415
    assert client.post("/api/v1/predict", content=b'{"model":1,"model":2}', headers=h).status_code == 400
    assert client.post("/api/v1/predict", content=b'{"pixels":[NaN]}', headers=h).status_code == 400
    assert client.post("/api/v1/predict", json={"model": r.IDS[0], "pixels": [0] * 784, "path": "x"}).status_code == 422


def test_http_live_outputs(client):
    p = client.post("/api/v1/predict", json={"model": r.IDS[0], "pixels": [0] * 784}).json()
    assert p["tie"] and p["label"] is None
    response = client.post("/api/v1/lab/trace", json={"step": 0.02, "iterations": 250})
    assert response.status_code == 200
    output = response.json()
    assert output["provenance"].endswith("not_mnist")
    assert all(len(t["points"]) == 251 for t in output["traces"])
    assert all(t["losses"][-1] < t["losses"][0] for t in output["traces"])


def test_symlinked_evidence_manifest(tmp_path):
    root = tmp_path / "evidence"
    shutil.copytree(r.EVIDENCE, root)
    original = root / "manifest.json"
    external = tmp_path / "external.json"
    original.rename(external)
    original.symlink_to(external)
    with pytest.raises(ValueError, match="Symlinked evidence manifest"):
        r.verify_evidence(root)


@pytest.mark.parametrize(
    "authority",
    [
        "localhost:80/path",
        "localhost:1?x",
        "localhost:0",
        "localhost:65536",
        "localhost:abc",
        "localhost:80#x",
        "localhost:80@evil.example",
        "localhost:",
    ],
)
def test_malformed_local_authority(client, authority):
    assert client.get("/", headers={"host": authority}).status_code == 400


@pytest.mark.parametrize("authority", ["localhost", "127.0.0.1:8000", "[::1]:8000"])
def test_valid_local_authority(client, authority):
    assert client.get("/", headers={"host": authority}).status_code == 200


def test_duplicate_authority_and_origin(client):
    assert client.get("/", headers=[("host", "localhost"), ("host", "evil.example")]).status_code == 400
    assert (
        client.get("/", headers=[("origin", "http://testserver"), ("origin", "http://evil.example")]).status_code == 400
    )


def test_oversized_header_and_query(client):
    assert client.get("/", headers={"x-large": "x" * 17000}).status_code == 431
    assert client.get("/?x=" + "x" * 8200).status_code == 414


def test_exact_same_origin(client):
    assert (
        client.post(
            "/api/v1/predict", json={"model": r.IDS[0], "pixels": [0] * 784}, headers={"origin": "http://testserver"}
        ).status_code
        == 200
    )
