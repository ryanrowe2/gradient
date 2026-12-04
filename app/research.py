"""Read-only, evidence-bound integration of the original NumPy research engine."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from mnist_optimization.evaluation import metrics
from mnist_optimization.logistic import logistic_loss, predict, scores
from mnist_optimization.optimizers import optimize
from mnist_optimization.provenance import code_fingerprint

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "app/evidence"
SOURCE_SHA = "d64ede604aee6e9568d4d28beb2b087e59d7ea677dc34a6d18eaaf8ab69f7ff3"
ARTIFACT_SHA = "ee176d68ad96370aef24899dfebb4d07ba67e9d04005d209b7c89a973cb95cd3"
IDS = ("historical_4_9", "official_4_9")
EXPECTED = {
    "full_real_mnist_summary.json": "279fc791916ca5f02f398b715f240e3d16d4b7aab8844a31e7aee5d4af5895c1",
    "historical_4_9/metrics.json": "f50cbb0746c2703a9a4c371e51acfca5e6df73e4a04b8140b76cb2a063b8ce25",
    "historical_4_9/numeric_results.npz": "7e3fd348fe30bbeab9625d24a263693e7274d7f39a9995ed648f6fa73860c288",
    "official_4_9/metrics.json": "de7cd560936fbef6efe8baf7e3f49b553c7bb0d4ea9e9f4aef2c7e02dca59cd9",
    "official_4_9/numeric_results.npz": "f000fc2dc3e93011e194ae1ba30c2318338e7b371e6959097250b24da6fb0d95",
}
METHODS = ("gd", "linf", "coordinate")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verify_evidence(root: Path = EVIDENCE) -> dict:
    manifest_path = root / "manifest.json"
    require(not any(p.is_symlink() for p in (manifest_path, *manifest_path.parents)), "Symlinked evidence manifest")
    manifest = json.loads(manifest_path.read_text())
    require(
        manifest == {"schema": 1, "artifact_id": 13992320674, "artifact_sha256": ARTIFACT_SHA, "files": EXPECTED},
        "Evidence manifest differs from recovered source",
    )
    require(
        {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} == set(EXPECTED) | {"manifest.json"},
        "Unexpected evidence members",
    )
    for name, expected in EXPECTED.items():
        path = root / name
        require(not any(p.is_symlink() for p in (path, *path.parents)), "Symlinked evidence")
        require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, f"Evidence mismatch: {name}")
    require(code_fingerprint() == SOURCE_SHA, "Research source fingerprint changed")
    return manifest


@lru_cache(maxsize=1)
def load_experiments() -> dict:
    verify_evidence()
    result = {}
    for name in IDS:
        report = json.loads((EVIDENCE / name / "metrics.json").read_text())
        with np.load(EVIDENCE / name / "numeric_results.npz", allow_pickle=False) as raw:
            arrays = {k: raw[k] for k in raw.files}
        config, data = report["config"], report["data"]
        historical = name == IDS[0]
        require(report["environment"]["source_sha256"] == SOURCE_SHA, "Wrong experiment source")
        require(config["digits"] == [4, 9] and config["method"] == "gd", "Wrong experiment configuration")
        require(data["independent_dataset_identity_verified"] is False, "Unexpected provenance assertion")
        require(arrays["weights"].shape == ((784,) if historical else (785,)), "Wrong weight shape")
        require(all(np.isfinite(a).all() for a in arrays.values()), "Nonfinite evidence")
        require(
            np.array_equal(arrays["iteration"], np.arange(0, config["iterations"] + 1, config["record_every"])),
            "Wrong checkpoints",
        )
        require(len(arrays["objective"]) == len(arrays["iteration"]), "Wrong objective length")
        require(
            arrays["objective"][0] == report["optimization"]["initial_loss"]
            and arrays["objective"][-1] == report["optimization"]["final_training_objective"],
            "Wrong loss endpoints",
        )
        for split, key in [("train", "training"), ("test", "evaluation")]:
            require(metrics(arrays[f"y_{split}"], arrays[f"y_pred_{split}"]) == report[key], "Metric mismatch")
            idx = arrays[f"{split}_indices"]
            require(len(idx) == len(arrays[f"y_{split}"]) == 2 * config[f"{split}_per_class"], "Wrong split count")
            require(len(np.unique(idx)) == len(idx) and np.all((idx >= 0) & (idx < 70000)), "Invalid indices")
        require(not np.intersect1d(arrays["train_indices"], arrays["test_indices"]).size, "Split overlap")
        if not historical:
            require(
                np.all(arrays["train_indices"] < 60000) and np.all(arrays["test_indices"] >= 60000),
                "Official split boundary mismatch",
            )
        for arr in arrays.values():
            arr.setflags(write=False)
        result[name] = (report, arrays)
    return result


def experiment(name: str) -> tuple:
    if name not in IDS:
        raise ValueError("Unknown experiment")
    return load_experiments()[name]


def summary(name: str) -> dict:
    report, _ = experiment(name)
    return {"id": name, **{k: report[k] for k in ("config", "data", "training", "evaluation", "optimization")}}


def predict_pixels(name: str, pixels: list) -> dict:
    require(
        isinstance(pixels, list) and len(pixels) == 784 and all(type(p) is int and 0 <= p <= 255 for p in pixels),
        "Expected exactly 784 integer pixels in [0,255]",
    )
    _, arrays = experiment(name)
    historical = name == IDS[0]
    x = np.asarray(pixels, dtype=np.float64).reshape(1, 784)
    if not historical:
        x = np.column_stack((x * (1.0 / 255.0), np.ones(1)))
    value = float(scores(x, arrays["weights"])[0])
    label = int(predict(x, arrays["weights"], historical_sign=historical)[0])
    return {
        "id": name,
        "label": {-1: 4, 0: None, 1: 9}[label],
        "tie": label == 0,
        "score": value,
        "sigmoid_score_for_9": float(np.exp(-np.logaddexp(0, -value))),
        "interpretation": "Binary 4/9 model score; not calibrated confidence or an unknown-digit detector.",
    }


def synthetic_data() -> tuple:
    raw = json.loads((ROOT / "results/synthetic_validation.json").read_text())
    return np.array(raw["features"], dtype=float), np.array(raw["labels"], dtype=int)


def trace(method: str, step: float, iterations: int) -> dict:
    require(method in METHODS, "Unknown method")
    require(type(step) in (int, float) and 0.001 <= step <= 0.2 and np.isfinite(step), "Step must be 0.001–0.2")
    require(type(iterations) is int and 1 <= iterations <= 250, "Updates must be 1–250")
    x, y = synthetic_data()
    w = np.zeros(2)
    points = [w.tolist()]
    losses = [logistic_loss(w, x, y)]
    for _ in range(iterations):
        fit = optimize(x, y, method=method, step_size=step, iterations=1, record_every=1, initial_weights=w)
        w = fit.weights
        points.append(w.tolist())
        losses.append(float(fit.losses[-1]))
    return {"method": method, "step": step, "iterations": iterations, "points": points, "losses": losses}


def lab(step: float, iterations: int) -> dict:
    traces = [trace(m, step, iterations) for m in METHODS]
    points = np.array([p for t in traces for p in t["points"]])
    lo = np.minimum(points.min(axis=0) - 0.4, -0.5)
    hi = np.maximum(points.max(axis=0) + 0.4, 0.5)
    xx, yy = [np.linspace(a, b, 31) for a, b in zip(lo, hi, strict=True)]
    x, y = synthetic_data()
    grid = [[logistic_loss([a, b], x, y) for a in xx] for b in yy]
    return {
        "provenance": "synthetic_two_feature_validation_not_mnist",
        "traces": traces,
        "grid": {"x": xx.tolist(), "y": yy.tolist(), "loss": grid},
    }
