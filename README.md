# Gradient | MNIST Logistic Optimization

**An interactive numerical optimization laboratory powered by from-scratch NumPy logistic regression.**

Explore historical and official-split MNIST experiments, draw a 4 or 9 for actual model inference, inspect learned coefficients, and execute three first-order descent methods on a controlled synthetic dataset.

[Quick start](#installation-and-quick-start) · [Experimental evidence](#verified-research-results) · [Original academic report](docs/sources/2024-original-report.pdf)

![Measured official-split research visualization: recorded convergence, confusion matrix and learned coefficients](figures/gradient-research-preview.png)

*Numerical figure generated from recovered certified measurements, not a browser screenshot.*

## Application

Gradient brings the original computational engine into a self-contained browser interface:

| Research overview | Digit laboratory | Optimization laboratory |
|---|---|---|
| Recorded convergence, confusion matrices, recall and coefficient field | Draw a 4 or 9, inspect the 28×28 input raster and execute the recovered trained model | Compute Euclidean, infinity-norm and greedy-coordinate paths and losses on a synthetic two-feature dataset |

Authentic browser screenshots are a pending publication gate. The candidate deliberately contains no simulated screenshots or reproduced dataset images.

## Verified research results

| Measurement | Historical reconstruction | Official split |
|---|---:|---:|
| Held-out accuracy | **95.7%** | **96.3%** |
| Correct / evaluated | 957 / 1,000 | 963 / 1,000 |
| Training samples | 1,000 | 4,000 |
| Gradient updates | 10,000 | 2,000 |
| Training accuracy | 100% | 96.25% |
| 95% Wilson interval | 94.26–96.79% | 94.94–97.30% |
| Final training objective | 0.000279476 | 0.178636196 |

These are actual results from [hosted scientific certification run 43321505201](https://github.com/ryanrowe2/mnist-logistic-optimization/actions/runs/43321505201), not newly trained results. Gradient verifies the archived arrays and their source fingerprint before serving them. Historical reconstruction and official evaluation have different sampling, scaling, regularization and tie rules; their accuracies are not pooled or claimed as comparative superiority. The original July 18, 2024 report recorded approximately 96% accuracy, with an unrecorded shuffle seed. OpenML dataset 554 was fetched during certification; a computed digest does not authenticate canonical dataset identity.

## Algorithms and mathematics

The binary classifier uses labels −1 and +1. The objective is mean logistic loss with optional L2 regularization excluding the intercept:

$$F(w)=\frac1n\sum_i\log(1+e^{-y_i x_i^\top w})+\frac{\lambda}{2}\|Pw\|_2^2.$$

$$\nabla F(w)=-\frac1n X^\top[y\odot\sigma(-y\odot Xw)]+\lambda Pw.$$

| Method | Direction (update: w ← w − ηd) |
|---|---|
| Euclidean GD | $d=g$ |
| L∞ steepest descent | $d=\|g\|_1\operatorname{sign}(g)$ |
| Greedy coordinate | $d=g_{j^*}e_{j^*}$, $j^*=\arg\max_j\lvert g_j\rvert$ |

Stable softplus, sigmoid and checked reductions are implemented directly in NumPy. The interactive synthetic laboratory computes full parameter paths via the existing optimizer; equal update counts do not imply equal computation costs. The recovered full MNIST evidence concerns gradient descent only. See [derivations](docs/mathematical-foundations.md) and [optimization analysis](docs/optimization-analysis.md).

## Architecture

```mermaid
flowchart LR
  UI[HTML CSS JavaScript] --> API[Local FastAPI adapter]
  API --> ENG[Existing NumPy engine]
  API --> E[Hash-verified experiment artifacts]
  ENG --> P[Inference and synthetic traces]
  E --> V[Recorded metrics and coefficients]
```

No dataset download, database or external service is needed at application startup. The API verifies a fixed evidence allowlist and the research source fingerprint, accepts only bounded JSON inputs, and uses the same underlying scoring, prediction and optimization functions. No drawing is stored. The model is binary and its sigmoid score is not calibrated confidence.

## Installation and quick start

From the extracted source checkout (Python 3.10+; application candidate locally tested on 3.13.5):

```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install -e '.[dev]'
python -m pip install -r requirements-app.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 in a browser. Run from the source checkout, not the research-only wheel. The app requirements now specify security-remediated resolution inputs. The final exact hash lock, fresh installed audit and compatibility tests against those upgraded dependencies are publication gates. Local tests used the prior installed environment; do not expose it publicly.

## Research reproduction

```bash
python scripts/reproduce_original.py
python scripts/run_experiments.py
python scripts/verify_real_mnist.py --output-root results/full_real_validation
python scripts/tune_optimizers.py --protocol official --output results/train_only_tuning
```

Live OpenML reproduction requires network access and a fresh output directory; it is not required for Gradient's certified-view data. The historical configuration uses raw pixels and class-order slices; official evaluation uses the official partition, fixed /255 scaling and an unpenalized intercept. Read [evaluation methodology](docs/evaluation-methodology.md), [original experiment reconstruction](docs/original-experiment.md), [limitations](docs/limitations.md), and [reproducibility](docs/reproducibility.md).

## Engineering verification

The protected baseline [CI run 43725482375](https://github.com/ryanrowe2/mnist-logistic-optimization/actions/runs/43725482375) passed 294 offline tests per Python 3.10, 3.12 and 3.13 environment. The original numerical package, scripts, pyproject and test suite are preserved. The candidate adds application-level numerical parity, evidence integrity and HTTP contract tests. The [first hosted certification](https://github.com/ryanrowe2/mnist-logistic-optimization/actions/runs/47232716744) passed all three research jobs; the browser dependency lock failed. The proposed remediation builds the official Playwright 1.65.3 source distribution, supplies a separately hash-verified Node 26.14.0 executable, and requires the unchanged strict wheel validator plus installed audits. The browser build has not yet been certified.

```bash

# Use the certified offline hash-locked application environment for these checks.
python -m pytest -m 'not network'
python -m pytest app/tests -q
python app/tests/http_check.py
# Set PLAYWRIGHT_NODEJS_PATH to the verified external Node executable first.
python -m playwright install chromium
python app/tests/browser_check.py --output /tmp/gradient-screenshots
sha256sum -c MANIFEST.sha256
python scripts/build_release.py --output ../mnist-logistic-optimization-release.zip
python scripts/verify_release.py ../mnist-logistic-optimization-release.zip
```

The proposed CI procedure in `.github/workflows/ci.yml` is the reference for building and verifying the browser toolchain; do not substitute the rejected binary wheel. See [release status](docs/release-status.md) and [Gradient evidence and certification](docs/gradient-application.md). Local Ruff 0.17.5 formatting and lint pass. The 294 original regression cases, 76 application cases (including 14 new request-security cases), and nine live HTTP groups passed locally. Browser certification and the upgraded, hash-locked dependency audit remain publication gates for this local proposal.

## Repository navigation

- `app/` — application adapter, frontend, recovered numerical evidence and application tests.
- `src/mnist_optimization/` — numerical objective, gradient, optimization, dataset splitting and evaluation.
- `scripts/` — research reproduction, tuning, synthetic validation, dependency lock and publication integrity.
- `tests/` — preserved original regression tests.
- `docs/` — research methodology, original report, engineering history and [archived original README](docs/original-repository-readme.md).
- `locks/`, `release-files.json`, `MANIFEST.sha256` — reference environment and release inventory.

## Attribution and licensing

Ryan Rowe · UC San Diego Mathematics–Computer Science · MATH 173A numerical optimization. The original July 18, 2024 report is preserved verbatim. The modern NumPy package and Gradient application are subsequent reconstruction and engineering work. MNIST creators: Yann LeCun, Corinna Cortes and Christopher J. C. Burges; data acquisition via OpenML dataset 554. Software is MIT licensed; MNIST is documented as CC BY-SA 3.0. Third-party data and academic materials retain their applicable rights; see the [curated numerical evidence notice](docs/gradient-evidence-rights.md). See [ATTRIBUTION.md](ATTRIBUTION.md) and [LICENSE](LICENSE).
