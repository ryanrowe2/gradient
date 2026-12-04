# Gradient | MNIST Logistic Optimization

**An interactive numerical optimization laboratory powered by from-scratch NumPy logistic regression.**

Explore historical and official-split MNIST experiments, draw a 4 or 9 for actual model inference, inspect learned coefficients, and execute three first-order descent methods on a controlled synthetic dataset.

My original UC San Diego MATH 173A research and subsequent reconstruction underpin this laboratory. [Attribution and licensing](#attribution-and-licensing) documents the academic and engineering provenance.

[Quick start](#installation-and-quick-start) · [Experimental evidence](#verified-research-results) · [Original academic report](docs/sources/2024-original-report.pdf)

![Gradient research overview: official-split convergence, confusion matrix and learned coefficients](figures/screenshots/gradient-overview.png)

*Authentic browser capture from [certification run 47235659477](https://github.com/ryanrowe2/mnist-logistic-optimization/actions/runs/47235659477), Chromium 159.0.8154.6. The 96.3% result is a recorded held-out MNIST measurement.*

## Application

| Digit laboratory | Optimization laboratory |
|---|---|
| ![Actual synthetic digit 4 inference](figures/screenshots/gradient-inference.png) | ![Actual three-method synthetic optimization trajectories](figures/screenshots/gradient-optimization.png) |
| Draw a digit and inspect its 28×28 raster, signed model score and prediction. | Execute three descent geometries, adjust step size and inspect real loss histories. |

[Scientific provenance screenshot](figures/screenshots/gradient-provenance.png) · [Mobile overview screenshot](figures/screenshots/gradient-mobile-overview.png) · [Measured research figure](figures/gradient-research-preview.png)

The model recognizes only 4 and 9. Synthetic presets are interface examples, not MNIST test images or evidence of general accuracy. In the certified run, the official model classified both synthetic presets (4 and 9) as 4; both predictions matched the original NumPy engine. A sigmoid score is not calibrated confidence or an unknown-digit detector. No model weights were adjusted for the demonstration.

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

From the source checkout, use Python 3.13 for the recommended application setup. Complete application certification used Linux/Python 3.13; the research package declares Python 3.10+. The certified-view data is bundled; no MNIST download is required for the local application.

Create and activate a virtual environment using the commands for your shell.

Linux (certified application environment) or macOS (shell syntax only), with Python 3.13 installed:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell (shell syntax only), with Python 3.13 and the Python launcher installed:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

The macOS and Windows activation examples do not establish full application certification on those platforms. With the environment activated, install and launch from the repository root:

```bash
python -m pip install -e '.[dev]'
python -m pip install -r requirements-app.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 in a browser. Run from the source checkout, not the research-only wheel. The application requirements are resolution inputs, not an exact lock. The [certification artifact](https://github.com/ryanrowe2/mnist-logistic-optimization/actions/runs/47235659477/artifacts/15788367696) records the exact hashed Linux/Python 3.13 build and application environments, valid for that run and available only while GitHub retains the artifact. The [published certification record](docs/gradient-application.md) preserves the recorded results and provenance. Re-resolve and audit dependencies for new installations; run this application locally, not as a public service. Browser tooling is only needed for testing, not normal application startup.

## Research reproduction

```bash
python scripts/reproduce_original.py
python scripts/run_experiments.py
python scripts/verify_real_mnist.py --output-root results/full_real_validation
python scripts/tune_optimizers.py --protocol official --output results/train_only_tuning
```

Live OpenML reproduction requires network access and a fresh output directory; it is not required for Gradient's certified-view data. The historical configuration uses raw pixels and class-order slices; official evaluation uses the official partition, fixed /255 scaling and an unpenalized intercept. Read [evaluation methodology](docs/evaluation-methodology.md), [original experiment reconstruction](docs/original-experiment.md), [limitations](docs/limitations.md), and [reproducibility](docs/reproducibility.md).

## Engineering verification

[Hosted certification run 47235659477](https://github.com/ryanrowe2/mnist-logistic-optimization/actions/runs/47235659477) passed all four required jobs against certification commit `fbbdfaf94bc6b02fb78850b51374620d475c970b`:

| Verification | Recorded result |
|---|---|
| Research matrix | 294 tests passed on each of Python 3.10, 3.12 and 3.13; one network case deselected per environment |
| Locked application environment | 294 research tests, 96 application tests and nine live HTTP groups passed |
| Dependencies | Eight build and 47 application wheel entries independently validated; offline installation, pip check and both installed Python audits passed with no known vulnerabilities reported |
| Chromium | Seven browser check groups, four views at 1440/768/390/320 px, no horizontal overflow, console errors, CSP violations or external browser requests |
| Visual evidence | Eight authentic screenshots verified by SHA-256; five owner-approved for publication |

The original computational package, research scripts, tests and academic report remain unchanged. The official Playwright 1.65.3 source build passed the original strict wheel validator; its separate Node.js 26.14.0 runtime and Chromium 159.0.8154.6 were exercised by the hosted browser tests. Native security clearance is **not** implied by these historical results: an upstream Node security release was announced for on or after December 9, 2026, and later Chromium source tags contain memory-safety fixes absent from the tested upstream tag. These native tools were used only for isolated browser testing, are not shipped with Gradient, and are not needed for ordinary local use. No material delivered-application security defect or compromise of the historical evidence has been established. Use a current, supported browser for local use; review and update the test toolchain when applicable security fixes are published. The owner accepted the residual test-infrastructure risk on December 3, 2026; comprehensive native security clearance is not claimed. See [application and certification record](docs/gradient-application.md) and [research release status](docs/release-status.md).

```bash
# From an independently verified, audited application environment:
python -m pytest -m 'not network'
python -m pytest app/tests -q
python app/tests/http_check.py
sha256sum -c MANIFEST.sha256
python scripts/build_release.py --output ../mnist-logistic-optimization-release.zip
python scripts/verify_release.py ../mnist-logistic-optimization-release.zip
```

For browser certification use the pinned official-source workflow in `.github/workflows/ci.yml`, with a separately authenticated external Node runtime and recorded Chromium version; review applicable native advisories before new certification runs. Do not substitute the rejected binary wheel or bypass the validator. The screenshots above document the historical successful run, not a fresh certification of the documentation-only release candidate.

## Repository navigation

- `app/` — application adapter, frontend, recovered numerical evidence and application tests.
- `src/mnist_optimization/` — numerical objective, gradient, optimization, dataset splitting and evaluation.
- `scripts/` — research reproduction, tuning, synthetic validation, dependency lock and publication integrity.
- `tests/` — preserved original regression tests.
- `docs/` — research methodology, original report and engineering history. Read the [original README in its historical repository context](https://github.com/ryanrowe2/mnist-logistic-optimization/blob/62410bdf35133cac93c2eebb9ddce14725a30c05/README.md) for its relative links, or view the [byte-identical archived copy](docs/original-repository-readme.md).
- `locks/`, `release-files.json`, `MANIFEST.sha256` — reference environment and release inventory.

## Attribution and licensing

Ryan Rowe · UC San Diego Mathematics–Computer Science · MATH 173A numerical optimization. The original July 18, 2024 report is preserved verbatim. The modern NumPy package and Gradient application are subsequent reconstruction and engineering work. MNIST creators: Yann LeCun, Corinna Cortes and Christopher J. C. Burges; data acquisition via OpenML dataset 554. Software is MIT licensed; MNIST is documented as CC BY-SA 3.0. Third-party data and academic materials retain their applicable rights; see the [curated numerical evidence and approved screenshot notice](docs/gradient-evidence-rights.md). See [ATTRIBUTION.md](ATTRIBUTION.md) and [LICENSE](LICENSE).
