# Gradient | MNIST Logistic Optimization

**Handwritten digit recognition and the mathematics behind learning a classifier.**

Gradient is an interactive numerical optimization laboratory built with Python, NumPy and FastAPI. Research scripts train logistic regression models, and the browser lets you explore their results: inspect training loss, see which pixels influence predictions, draw a 4 or 9, and compare three optimization methods on a two-feature dataset.

The project grew out of my 2024 numerical optimization coursework at UC San Diego.

[Quick start](#installation-and-quick-start) · [Results](#experimental-results) · [Mathematics](#how-the-model-learns) · [Original report](docs/sources/2024-original-report.pdf)

![Training loss, classification results and learned pixel weights](figures/gradient-research-preview.png)

## Explore Gradient

| View | What you can learn |
|---|---|
| Overview | Follow training loss, compare two experimental setups, and read the confusion matrix and pixel-weight map. |
| Digit classification | Draw a 4 or 9, see the 28 × 28 pixel input and inspect the trained model's score and prediction. |
| Optimization explorer | Change the step size and number of updates, then watch three algorithms move through a two-dimensional loss landscape. |
| Research methodology | Follow how images were selected, prepared, used for training and evaluated. |

## How the model learns

Each image is a 28 × 28 grayscale grid, or 784 input values. Logistic regression learns a weight for every pixel. For the official-split model, pixel intensities are divided by 255 and a separate intercept is added. The weighted sum is the model's score:

$$s=w^\top x+b.$$

Positive scores favor 9; negative scores favor 4. The sigmoid converts the score to a number between zero and one. For the official-split model, a score of zero maps to 9; the original reconstruction treats zero as unclassified.

Imagine two normalized pixels with values 0.8 and 0.4, weights −1 and 2, and an intercept of 0.3. Their contributions are −0.8 and +0.8. The final score is 0.3, giving a sigmoid score of about 0.574 and a prediction of 9. The real model combines all 784 pixels in the same way.

The color map shows learned weights. Blue pixels favor 4 and amber pixels favor 9. Strongly colored pixels have a larger effect on the score when they are lit.

### Training

Let the labels be −1 for 4 and +1 for 9. The objective averages logistic loss and optionally adds an L2 penalty on the weights, excluding the intercept:

$$F(w)=\frac1n\sum_i\log(1+e^{-y_i x_i^\top w})+\frac{\lambda}{2}\|Pw\|_2^2.$$

Here the intercept is included in the augmented vector when present; P leaves its coefficient unpenalized. The gradient tells us how the loss changes with each weight:

$$\nabla F(w)=-\frac1n X^\top[y\odot\sigma(-y\odot Xw)]+\lambda Pw.$$

Starting with zero weights, the optimizer repeatedly updates them to reduce loss. NumPy implements the objective, gradient, sigmoid and update rules directly, using numerically stable formulas.

### Three ways to move downhill

Gradient's optimization explorer uses six labeled points with two features, so both learned weights fit on one chart. All three methods start at (0, 0). The background represents the loss at different weight combinations; the colored lines show successive updates.

For gradient g = (−3, −1), starting weights (0, 0) and step size 0.1:

| Method | Direction d, with w ← w − ηd | Next weights |
|---|---|---|
| Euclidean gradient descent | g = (−3, −1) | (0.3, 0.1) |
| L∞ steepest descent | ‖g‖₁ sign(g) = (−4, −4) | (0.4, 0.4) |
| Greedy coordinate descent | Update only the largest absolute gradient component: (−3, 0) | (0.3, 0) |

Euclidean descent follows the negative gradient. L∞ descent moves each nonzero-gradient coordinate by the same magnitude. Greedy coordinate descent changes one weight at a time. Their geometry changes both the paths and the effective size of each update.

![Loss histories for the three methods on a two-feature example](figures/synthetic_descent_comparison.png)

At 250 updates and step size 0.02, the recorded example finishes at losses of 0.12690, 0.12431 and 0.14530 respectively. Changing the step size changes this comparison. This small generated dataset illustrates optimizer behavior; the MNIST results below were obtained using Euclidean gradient descent.

[Mathematical foundations](docs/mathematical-foundations.md) · [Optimization analysis](docs/optimization-analysis.md)

## Experimental results

Two experiments use balanced samples of handwritten 4s and 9s. The first reconstructs the original 2024 setup; the second draws training and evaluation images from the official MNIST partitions.

| Measurement | 2024 reconstruction | Official split |
|---|---:|---:|
| Held-out accuracy | **95.7%** | **96.3%** |
| Correct / evaluated | 957 / 1,000 | 963 / 1,000 |
| Training samples | 1,000 | 4,000 |
| Gradient updates | 10,000 | 2,000 |
| Training accuracy | 100% | 96.25% |
| 95% Wilson interval | 94.26–96.79% | 94.94–97.30% |
| Final training objective | 0.000279476 | 0.178636196 |

The official-split experiment correctly classified 486 of 500 fours and 477 of 500 nines. Fourteen fours were predicted as nines; 23 nines were predicted as fours. These are the four cells of the confusion matrix.

The original setup used raw pixel values and no intercept or regularization. The official-split setup uses normalized pixels, an intercept, and L2 regularization. Their objectives have different scales and penalties, so the final objective values and accuracies describe each experiment rather than isolate the effect of one design choice.

The drawing tool uses these saved model weights. Its two built-in drawings are hand-designed examples; the recorded official-split model predicts 4 for both. Try different handwriting to explore how a linear pixel classifier responds to stroke shape and placement. Its sigmoid score is a model output, not a calibrated probability of being correct.

The results come from the [recorded research run](https://github.com/ryanrowe2/mnist-logistic-optimization/actions/runs/43321505201). The original report recorded about 96% accuracy. [Evaluation methodology](docs/evaluation-methodology.md) explains sampling, uncertainty and dataset provenance.

## Architecture

```mermaid
flowchart LR
  A[MNIST 4 and 9 images] --> B[Prepare training and evaluation samples]
  B --> C[NumPy logistic regression]
  C --> D[Saved weights and experiment results]
  D --> E[FastAPI]
  F[Browser drawing: 784 pixels] --> E
  E --> G[NumPy prediction]
  D --> G
  G --> H[Score and predicted digit]
  I[Two-feature dataset] --> J[NumPy optimizer]
  E --> J
  J --> K[Loss values and weight paths]
  E --> L[Charts and pixel weights]
```

Research scripts prepare the datasets and train models; the local application reads the saved results. The browser handles drawing, visualization and controls, while FastAPI calls the NumPy engine for predictions and optimizer traces. Keeping those calculations in one engine makes the interactive demonstrations consistent with the research implementation.

## Installation and quick start

Use Python 3.13 and run from the source checkout.

Linux or macOS:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Then install and launch:

```bash
python -m pip install -e '.[dev]'
python -m pip install -r requirements-app.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. The saved results are bundled, so the application does not need to download MNIST. Full application testing has covered Linux; the research package supports Python 3.10+. Use current audited dependencies and a supported browser. The application is designed for local use.

## Research reproduction

```bash
python scripts/reproduce_original.py
python scripts/run_experiments.py
python scripts/verify_real_mnist.py --output-root results/full_real_validation
python scripts/tune_optimizers.py --protocol official --output results/train_only_tuning
```

Live OpenML reproduction requires network access and a fresh output directory. See [reproducibility](docs/reproducibility.md), [original experiment](docs/original-experiment.md), and [limitations](docs/limitations.md).

## Testing and repository guide

```bash
python -m pytest -m 'not network'
python -m pytest app/tests -q
python app/tests/http_check.py
sha256sum -c MANIFEST.sha256
python scripts/build_release.py --output ../mnist-logistic-optimization-release.zip
python scripts/verify_release.py ../mnist-logistic-optimization-release.zip
```

- app/ — FastAPI application, browser interface and saved research results.
- src/mnist_optimization/ — objective, gradient, optimizers, data preparation and evaluation.
- scripts/ — experiment reproduction, optimizer comparison and release tooling.
- tests/ — research regression tests.
- docs/ — mathematical derivations, methodology, original report and engineering records.

The [application documentation](docs/gradient-application.md) contains API details, test-environment requirements, historical certification results, screenshot records and dependency maintenance guidance. See also [release status](docs/release-status.md).

## Attribution and licensing

Ryan Rowe · UC San Diego Mathematics–Computer Science · MATH 173A numerical optimization. The July 18, 2024 academic report is preserved verbatim. The NumPy package and Gradient application are subsequent reconstruction and engineering work. MNIST creators: Yann LeCun, Corinna Cortes and Christopher J. C. Burges; data acquisition via OpenML dataset 554. Software is MIT licensed; MNIST is documented as CC BY-SA 3.0. See [ATTRIBUTION.md](ATTRIBUTION.md), [LICENSE](LICENSE) and [evidence rights](docs/gradient-evidence-rights.md).
