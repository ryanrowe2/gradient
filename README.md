# Gradient | MNIST Logistic Optimization

**Handwritten digit classification with logistic regression and numerical optimization.**

Gradient explores how a linear classifier learns to recognize handwriting. Draw a 4 or 9, see which pixels influence the prediction, and compare how three optimization algorithms learn weights. The application uses a NumPy research engine behind a FastAPI interface. In the recorded official-split experiment, the classifier correctly recognized 963 of 1,000 held-out images (96.3%).

The project grew out of my 2024 numerical optimization coursework at UC San Diego.

[Quick start](#installation-and-quick-start) · [Results](#experimental-results) · [Mathematics](#how-the-model-learns) · [Original report](docs/sources/2024-original-report.pdf)

![Gradient overview: 96.3% evaluation accuracy, training objective, confusion matrix and learned pixel weights](figures/screenshots/gradient-overview.png)

## Explore the application

| View | What you can learn |
|---|---|
| Overview | Follow training loss, compare two experimental setups, and read the confusion matrix and pixel-weight map. |
| Digit classification | Draw a 4 or 9, then inspect the pixels, learned weights and contributions behind its prediction. |
| Optimization explorer | Follow three descent methods through a shared loss landscape, one update at a time. |
| Research methodology | Follow how images were selected, prepared, used for training and evaluated. |

[Research methodology view](figures/screenshots/gradient-provenance.png) · [Mobile overview](figures/screenshots/gradient-mobile-overview.png)

## Anatomy of a prediction

Draw a digit and select **Classify digit**. The drawing is cropped, centered and resized to a 28 × 28 raster. For the official-split model, a pixel intensity of 204 becomes 0.8 after division by 255. Each prepared pixel is multiplied by its corresponding weight. Blue contributions pull the score toward 4; amber contributions pull it toward 9. The input, coefficients and elementwise products appear side by side; select a pixel to inspect its contribution. The interface adds the negative and positive products and the intercept to reconstruct the model score.

The sample 4 has score −0.52603 (sigmoid 0.37144). Its negative total is why the model predicts 4. The sample 9 has score −0.24981 and is also classified as 4, illustrating how stroke position and shape affect a linear classifier. Neither drawing is an evaluation image.

![Digit classification with input pixels, learned coefficients, signed pixel contributions and the reconstructed score](figures/screenshots/gradient-inference.png)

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

A correctly classified image has a positive signed margin, which contributes less loss as the margin grows. An incorrect prediction contributes more loss. With all weights at zero and no penalty, the mean loss is log(2), approximately 0.693.

The optimizer starts at zero and repeatedly updates the weights to reduce the objective. In the official-split experiment, the objective fell from 0.69315 to 0.17864, a 74.2% reduction. Scaling pixels to [0, 1] puts them on a consistent numerical range; L2 regularization discourages large pixel weights. The intercept allows the decision boundary to shift. NumPy computes the objective, gradient, sigmoid and update rules directly. In particular, `np.logaddexp` avoids the overflow that can occur when evaluating exponentials in logistic loss.

### Three ways to move downhill

Gradient's optimization explorer uses six labeled points with two features, so both learned weights fit on one chart. All three methods start at (0, 0). The background and interpolated contours represent the loss at different weight combinations; the colored lines show successive updates. The iteration selector moves all three markers to the same update and reports their weights and losses.

For gradient g = (−3, −1), starting weights (0, 0) and step size 0.1:

| Method | Direction d, with w ← w − ηd | Next weights |
|---|---|---|
| Euclidean gradient descent | g = (−3, −1) | (0.3, 0.1) |
| L∞ steepest descent | ‖g‖₁ sign(g) = (−4, −4) | (0.4, 0.4) |
| Greedy coordinate descent | Update only the largest absolute gradient component: (−3, 0) | (0.3, 0) |

Euclidean descent follows the negative gradient. L∞ descent moves each nonzero-gradient coordinate by the same magnitude. Greedy coordinate descent changes one weight at a time. Their geometry changes both the paths and the effective size of each update.

In the application's default example, the gradient at zero is approximately (−0.83333, −0.52083). With step size 0.02, the first update moves Euclidean descent to (0.01667, 0.01042), L∞ descent to (0.02708, 0.02708), and greedy coordinate descent to (0.01667, 0). The three methods begin at the same loss, approximately 0.69315.

After 250 updates, their losses are 0.12690, 0.12431 and 0.14530, respectively. Changing the step size changes this comparison. This generated dataset illustrates optimizer behavior; the MNIST results below were obtained using Euclidean gradient descent.

![Optimization paths, loss contours and synchronized iteration inspection](figures/screenshots/gradient-optimization.png)

[Loss comparison figure](figures/synthetic_descent_comparison.png) (gd = Euclidean, linf = L∞, coordinate = greedy coordinate).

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

The drawing tool uses these saved model weights. Its sigmoid score describes the model output rather than a calibrated probability of being correct.

[View the experiment summary figure](figures/gradient-research-preview.png).

The results come from the [recorded research run](https://github.com/ryanrowe2/mnist-logistic-optimization/actions/runs/43321505201). The original report recorded about 96% accuracy. The archived experiment validates the sample selection protocol; canonical dataset identity was not independently authenticated. [Evaluation methodology](docs/evaluation-methodology.md) explains sampling and uncertainty.

![Research methodology comparing sample selection, preprocessing, training and evaluation](figures/screenshots/gradient-provenance.png)

## Architecture

**Training and evaluation**

```mermaid
flowchart LR
    A[MNIST 4 and 9 images] --> B[Training samples]
    A --> C[Evaluation samples]
    B --> D[NumPy training]
    D --> E[Learned weights and loss history]
    C --> F[Classify evaluation images]
    E --> F
    F --> G[Accuracy and confusion matrix]
    E --> H[Saved experiment results]
    G --> H
```

**Local application**

```mermaid
flowchart LR
    A[Browser controls] --> B[FastAPI]
    C[Saved experiment results] --> B
    B --> D[NumPy classifier]
    B --> E[NumPy optimizer]
    F[Two-feature dataset] --> E
    C --> D
    D --> G[Prediction and score]
    C --> K[Saved pixel coefficients]
    K --> B
    B --> L[Browser contribution map]
    A --> L
    G --> L
    L --> J
    E --> H[Weight paths and loss history]
    B --> I[Overview charts and weights]
    G --> J[Browser displays]
    H --> J
    I --> J
```

The research scripts train the model and evaluate it on separate images. The local application loads the resulting weights and metrics. FastAPI exposes the saved coefficients and calls the same NumPy engine used by the research scripts for predictions and optimization paths. The browser uses those coefficients to explain each prediction, checks its reconstructed sum against the API score, and synchronizes both optimization charts with the returned traces.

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
