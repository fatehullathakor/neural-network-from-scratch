<div align="center">

# 🧠 Neural Network from Scratch: Python & NumPy

**A fully connected neural network built with plain NumPy (no TensorFlow, PyTorch, Keras, JAX or autodiff),
trained on the original MNIST dataset, with a live handwritten-digit recognition dashboard.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-only%20for%20the%20math-013243?logo=numpy)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/tests-57%20passing-22c55e)
![Test accuracy](https://img.shields.io/badge/MNIST%20test%20accuracy-97.87%25-8b5cf6)

![Live digit recognition](assets/screenshot_live_prediction.png)

</div>

---

## Overview

This project implements a multi-layer perceptron **from first principles**: parameter initialization, forward propagation,
ReLU and softmax, cross-entropy loss, backpropagation using the chain rule, and mini-batch gradient descent. All of it is
written by hand in NumPy and verified with numerical gradient checking. The network is trained and evaluated on the
70,000-image MNIST dataset, and a Streamlit dashboard lets you draw a digit and watch the **same NumPy model** classify it in real time.

## Results (actual, held-out MNIST test set of 10,000 images)

| Model | Architecture | Trainable params | Test accuracy | Test loss | Macro F1 | Errors |
|---|---|---:|---:|---:|---:|---:|
| Baseline | 784 → 10 → 10 | 7,960 | **94.10%** | 0.2060 | 0.9401 | 590 |
| Improved | 784 → 128 → 64 → 10 | 109,386 | **97.87%** | 0.0731 | 0.9785 | 213 |

Both models used the same split, seed (42), learning rate (0.1), batch size (64), ≤ 30 epochs and early stopping (patience 5).
The improved model stopped after 16 epochs and restored its best weights from **epoch 11** (validation accuracy 97.77%).
Training took ≈ 17 s on a 4-core CPU, and the baseline took ≈ 8 s for 30 epochs.
The hand-written metrics agree with scikit-learn's to within 1e-16.
Full numbers are in [`outputs/metrics/`](outputs/metrics) and the training log is in
[`outputs/training_history/full_training_log.txt`](outputs/training_history/full_training_log.txt).

> Exact numbers can vary slightly across NumPy/BLAS versions and CPUs. With the same environment, re-running reproduces them exactly.

## Key features

- 🔢 **Pure-NumPy neural network**: configurable depth and width, He initialization, ReLU, numerically stable softmax, clipped cross-entropy
- 🔁 **Manual backpropagation**, checked against finite differences (relative error < 1e-7)
- 📉 **Mini-batch gradient descent** with seeded shuffling, early stopping, checkpointing and best-weight restoration (optional momentum, kept separate)
- 📦 **MNIST pipeline**: automatic download from mirrors, MD5 validation, hand-written IDX parser, caching, stratified train/validation split, no test leakage
- 📊 **Evaluation**: accuracy, loss, precision, recall and F1 (per class, macro, weighted), confusion matrix, confidence analysis, top confusions with explanations, all saved as JSON/CSV
- 🎨 **12+ figures** generated from real results
- 🖥️ **Streamlit dashboard** with six pages: overview, live drawing and upload recognition, training analytics, network visualizer (live activations), prediction explorer, and the theory
- ✅ **57 pytest tests**, including gradient checks, an overfitting sanity check and headless frontend tests
- 📓 **Executed Jupyter notebook** walking through the maths
- 📚 **Docs**: [mathematics](docs/mathematics.md), [architecture](docs/architecture.md), [interview preparation](docs/interview_preparation.md)

## Technology stack

| Purpose | Tools |
|---|---|
| Neural network maths | **NumPy** (only) |
| Data handling | NumPy, Pandas (notebook tables), scikit-learn `train_test_split` |
| Visualization | Matplotlib, Seaborn, Plotly |
| Image processing | Pillow |
| Frontend | Streamlit and a custom HTML/JS canvas component |
| Metric cross-check | scikit-learn (independent verification only) |
| Testing / notebooks | Pytest, Jupyter |

**Not used:** TensorFlow, PyTorch, Keras, JAX, autodiff libraries, pretrained models, `sklearn.neural_network`.

## Architecture

![Improved architecture](outputs/figures/improved_architecture.png)

```
X (m×784) ─▶ Z1 = X·W1 + b1 ─▶ A1 = ReLU(Z1) (m×128)
          ─▶ Z2 = A1·W2 + b2 ─▶ A2 = ReLU(Z2) (m×64)
          ─▶ Z3 = A2·W3 + b3 ─▶ P = softmax(Z3) (m×10) ─▶ L = −mean(Σ Y·log P)

Backward:  dZ3 = (P − Y)/m
           dWl = A(l−1)ᵀ·dZl     dbl = Σ dZl     dZ(l−1) = (dZl·Wlᵀ) ⊙ ReLU'(Z(l−1))
Update:    W ← W − α·dW,  b ← b − α·db
```

## Dataset

[MNIST](https://en.wikipedia.org/wiki/MNIST_database) (LeCun, Cortes and Burges): 70,000 grayscale 28×28 handwritten digits, 10 classes.

| Split | Images | Source |
|---|---:|---|
| Train | 54,000 | official training set (stratified, seed 42) |
| Validation | 6,000 | official training set (used for early stopping only) |
| Test | 10,000 | official test set, used **only** in `evaluate.py` |

The files are downloaded automatically on first use from public mirrors of the original distribution, verified with MD5 checksums,
parsed and cached in `data/mnist.npz` (≈ 11 MB, git-ignored). If no mirror is reachable, the loader raises a clear error.
It never substitutes another dataset.

<p float="left">
  <img src="outputs/figures/mnist_samples.png" width="49%" />
  <img src="outputs/figures/class_distribution.png" width="49%" />
</p>

## Mathematical foundations

| Concept | Equation | Code |
|---|---|---|
| He init | $W \sim \mathcal N(0, 2/n_{in})$ | `NeuralNetwork.initialize_parameters` |
| ReLU | $\max(0,z)$, derivative $\mathbb{1}[z>0]$ | `src/activations.py` |
| Softmax | $e^{z_k-\max z}/\sum_j e^{z_j-\max z}$ | `src/activations.py` |
| Cross-entropy | $-\frac1m\sum_i\sum_k y_{ik}\log p_{ik}$ | `src/loss.py` |
| Output gradient | $dZ^{[L]} = (P-Y)/m$ | `src/loss.py` |
| Backprop | $dW = A^\top dZ$, $db=\sum dZ$, $dZ_{prev} = dZ\,W^\top \odot \mathrm{ReLU}'$ | `NeuralNetwork.backward` |
| Gradient descent | $\theta \leftarrow \theta - \alpha\,\nabla_\theta \mathcal L$ | `src/optimizer.py` |

The full beginner-friendly derivations, with a worked numerical example, are in **[docs/mathematics.md](docs/mathematics.md)**.

## Installation

Requires Python 3.10+ and runs on CPU only (no GPU needed). The commands work on macOS, Linux and Windows.

```bash
git clone <your-repo-url> neural-network-from-scratch
```

```bash
cd neural-network-from-scratch
```

```bash
python -m venv .venv
```

Activate it: `source .venv/bin/activate` (macOS/Linux) or `.venv\Scripts\activate` (Windows). Then:

```bash
pip install -r requirements.txt
```

`requirements-lock.txt` lists the exact versions this project was verified with.

## Usage

### Train

```bash
python train.py                     # baseline + improved, full mode (≈ 30 s total on a laptop CPU)
```

```bash
python train.py --quick             # smoke test: 5,000 samples, 3 epochs (saved as *_quick)
```

```bash
python train.py --model improved --lr 0.05 --epochs 40 --batch-size 128 --hidden 256 128 --patience 8 --seed 7
```

Outputs: `models/<name>_model.npz`, `outputs/training_history/<name>_history.json`, `outputs/figures/<name>_training_curves.png`.

### Evaluate

```bash
python evaluate.py                  # metrics JSON/CSV + all figures for both models
```

### Predict from the command line

```bash
python predict.py my_digit.png --model improved
```

```bash
python predict.py --test-index 0 1 2 3
```

### Launch the dashboard

```bash
streamlit run app.py
```

Then open **http://localhost:8501**.

### Run the tests

```bash
python -m pytest -v
```

### Notebook

```bash
jupyter notebook notebooks/neural_network_from_scratch.ipynb
```

## Generated charts

| Training curves (improved) | Baseline vs. improved |
|---|---|
| ![](outputs/figures/improved_training_curves.png) | ![](outputs/figures/history_comparison.png) |
| **Confusion matrix (improved)** | **Per-class performance (improved)** |
| ![](outputs/figures/improved_confusion_matrix.png) | ![](outputs/figures/improved_per_class_metrics.png) |
| **Model comparison** | **Confidence: correct vs. incorrect** |
| ![](outputs/figures/model_comparison.png) | ![](outputs/figures/improved_confidence_histogram.png) |

**Misclassified test digits (improved model)**

![](outputs/figures/improved_misclassified.png)

**Most frequent errors (improved):** 5→3 (17), 7→9 (10), 8→3 (8), 6→4 (8), 2→8 (8), 7→2 (8).
These pairs share most of their strokes: a 5 with a short top bar looks like a 3, and a 7 with a curved stem looks like a 9.
An MLP sees independent pixels and has no notion of loops or strokes. Several of these test images are ambiguous to people too.

## Application screenshots

Captured from the running app with a headless browser. The "7" was drawn on the canvas by an automated mouse script.

| Overview | Training analytics |
|---|---|
| ![](assets/screenshot_overview.png) | ![](assets/screenshot_training_analytics.png) |
| **Network visualizer** | **Prediction explorer** |
| ![](assets/screenshot_network_visualizer.png) | ![](assets/screenshot_prediction_explorer.png) |

## Project structure

```
neural-network-from-scratch/
├── app.py                 # Streamlit dashboard
├── train.py               # training CLI
├── evaluate.py            # evaluation CLI (metrics + figures)
├── predict.py             # prediction CLI
├── config.py              # paths & hyperparameters
├── requirements.txt / requirements-lock.txt
├── src/
│   ├── neural_network.py  # NeuralNetwork: init, forward, backward, save/load
│   ├── activations.py     # ReLU, ReLU', softmax
│   ├── loss.py            # cross-entropy + its gradient
│   ├── optimizer.py       # SGD (+ optional momentum)
│   ├── trainer.py         # mini-batch loop, early stopping, checkpoints
│   ├── dataset.py         # download, MD5, IDX parsing, cache, split
│   ├── preprocessing.py   # normalize, one-hot, drawing → MNIST 28×28
│   ├── metrics.py         # confusion matrix, precision/recall/F1
│   ├── visualization.py   # all figures
│   └── utils.py
├── frontend/canvas/       # HTML/JS drawing canvas component
├── notebooks/neural_network_from_scratch.ipynb
├── models/                # baseline_model.npz, improved_model.npz
├── outputs/{figures,metrics,training_history}/
├── tests/                 # 57 pytest tests
├── assets/                # app screenshots
└── docs/                  # mathematics, architecture, interview prep
```

## Limitations

- An MLP ignores the 2-D structure of images, so it is not translation-invariant. It relies on careful centering of the input.
  CNNs reach 99%+ on MNIST.
- Real-world drawings differ from MNIST (stroke width, style, digit size). Predictions on canvas drawings are
  usually good but less reliable than on test data. The confidence display helps to spot this.
- No regularization (L2, dropout) or data augmentation in the baseline implementation. The improved model shows a
  ~2-point train/validation gap.
- The model always predicts one of 10 digits. It cannot say "this is not a digit".
- Hyperparameters were chosen as standard defaults, not by a systematic search.

## Future improvements

- Data augmentation (shifts, rotations, elastic distortions) and L2 or dropout
- Adam and learning-rate schedules (momentum is already implemented as an option)
- Batch normalization; a NumPy convolutional layer
- Confidence calibration (temperature scaling) and rejection of non-digit input
- Hyperparameter search on the validation set
- Fashion-MNIST as a second benchmark (a different dataset, clearly labelled as such)

## Acknowledgements

- Conceptual reference: the YouTube tutorial [youtu.be/w8yWXqWQYmU](https://youtu.be/w8yWXqWQYmU) on building a neural network
  from scratch with NumPy, which inspired the simple 784-10-10 baseline. *Note: the video and its transcript could not be
  accessed from the development environment, so this implementation is based on the standard mathematics of neural networks.*
  All code here was written independently.
- MNIST dataset: Yann LeCun, Corinna Cortes and Christopher J. C. Burges.
- He et al. (2015), *Delving Deep into Rectifiers* (He initialization).

## License

[MIT](LICENSE)
