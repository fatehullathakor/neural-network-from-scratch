# Architecture and Code Design

## 1. Network architectures

```
Baseline (7,960 parameters)
  Input 784 ──W1 784×10──▶ Hidden 10 (ReLU) ──W2 10×10──▶ Output 10 (softmax)

Improved (109,386 parameters)
  Input 784 ──W1 784×128──▶ Hidden 128 (ReLU) ──W2 128×64──▶ Hidden 64 (ReLU) ──W3 64×10──▶ Output 10 (softmax)
```

`NeuralNetwork(layer_sizes)` accepts **any** list of layer sizes, for example `python train.py --hidden 256 128 64`.
The baseline and improved models are just two entries in `config.MODEL_CONFIGS`.

| | Baseline | Improved |
|---|---|---|
| Layers | 784-10-10 | 784-128-64-10 |
| Parameters | 7,960 | 109,386 |
| Optimizer | mini-batch SGD, α=0.1, batch 64 | same |
| Seed / split / early stopping | 42 / 54k-6k / patience 5 | same |

Both models use identical training and evaluation settings, so the comparison is fair.

## 2. Module map

```
config.py               paths + hyperparameters (TrainConfig dataclass)
src/
  activations.py        relu, relu_derivative, softmax
  loss.py               cross_entropy, softmax_cross_entropy_gradient
  neural_network.py     NeuralNetwork: init, forward, backward, predict, save/load
  optimizer.py          SGD (baseline), Momentum (optional)
  trainer.py            epoch loop, shuffling, mini-batches, early stopping, checkpoints
  dataset.py            download (mirrors + MD5), IDX parsing, validation, cache, split
  preprocessing.py      normalize, flatten, one-hot, user-image → MNIST 28×28
  metrics.py            accuracy, confusion matrix, precision/recall/F1, sklearn cross-check
  visualization.py      all matplotlib/seaborn figures
  utils.py              seeding, JSON, timing
frontend/canvas/        HTML/JS drawing canvas (Streamlit custom component, no build step)
train.py                CLI → models/*.npz, outputs/training_history/*.json, training curves
evaluate.py             CLI → outputs/metrics/*.json|csv|npz, outputs/figures/*.png
predict.py              CLI → predict image files or test-set indices
app.py                  Streamlit dashboard
```

## 3. Data flow

```
MNIST .gz (S3/GCS mirrors) ──MD5 check──▶ parse IDX ──validate──▶ data/mnist.npz (cache)
        │
        ▼
 stratified split of the 60k TRAIN images (seed 42) ──▶ train 54,000 | validation 6,000
 official TEST 10,000 ─────────────────────────────────▶ kept aside, used only by evaluate.py
        │
        ▼  /255, flatten, one-hot
 trainer.train ──(best val loss)──▶ models/<name>_model.npz ──▶ evaluate.py ──▶ outputs/
                                                       └──────▶ app.py / predict.py
```

## 4. Training loop (src/trainer.py)

```
for epoch in 1..E:
    perm = rng.permutation(m)                      # seeded shuffle
    for each mini-batch idx in perm:
        P, cache = model.forward(X[idx])
        grads    = model.backward(Y[idx], cache)
        optimizer.step(model.params, grads)        # W -= lr * dW
    measure train/val loss + accuracy; log epoch time
    if val_loss improved by > min_delta: save checkpoint, remember weights
    elif no improvement for `patience` epochs: stop
restore best weights
```

## 5. Frontend inference path

```
Canvas (280×280 RGBA PNG, data URL)  or  uploaded file
   │  base64 decode → PIL
   ▼
preprocess_digit_image():
   alpha/greyscale → auto-invert if the background is light → drop faint noise
   → crop to bounding box → resize longest side to 20 px (keep aspect)
   → paste into 28×28 → shift center of mass to (13.5, 13.5) → scale to [0, 1]
   ▼
NeuralNetwork.load("models/improved_model.npz").predict_proba(x.reshape(1, 784))
   ▼
predicted digit, confidence, 10-class probability bar chart, 28×28 preview
```

The canvas component is a single `index.html` that implements Streamlit's component message protocol
(`componentReady`, `setComponentValue`, `setFrameHeight`) with plain JavaScript. It sends a PNG of the
canvas after each stroke (live mode) and when **Predict** is pressed. All maths runs in Python/NumPy.
No external prediction API and no second model are involved.

## 6. Saved model format

`np.savez` file containing `W1, b1, …, WL, bL` plus a JSON `metadata` string. The metadata holds the layer sizes,
training config, best epoch, validation loss and accuracy, dataset sizes and parameter count.
It is loaded with `allow_pickle=False`, which is safe to open.
