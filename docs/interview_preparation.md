# Interview Preparation Guide

Every answer below refers to **this project's actual code and results**. Don't memorise the wording.
Read the answer, then open the file it mentions and find the matching lines. If you can point to the code,
you understand it.

**Key facts to know cold**

| | |
|---|---|
| Data | MNIST: 60k train / 10k test, 28×28 grayscale; split here into 54,000 train / 6,000 validation (stratified, seed 42) / 10,000 test |
| Baseline | 784-10-10, 7,960 params → **94.10%** test accuracy, test loss 0.2060, macro F1 0.9401 |
| Improved | 784-128-64-10, 109,386 params → **97.87%** test accuracy, test loss 0.0731, macro F1 0.9785 (9,787 / 10,000 correct) |
| Training | mini-batch SGD, lr 0.1, batch 64, ≤30 epochs, early stopping patience 5 on val loss, best-weight restore |
| Improved run | stopped after 16 epochs; best epoch 11 (val loss 0.0796, val acc 97.77%); about 17 s on a 4-core CPU |
| Tests | 57 pytest tests (activations, forward, backprop, gradient check, preprocessing, model, frontend) |

---

## Part A: Technical questions and answers

### Fundamentals and design choices

**1. Why NumPy instead of TensorFlow or PyTorch?**
The goal was to understand and show every step a framework hides: forward pass, manual derivatives,
the update rule and numerical stability. NumPy provides fast vectorised matrix maths (BLAS) but no autodiff, so
I had to derive and implement backpropagation myself. For production I would use PyTorch. This project shows
that I know what `loss.backward()` actually computes.

**2. Describe the architecture.**
Two networks. The baseline is 784 inputs → 10 ReLU → 10 softmax (7,960 parameters). The improved one is
784 → 128 ReLU → 64 ReLU → 10 softmax (109,386 parameters). `NeuralNetwork` takes any list of layer sizes,
so both are the same class with different configs (`config.py`).

**3. How do you calculate the number of parameters?**
For each layer, weights `n_in × n_out` plus biases `n_out`. Improved: 784·128+128 = 100,480;
128·64+64 = 8,256; 64·10+10 = 650; total 109,386. A unit test asserts these numbers.

**4. How does forward propagation work?**
For each layer, `Z = A_prev @ W + b`, then `A = relu(Z)` for hidden layers or `softmax(Z)` for the output
(`NeuralNetwork.forward`). Samples are rows, so a batch of 64 images is a 64×784 matrix and one matrix multiply
processes the whole batch. Each `Z` and `A` is cached for backprop.

**5. How does backpropagation work?**
It is the chain rule applied from the output backwards. The output gradient is `dZ = (P − Y)/m`. Then for each
layer: `dW = A_prevᵀ dZ`, `db = sum(dZ over the batch)`, `dA_prev = dZ Wᵀ`, `dZ_prev = dA_prev * relu'(Z_prev)`.
It runs as a loop in `NeuralNetwork.backward`, about 10 lines of code.

**6. Why is the output gradient simply P − Y?**
Softmax and cross-entropy are differentiated together. The softmax Jacobian is `p_k(δ_kj − p_j)`, and multiplying
it by the cross-entropy derivative `−y_k/p_k` and summing gives `p_j − y_j`, because the one-hot `y` sums to 1. That is
"prediction minus truth". Computing it together is also more stable than backpropagating through `log` and
`softmax` separately. The full derivation is in `docs/mathematics.md`.

**7. How did you verify that backprop is correct?**
Numerical gradient checking (`tests/test_gradient_check.py`). For each parameter I nudge it by ±1e-5,
recompute the loss and compare the central difference `(L+ − L−)/2ε` with the analytic gradient. Relative error
is below 1e-7 for every parameter of three small networks, and below 1e-6 for random entries of the real
784-128-64-10 network. A wrong transpose or a missing `1/m` would fail this immediately.

**8. Why ReLU in the hidden layers?**
It is non-linear (without non-linearity, stacked layers collapse into one linear map) and cheap to compute. Its
gradient is exactly 1 for active units, so gradients do not shrink layer after layer the way they do with sigmoid,
whose derivative is at most 0.25. The downside is "dead ReLUs": units that never activate and never learn.
The visualizer shows how many hidden units are inactive for a given input.

**9. Why softmax at the output?**
It turns 10 arbitrary scores into a probability distribution (positive, summing to 1). That pairs naturally
with cross-entropy and gives the frontend a meaningful confidence value and probability bar chart.

**10. How is softmax made numerically stable?**
I subtract the row maximum before `exp`. `exp(1000)` overflows, but softmax is shift-invariant: the factor `e^(−max)`
cancels in the numerator and denominator. A test feeds logits of 1000 and checks for finite outputs.

**11. How is cross-entropy computed, and how do you avoid log(0)?**
`−mean(sum(Y * log(P)))`. Because Y is one-hot, this is `−log(probability of the true class)`.
Probabilities are clipped to `[1e-12, 1]` first, so a probability of exactly 0 gives a large finite loss
instead of `inf`/`nan`. An untrained network gives roughly ln(10) ≈ 2.30, which is also tested.

**12. What is the vanishing gradient problem?**
In backprop, each layer multiplies the gradient by the activation's derivative and by the weights. With
sigmoid or tanh the derivatives are below 1, so in deep networks the gradient shrinks exponentially and early layers stop
learning. ReLU (slope 1) combined with He initialization (which keeps the activation variance stable) largely avoids this.
The opposite problem, exploding gradients, comes from weights that are too large.

**13. How are the weights initialized, and why?**
He initialization: `W ~ N(0, 2/fan_in)` with zero biases, using a seeded `np.random.default_rng`. Random values break
symmetry: identical weights would give identical neurons that receive identical updates. Scaling by `1/fan_in`
keeps the variance of the weighted sum constant. The factor 2 compensates for ReLU zeroing half of its inputs.
A test checks that the empirical standard deviation is within 2% of `sqrt(2/784)`.

**14. How does gradient descent optimise the model?**
The gradient points uphill on the loss surface, so each step moves the parameters slightly downhill:
`W -= lr * dW` (`optimizer.SGD.step`). I use mini-batch GD: 64 samples per step, about 844 steps per epoch,
with the data reshuffled each epoch. Momentum is implemented as an optional extension but is not used for the reported results.

**15. What do learning rate, epoch and batch size mean, and how did you choose them?**
The learning rate (0.1) is the step size. An epoch is one pass over all 54,000 training images. Batch size (64)
is the number of samples per gradient estimate. Smaller batches give noisier but more frequent updates. lr 0.1 with
batch 64 is a standard, stable starting point for a ReLU MLP on normalized MNIST. The validation curves showed
smooth convergence, so I kept it. Every value can be changed from the command line.

**16. Why mini-batch instead of full-batch gradient descent?**
Full-batch gives one update per epoch and needs the whole dataset in each step. Pure SGD (batch of 1) is very
noisy and can't use vectorised matrix maths. Mini-batches combine both advantages: many updates per epoch, efficient
matrix operations, and some helpful noise that can move the model out of poor regions.

**17. Why normalize the pixels?**
Dividing by 255 maps inputs to [0, 1]. With raw 0-255 values, the pre-activations would be about 255 times larger,
He initialization would no longer give well-scaled activations, the softmax would saturate and lr 0.1 would diverge.
Normalized inputs keep gradients well scaled across features.

### Data and evaluation

**18. How did you load MNIST?**
`src/dataset.py` downloads the four original IDX files from public mirrors of the original distribution, checks each
against its known MD5, parses the IDX binary format by hand (magic bytes, big-endian dimensions, uint8 data),
validates shapes, dtypes and label ranges, and caches everything in `data/mnist.npz`. If every mirror fails, it raises a
clear error. It never silently switches to another dataset.

**19. How did you prevent data leakage?**
The validation set (6,000 images) is a stratified, seeded split of the 60k *training* images only. Early stopping
and checkpoint selection use only validation loss. The official 10k test set is loaded separately and is touched
only by `evaluate.py` after training. I never tuned anything on test accuracy.

**20. What were the actual results?**
Improved network: 97.87% test accuracy (9,787 of 10,000 correct), test loss 0.0731, macro F1 0.9785. Baseline:
94.10%, loss 0.2060, macro F1 0.9401. Wider and deeper hidden layers cut the error rate from 5.9% to 2.13%, which is
64% fewer mistakes. All metrics are saved in `outputs/metrics/`, and my hand-written metrics match scikit-learn's
to within 1e-16.

**21. Which metrics did you use, and why not only accuracy?**
Accuracy, test loss, per-class precision, recall and F1, macro and weighted averages, per-class accuracy, and the
confusion matrix. MNIST is roughly balanced, so accuracy is meaningful. Per-class metrics still show *where* the
model fails. For the improved model, digit 5 has the lowest recall (96.4%) and 5→3 is the most common error.

**22. Explain precision vs. recall for one digit.**
Precision for 3: of everything predicted as 3, the fraction that really was 3. Recall for 3: of all real 3s,
the fraction we found. Both come from the confusion matrix: `TP / column sum` and `TP / row sum`
(`metrics.precision_recall_f1`).

**23. What are the most common misclassifications, and why?**
Improved model: 5→3 (17), 7→9 (10), 8→3, 6→4, 2→8 and 7→2 (8 each). Baseline: 9→4 (33), 3→5 (31), 7→2 (25), 4→9 (24).
These pairs share most of their strokes: an open-top 4 versus a 9, 3 and 5 with the same lower curve, a curly 7 versus a 2. An MLP
sees only individual pixels. It has no built-in idea of a "closed loop" or of shifted strokes, so small
shape differences and unusual handwriting confuse it. Many misclassified test images are ambiguous even to people.

**24. How confident is the model when it is wrong?**
Mean confidence on correct predictions is 0.989 and on wrong ones 0.750 (improved model), so confidence
is informative. The app warns when confidence is below 60%. It is not perfectly calibrated, though: some mistakes are
made with more than 95% confidence.

**25. Did the model overfit? How did you handle it?**
Yes, mildly. At the best epoch the training accuracy was 99.68% and validation accuracy 97.77%. After epoch 11 the
validation loss stopped improving while training loss kept falling. Early stopping (patience 5) ended training at
epoch 16 and restored the epoch-11 weights. The baseline is the opposite case: it underfits (train ≈ val ≈ 94-95%),
because 10 hidden units is too small a bottleneck.

**26. How did you make training reproducible?**
Seeded `default_rng` for initialization and for each epoch's shuffle, a seeded stratified split, and fixed
hyperparameters stored with the model. A test trains twice and asserts identical loss histories and weights.
The notebook's re-run of the improved model reproduced the same 97.87% test accuracy.

### Frontend and engineering

**27. How does the frontend communicate with the neural network?**
The Streamlit app (`app.py`) runs in the same Python process as the model. It loads
`models/improved_model.npz` once with `st.cache_resource` and calls `NeuralNetwork.predict_proba`.
The drawing canvas is a small custom HTML/JS Streamlit component. After every stroke it sends the canvas as a PNG data URL
back to Python, which decodes, preprocesses and predicts it. There is no external API and no second model.

**28. How are hand-drawn images preprocessed?**
To match how MNIST was built: convert to grayscale (or use the alpha channel for transparent canvases), invert if the
background is light, remove faint noise, crop to the bounding box, resize the longest side to 20 px keeping the
aspect ratio, paste into a 28×28 black image, shift the center of mass to the center, and scale to [0, 1]
(`preprocess_digit_image`). Skipping this step makes predictions much worse, because the network has only seen
centered, 20-px digits. A test re-renders 50 real test digits at canvas size and checks that at least 45 still predict correctly.

**29. What did you test?**
57 pytest tests: ReLU and its derivative, softmax normalization and stability, parameter shapes and counts, He
statistics, a forward pass that matches a hand computation, cross-entropy values, backprop gradient formulas,
finite-difference gradient checks, SGD and momentum update rules, one-step loss decrease, preprocessing
(normalize, one-hot, IDX parsing, centering, polarity, transparency, blank input), save/load round trip,
memorising 50 samples, reproducibility, early stopping with best-weight restore, metrics against hand values and
scikit-learn, and the Streamlit pages rendering headlessly with the real model.

**30. What challenges did you encounter?**
(a) A unit test showed that a white stroke on a *transparent* canvas became white-on-white after compositing,
so the image looked blank. I fixed it by using the alpha channel as ink intensity. (b) The original MNIST host is often
unreliable, so the downloader tries several mirrors and verifies MD5 checksums. (c) The common
`streamlit-drawable-canvas` package is unmaintained, so I wrote a dependency-free canvas component using
Streamlit's message protocol. (d) The baseline's validation accuracy fluctuates by about 1% between epochs, a sign of the
noise in lr 0.1 SGD on a tiny network. Restoring the best weights handles that.

**31. How could the model be improved?**
A CNN (convolutions share weights and are translation-aware, and typically reach 99%+); data augmentation (small
rotations, shifts and elastic distortions); L2 regularization or dropout; a learning-rate schedule or Adam; batch
normalization; and better calibration (temperature scaling). For the app: handle multi-digit input and
reject inputs that are not digits.

**32. Why is your test accuracy above the 784-10-10 tutorial-style result many people quote (≈85-90%)?**
Simple tutorials often use full-batch gradient descent for a few hundred iterations. I used mini-batches (about 844
updates per epoch), He initialization and up to 30 epochs with early stopping, so the same tiny architecture reached
94.10%. The remaining gap to 97.87% comes from model capacity.

**33. What happens if the learning rate is too high?**
The updates overshoot, the loss oscillates or grows, and eventually it becomes `inf`/`nan`. The trainer checks for a
non-finite loss and raises an error that suggests a lower learning rate.

**34. Why scikit-learn at all?**
Only for `train_test_split` (a stratified split) and as an *independent* check of my metric implementations.
All model maths, and the metrics actually reported, are my own NumPy code.

---

## Part B: 60-second explanation

> "I built a neural network from scratch in pure NumPy, with no TensorFlow or PyTorch, to recognise handwritten
> digits from MNIST. I implemented every piece by hand: He initialization, the forward pass with ReLU and a stable
> softmax, cross-entropy loss, and backpropagation using the chain rule. I verified the gradients numerically with
> finite differences. Training uses mini-batch gradient descent with early stopping on a validation split taken
> from the training data, so the official test set stays untouched. A small 784-10-10 baseline reached 94.1% test
> accuracy, and a 784-128-64-10 network reached 97.9%. I added evaluation with a confusion matrix and per-class metrics,
> a 57-test pytest suite, and a Streamlit dashboard where you can draw a digit and watch the NumPy model predict it live,
> including a view of the neuron activations."

## Part C: 3-minute explanation

> **Problem and motivation (30 s).** "Frameworks make deep learning easy, but they hide the maths. I wanted to prove I
> understand what happens inside `model.fit()`, so I built a fully connected network for MNIST digit
> classification using only NumPy."
>
> **Data (30 s).** "The loader downloads the original MNIST files, verifies their checksums, parses the binary
> IDX format and caches it. I normalize pixels to [0, 1], flatten each image to 784 features and one-hot encode the labels.
> I carve a stratified 6,000-image validation set out of the 60,000 training images. The 10,000 test images are only
> used at the very end, which avoids leakage."
>
> **Model and maths (60 s).** "Each layer computes Z = A·W + b. Hidden layers use ReLU, and the output uses softmax,
> where I subtract the max logit for stability. The loss is cross-entropy with clipping to avoid log(0). For backprop,
> combining softmax with cross-entropy gives the output gradient P minus Y. I then apply the chain rule layer by layer:
> dW = Aᵀ dZ, db = sum of dZ, and the error is passed back through Wᵀ and the ReLU derivative.
> To make sure the derivation was right, I compared it with finite-difference gradients. The relative errors
> were around 1e-9. Weights use He initialization so the signal neither vanishes nor explodes through the ReLU layers."
>
> **Training and results (40 s).** "Training is mini-batch gradient descent, batch 64, learning rate 0.1, with seeded
> shuffling, so it's fully reproducible. Early stopping watches validation loss and restores the best weights. The
> 784-10-10 baseline gets 94.1% on the test set. The 784-128-64-10 network gets 97.87%, stopping after 16 epochs and
> about 17 seconds on a laptop CPU. The confusion matrix shows the remaining errors are look-alike pairs such
> as 5 and 3 or 7 and 9."
>
> **Engineering and demo (30 s).** "There's a 57-test pytest suite covering gradient checks, preprocessing and
> early stopping, a notebook that walks through the maths, and a Streamlit dashboard. You draw a digit, the app
> crops, resizes and centers it the same way MNIST was made, and the saved NumPy model predicts it live with
> probabilities for all ten classes. My next steps would be data augmentation and a CNN."

---

## Part D: Questions to practise answering at a whiteboard

1. Write the shapes of every matrix for a batch of 32 in the improved network.
2. Derive `dW` for the last layer from scratch.
3. Implement stable softmax in three lines.
4. Explain why `db` is a *sum* over the batch.
5. Explain what happens to gradients if every weight starts at 0.
