# The Mathematics Behind the Network

This guide explains every equation the project uses and shows **where each one appears in the code**.
It assumes high-school algebra plus the idea of a derivative. Everything else is built up step by step.

---

## 1. Notation and matrix dimensions

The code stores **one sample per row**, so a batch of *m* images is a matrix with *m* rows.

| Symbol | Meaning | Shape (improved network, batch of *m*) |
|---|---|---|
| $X = A^{[0]}$ | input pixels, scaled to [0, 1] | $m \times 784$ |
| $W^{[1]}$, $b^{[1]}$ | layer-1 weights / bias | $784 \times 128$, $1 \times 128$ |
| $Z^{[1]}$, $A^{[1]}$ | layer-1 pre-activation / activation | $m \times 128$ |
| $W^{[2]}$, $b^{[2]}$ | layer-2 weights / bias | $128 \times 64$, $1 \times 64$ |
| $Z^{[2]}$, $A^{[2]}$ | layer-2 pre-activation / activation | $m \times 64$ |
| $W^{[3]}$, $b^{[3]}$ | output weights / bias | $64 \times 10$, $1 \times 10$ |
| $Z^{[3]}$ | logits (raw scores) | $m \times 10$ |
| $A^{[3]} = P$ | predicted probabilities | $m \times 10$ |
| $Y$ | one-hot labels | $m \times 10$ |

**Rule of thumb:** $W^{[l]}$ has shape *(neurons in previous layer, neurons in this layer)*. The product
$A^{[l-1]}W^{[l]}$ is then $(m \times n_{l-1})(n_{l-1} \times n_l) = m \times n_l$.
The bias $b^{[l]}$ $(1 \times n_l)$ is added to every row by NumPy **broadcasting**.

> Some tutorials, including the classic 784-10-10 walkthroughs, store samples as *columns* ($W$ has shape
> $n_l \times n_{l-1}$ and $Z = WX + b$). The two conventions are transposes of each other. The maths is the same.

---

## 2. Weight initialization (He initialization)

```python
# src/neural_network.py: NeuralNetwork.initialize_parameters
W = rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(fan_in, fan_out))
b = np.zeros((1, fan_out))
```

$$W^{[l]}_{ij} \sim \mathcal{N}\!\left(0,\ \frac{2}{n_{l-1}}\right), \qquad b^{[l]} = 0$$

**Why?**
* If every weight were 0, every neuron in a layer would compute the same thing and receive the same gradient.
  They would never become different (the *symmetry* problem). Random values break the symmetry.
* If weights are too large, activations grow layer after layer (explode). If they are too small, activations shrink (vanish).
* A sum of $n$ random terms has variance proportional to $n$, so we scale by $1/n_{in}$. ReLU zeroes about half
  of its inputs, which halves the variance, so He et al. (2015) use **2**/$n_{in}$ to compensate.
* Biases can start at 0 because the random weights already break the symmetry.

The random generator is seeded (`np.random.default_rng(seed)`), so the same seed always gives the same initial network.

---

## 3. Forward propagation

For each hidden layer $l$:

$$Z^{[l]} = A^{[l-1]}\,W^{[l]} + b^{[l]} \qquad\qquad A^{[l]} = \mathrm{ReLU}\big(Z^{[l]}\big)$$

For the output layer $L$:

$$Z^{[L]} = A^{[L-1]}\,W^{[L]} + b^{[L]} \qquad\qquad P = A^{[L]} = \mathrm{softmax}\big(Z^{[L]}\big)$$

```python
# src/neural_network.py: NeuralNetwork.forward
Z = A @ self.params[f"W{l}"] + self.params[f"b{l}"]   # weighted sum + bias
A = softmax(Z) if l == self.num_layers else relu(Z)   # activation
cache[f"Z{l}"] = Z; cache[f"A{l}"] = A                # kept for backprop
```

Each neuron computes a **weighted sum** of all outputs of the previous layer, adds its **bias**, and then applies a
non-linear **activation**. The `cache` stores every $Z$ and $A$, because backpropagation needs them.

---

## 4. ReLU

$$\mathrm{ReLU}(z) = \max(0, z) \qquad\qquad \mathrm{ReLU}'(z) = \begin{cases} 1 & z > 0 \\ 0 & z \le 0 \end{cases}$$

```python
# src/activations.py
def relu(z):            return np.maximum(0.0, z)
def relu_derivative(z): return (z > 0).astype(z.dtype)
```

* **Non-linearity is essential.** Without it, stacked layers collapse into a single matrix multiplication
  ($XW_1W_2 = XW'$), and the model could only draw linear boundaries.
* ReLU's slope is exactly 1 for active units. Gradients flowing backwards are therefore not repeatedly multiplied by small
  numbers, as they are with sigmoid, whose slope is at most 0.25. This is how ReLU avoids **vanishing gradients**.
* At $z = 0$ the derivative is undefined. We use 0, which is the common convention.
* A unit whose $Z$ is negative for every input gets zero gradient forever. Such a unit is called a **dead ReLU**,
  and `tests/test_backpropagation.py` tests this behaviour.

---

## 5. Softmax

$$P_k = \mathrm{softmax}(z)_k = \frac{e^{z_k}}{\sum_{j=0}^{9} e^{z_j}} = \frac{e^{z_k - \max(z)}}{\sum_{j} e^{z_j - \max(z)}}$$

```python
# src/activations.py
shifted = z - np.max(z, axis=-1, keepdims=True)
exp = np.exp(shifted)
return exp / np.sum(exp, axis=-1, keepdims=True)
```

* The outputs are positive and sum to 1, so they form a probability distribution over the 10 digits.
* **Numerical stability:** `np.exp(1000)` overflows to `inf`. Subtracting the row maximum makes the largest exponent
  $e^0 = 1$. The constant factor $e^{-\max}$ cancels between the numerator and the denominator, so the result is unchanged.

---

## 6. Categorical cross-entropy

$$\mathcal{L} = -\frac{1}{m}\sum_{i=1}^{m}\sum_{k=0}^{9} Y_{ik}\,\log P_{ik}$$

Because $Y$ is one-hot, only the probability of the **true** class survives: $\mathcal{L}_i = -\log P_{i,\text{true}}$.

| $P_{\text{true}}$ | loss |
|---|---|
| 0.99 | 0.010 |
| 0.5 | 0.693 |
| 0.1 (= uniform guess) | 2.303 ($=\ln 10$) |
| 0.001 | 6.908 |

```python
# src/loss.py
clipped = np.clip(probs, 1e-12, 1.0)          # avoids log(0) = -inf
return float(-np.sum(y_one_hot * np.log(clipped)) / m)
```

An untrained network gives near-uniform probabilities, so its loss starts close to $\ln 10 \approx 2.30$.
This is a useful sanity check, and `tests/test_forward_propagation.py` checks it.

---

## 7. Backpropagation

**Goal:** compute $\partial\mathcal{L}/\partial W^{[l]}$ and $\partial\mathcal{L}/\partial b^{[l]}$ for every layer.
We write $dW$ for $\partial\mathcal{L}/\partial W$ and similarly for the other quantities.

### 7.1 The chain rule
If $\mathcal{L}$ depends on $Z^{[l]}$, and $Z^{[l]}$ depends on $W^{[l]}$, then
$\frac{\partial \mathcal{L}}{\partial W} = \frac{\partial \mathcal{L}}{\partial Z}\cdot\frac{\partial Z}{\partial W}$.
Backpropagation applies this rule from the output back to the input and reuses each intermediate result, so it is efficient.

### 7.2 Output layer: softmax + cross-entropy
For one sample, $\mathcal{L} = -\sum_k y_k \log p_k$ with $p_k = e^{z_k}/\sum_j e^{z_j}$. The softmax derivative is
$\partial p_k/\partial z_j = p_k(\delta_{kj} - p_j)$. Therefore

$$\frac{\partial\mathcal L}{\partial z_j} = -\sum_k \frac{y_k}{p_k}\,p_k(\delta_{kj}-p_j) = -y_j + p_j\sum_k y_k = p_j - y_j,$$

since $\sum_k y_k = 1$. Averaging over the batch:

$$\boxed{dZ^{[L]} = \frac{1}{m}\,(P - Y)}$$

```python
# src/loss.py: softmax_cross_entropy_gradient
return (probs - y_one_hot) / m
```

Intuitively, the gradient is simply *prediction minus truth*.

### 7.3 Gradients of any layer
Given $dZ^{[l]}$ (shape $m \times n_l$), with $Z^{[l]} = A^{[l-1]}W^{[l]} + b^{[l]}$:

$$dW^{[l]} = A^{[l-1]\top}\,dZ^{[l]} \qquad (n_{l-1}\times m)(m\times n_l) = n_{l-1}\times n_l\ \checkmark$$

$$db^{[l]} = \sum_{i=1}^{m} dZ^{[l]}_{i,:} \qquad (1\times n_l)$$

$$dA^{[l-1]} = dZ^{[l]}\,W^{[l]\top} \qquad (m\times n_l)(n_l\times n_{l-1}) = m\times n_{l-1}\ \checkmark$$

$$dZ^{[l-1]} = dA^{[l-1]} \odot \mathrm{ReLU}'\big(Z^{[l-1]}\big) \qquad (\odot = \text{element-wise})$$

The bias gradient is a sum because the same bias was added to every row in the forward pass.
The $1/m$ averaging is already included in $dZ^{[L]}$, so it carries through to every layer.

```python
# src/neural_network.py: NeuralNetwork.backward
dZ = softmax_cross_entropy_gradient(cache[f"A{L}"], y_one_hot)
for l in range(L, 0, -1):
    grads[f"W{l}"] = cache[f"A{l-1}"].T @ dZ
    grads[f"b{l}"] = np.sum(dZ, axis=0, keepdims=True)
    if l > 1:
        dA_prev = dZ @ self.params[f"W{l}"].T
        dZ = dA_prev * relu_derivative(cache[f"Z{l-1}"])
```

**Shape trick:** if you forget a formula, choose the only arrangement of transposes that makes the shapes match.

### 7.4 Verifying with gradient checking
A derivative can be approximated numerically:
$$\frac{\partial\mathcal L}{\partial\theta} \approx \frac{\mathcal L(\theta+\varepsilon) - \mathcal L(\theta-\varepsilon)}{2\varepsilon}, \quad \varepsilon = 10^{-5}$$
`tests/test_gradient_check.py` compares this with the analytic gradient for **every** parameter of three small
networks and for random entries of the real 784-128-64-10 network. The relative error must be below $10^{-7}$
(small networks) or $10^{-6}$ (the large one). The notebook shows observed errors between about $10^{-11}$ and $10^{-8}$.

---

## 8. Gradient descent

$$W^{[l]} \leftarrow W^{[l]} - \alpha\, dW^{[l]} \qquad b^{[l]} \leftarrow b^{[l]} - \alpha\, db^{[l]}$$

```python
# src/optimizer.py: SGD.step
params[key] -= self.learning_rate * grads[key]
```

The gradient points in the direction of steepest *increase* of the loss, so we take a small step the other way.

* **Learning rate $\alpha$** (0.1 here) sets the step size. If it is too large, the loss oscillates or diverges, and
  the trainer raises an error on `nan`. If it is too small, training is very slow.
* **Batch gradient descent** uses all *m* samples for every step. This is accurate but slow: one step per epoch.
* **Mini-batch gradient descent** (used here, batch size 64) estimates the gradient from 64 samples. That gives
  54,000/64 ≈ 844 updates per epoch. The noise in these estimates also helps the model escape poor regions.
* An **epoch** is one full pass over the training set. The data is **shuffled** each epoch with a seeded RNG,
  so batches differ between epochs while runs stay reproducible.
* *Optional:* `Momentum` in `src/optimizer.py` keeps a running "velocity", $v \leftarrow \beta v - \alpha\,dW$ and
  $W \leftarrow W + v$. It is not used for any reported result.

---

## 9. Overfitting, underfitting and generalization

* **Underfitting:** the model is too simple, so both training and validation error stay high. The 784-10-10 baseline
  shows mild underfitting: its 10 hidden units force 784 pixels through a narrow bottleneck. Training accuracy only
  reached about 95% and test accuracy 94.10%.
* **Overfitting:** the model memorises the training set. Training loss keeps falling while validation loss rises.
  The improved network reached 99.68% training accuracy versus 97.77% validation accuracy at its best epoch, and
  its validation loss stopped improving after epoch 11.
* **Generalization** is performance on data the model has never seen. It is measured *only* on the held-out test set.
* Our defences against overfitting: a validation split, **early stopping** (patience = 5 epochs) and
  **best-weight restoration**. Stronger options such as L2, dropout and augmentation are listed as future work.

---

## 10. Counting trainable parameters

Each layer has $n_{in}\cdot n_{out}$ weights plus $n_{out}$ biases.

| Network | Layer 1 | Layer 2 | Layer 3 | **Total** |
|---|---|---|---|---|
| Baseline 784-10-10 | 784·10 + 10 = 7,850 | 10·10 + 10 = 110 | – | **7,960** |
| Improved 784-128-64-10 | 784·128 + 128 = 100,480 | 128·64 + 64 = 8,256 | 64·10 + 10 = 650 | **109,386** |

`NeuralNetwork.num_parameters` computes these totals, and they are asserted in `tests/test_forward_propagation.py`.

---

## 11. A tiny worked example (numbers computed by the project code)

A 2-2-2 network with one sample: $x = [1, 2]$, true class 1 (so $y = [0, 1]$).

$$W^{[1]} = \begin{bmatrix}0.5 & -0.3\\ 0.2 & 0.8\end{bmatrix},\ b^{[1]} = [0.1,\ 0]\qquad
W^{[2]} = \begin{bmatrix}1.0 & -1.0\\ 0.5 & 0.5\end{bmatrix},\ b^{[2]} = [0,\ 0]$$

**Forward**

1. $Z^{[1]} = xW^{[1]} + b^{[1]} = [1(0.5)+2(0.2)+0.1,\ 1(-0.3)+2(0.8)+0] = [1.0,\ 1.3]$
2. $A^{[1]} = \mathrm{ReLU}(Z^{[1]}) = [1.0,\ 1.3]$ (both positive)
3. $Z^{[2]} = A^{[1]}W^{[2]} = [1.0 + 0.65,\ -1.0 + 0.65] = [1.65,\ -0.35]$
4. $P = \mathrm{softmax}(Z^{[2]}) = [e^{2}/(e^{2}+1),\ 1/(e^{2}+1)] = [0.8808,\ 0.1192]$ (the difference of the logits is 2)
5. Loss $= -\log 0.1192 = 2.1269$. The network is confidently wrong.

**Backward**

1. $dZ^{[2]} = P - Y = [0.8808,\ -0.8808]$
2. $dW^{[2]} = A^{[1]\top} dZ^{[2]} = \begin{bmatrix}1.0\\1.3\end{bmatrix}[0.8808,\ -0.8808] = \begin{bmatrix}0.8808 & -0.8808\\ 1.1450 & -1.1450\end{bmatrix}$, $\quad db^{[2]} = [0.8808,\ -0.8808]$
3. $dA^{[1]} = dZ^{[2]}W^{[2]\top} = [0.8808(1) + (-0.8808)(-1),\ 0.8808(0.5) + (-0.8808)(0.5)] = [1.7616,\ 0]$
4. $dZ^{[1]} = dA^{[1]} \odot \mathrm{ReLU}'(Z^{[1]}) = [1.7616,\ 0] \odot [1, 1] = [1.7616,\ 0]$
5. $dW^{[1]} = x^\top dZ^{[1]} = \begin{bmatrix}1.7616 & 0\\ 3.5232 & 0\end{bmatrix}$, $\quad db^{[1]} = [1.7616,\ 0]$

**Update** with $\alpha = 0.5$: for example, $W^{[2]}_{00} = 1.0 - 0.5(0.8808) = 0.5596$. After this **single** step,
the loss on this sample falls from **2.1269 to 0.0894**.

The gradient pushes the score of the wrong class down and the score of the right class up, which is exactly
what "prediction minus truth" means.

---

## 12. From equations to code: summary

| Concept | Equation | Code |
|---|---|---|
| He init | $W\sim\mathcal N(0, 2/n_{in})$ | `NeuralNetwork.initialize_parameters` |
| Weighted sum | $Z = AW + b$ | `NeuralNetwork.forward` |
| ReLU / derivative | $\max(0,z)$, $\mathbb 1[z>0]$ | `activations.relu`, `relu_derivative` |
| Softmax | $e^{z-\max}/\sum e^{z-\max}$ | `activations.softmax` |
| Cross-entropy | $-\frac1m\sum Y\log P$ | `loss.cross_entropy` |
| Output gradient | $(P-Y)/m$ | `loss.softmax_cross_entropy_gradient` |
| Layer gradients | $A^\top dZ$, $\sum dZ$, $dZW^\top\odot\mathrm{ReLU}'$ | `NeuralNetwork.backward` |
| Update | $\theta \leftarrow \theta - \alpha\,d\theta$ | `optimizer.SGD.step` |
| Mini-batches, epochs, early stopping | – | `trainer.train` |
