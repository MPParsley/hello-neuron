# Hello Neuron

A "hello world" neural network built from scratch with NumPy.
It learns the **XOR function** and ships with a browser-based inference demo on GitHub Pages.

```
epoch      1  loss=0.711  acc= 50%
epoch  3,000  loss=0.331  acc=100%   ← converges here
epoch 10,000  loss=0.046  acc=100%

[0,0] → 0.04  (0) ✓
[0,1] → 0.96  (1) ✓
[1,0] → 0.95  (1) ✓
[1,1] → 0.06  (0) ✓
```

**Live demo** → `https://mpparsley.github.io/hello-neuron/`
*(enable GitHub Pages under Settings → Pages → Source: GitHub Actions)*

---

## Why XOR?

XOR is the simplest problem that a single-layer network *cannot* solve — the two classes are not linearly separable. Adding one hidden layer is enough to learn it, making XOR the ideal "hello world" for understanding how depth and non-linearity interact.

| A | B | A XOR B |
|---|---|---------|
| 0 | 0 | 0       |
| 0 | 1 | 1       |
| 1 | 0 | 1       |
| 1 | 1 | 0       |

---

## Architecture

```
Input layer     Hidden layer    Output layer
  (2 nodes)      (4 nodes)        (1 node)

    x₁ ──w──► h₁ ─┐
       ╲        h₂ ─┤
        ╲──w──► h₃ ─┼──w──► ŷ
        ╱        h₄ ─┘
    x₂ ──w──►
```

| Property    | Value                      |
|-------------|----------------------------|
| Input nodes | 2 (the two XOR bits)       |
| Hidden nodes| 4                          |
| Output nodes| 1                          |
| Activation  | Sigmoid (all layers)       |
| Parameters  | 2×4 + 4 + 4×1 + 1 = **21** |

---

## How it works

### 1. Initialisation (Xavier)

Weights are drawn from a normal distribution scaled by the layer sizes:

```
scale = sqrt(2 / (fan_in + fan_out))
W ~ N(0, scale²)
b  = 0
```

This keeps the variance of activations roughly constant across layers, avoiding vanishing or exploding gradients at the start of training.

### 2. Forward pass

A forward pass computes the network's prediction given an input `x`:

```
z₁ = x  · W₁ + b₁      # linear combination in hidden layer
a₁ = σ(z₁)              # apply sigmoid activation

z₂ = a₁ · W₂ + b₂      # linear combination in output layer
a₂ = σ(z₂)              # final prediction (0 < ŷ < 1)
```

**Sigmoid** squashes any real number into (0, 1):

```
σ(z) = 1 / (1 + e^{-z})
```

Its derivative, needed for backprop, is elegantly self-referential:

```
σ'(z) = σ(z) · (1 − σ(z))
```

### 3. Loss — binary cross-entropy

The loss measures how far the prediction `ŷ` is from the true label `y`:

```
L = −[ y · log(ŷ) + (1 − y) · log(1 − ŷ) ]
```

- When `y = 1` and `ŷ → 1`: `L → 0` (good prediction, low penalty)
- When `y = 1` and `ŷ → 0`: `L → ∞` (wrong prediction, high penalty)

Cross-entropy is preferred over mean squared error for classification because it produces larger gradients when the network is confidently wrong, leading to faster learning.

### 4. Backpropagation

Backprop applies the **chain rule** to compute how each weight contributed to the loss, working backwards from the output:

```
Output layer:
  δ₂ = (ŷ − y) / m          # gradient of loss w.r.t. z₂ (combined BCE + sigmoid)
  ∂L/∂W₂ = a₁ᵀ · δ₂
  ∂L/∂b₂ = sum(δ₂)

Hidden layer:
  δ₁ = (δ₂ · W₂ᵀ) ⊙ σ'(z₁) # propagate error back, scale by sigmoid derivative
  ∂L/∂W₁ = xᵀ · δ₁
  ∂L/∂b₁ = sum(δ₁)
```

The `⊙` symbol means element-wise multiplication.
`m` is the batch size (here 4, the full XOR dataset).

### 5. Gradient descent

Once we have the gradients, we nudge each weight in the direction that reduces the loss:

```
W ← W − lr · ∂L/∂W
b ← b − lr · ∂L/∂b
```

With learning rate `lr = 0.5` the network converges in roughly 3 000 epochs.

### 6. Model export

After training, weights are written to `docs/model.json`:

```json
{
  "W1": [[...], [...]],
  "b1": [[...]],
  "W2": [[...], ...],
  "b2": [[...]]
}
```

The browser frontend (`docs/index.html`) loads this file and re-implements the forward pass in JavaScript — no server required.

---

## Repository layout

```
hello-neuron/
├── neuron.py                    # network, training, model export
├── requirements.txt             # numpy only
├── docs/
│   ├── index.html               # GitHub Pages inference demo
│   └── model.json               # serialised weights (417 bytes)
└── .github/
    └── workflows/
        └── train.yml            # CI: train → save → deploy to Pages
```

---

## Running locally

```bash
pip install -r requirements.txt
python neuron.py
```

Training takes about one second on any modern CPU and prints progress every 1 000 epochs.

---

## CI / GitHub Actions

Every push triggers the `train.yml` workflow:

1. **Train** — runs `python neuron.py`, which fails with exit code 1 if accuracy < 100 %.
2. **Upload** — packages `docs/` (including the freshly generated `model.json`) as a Pages artifact.
3. **Deploy** — on pushes to `main`/`master` only, deploys the artifact to GitHub Pages.

The training step takes < 1 second of CPU time, so the whole workflow fits comfortably within GitHub's free tier.

To enable GitHub Pages after merging:
**Settings → Pages → Build and deployment → Source: GitHub Actions**
