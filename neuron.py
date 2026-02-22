"""
Hello World Neural Network

A 2-layer MLP trained from scratch using only NumPy.
Learns the XOR function — the classic "hello world" for neural nets.

Architecture:  2 inputs -> 4 hidden (sigmoid) -> 1 output (sigmoid)
Loss:          Binary cross-entropy
Optimiser:     Vanilla gradient descent
"""

import json
import pathlib

import numpy as np


# ── Activations ────────────────────────────────────────────────────────────────

def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def sigmoid_deriv(x):
    s = sigmoid(x)
    return s * (1 - s)


# ── Loss ───────────────────────────────────────────────────────────────────────

def binary_cross_entropy(y_true, y_pred):
    eps = 1e-12
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))


# ── Network ────────────────────────────────────────────────────────────────────

class NeuralNetwork:
    def __init__(self, n_input, n_hidden, n_output, lr=0.5, seed=42):
        rng = np.random.default_rng(seed)
        # Xavier initialisation
        scale1 = np.sqrt(2 / (n_input + n_hidden))
        scale2 = np.sqrt(2 / (n_hidden + n_output))
        self.W1 = rng.normal(0, scale1, (n_input, n_hidden))
        self.b1 = np.zeros((1, n_hidden))
        self.W2 = rng.normal(0, scale2, (n_hidden, n_output))
        self.b2 = np.zeros((1, n_output))
        self.lr = lr

    # Forward pass — returns prediction
    def forward(self, X):
        self.z1 = X @ self.W1 + self.b1
        self.a1 = sigmoid(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = sigmoid(self.z2)
        return self.a2

    # Backward pass — updates weights and returns loss
    def backward(self, X, y):
        m = X.shape[0]
        y_pred = self.a2

        # Output layer delta
        dL_da2 = (y_pred - y) / m
        dL_dz2 = dL_da2 * sigmoid_deriv(self.z2)

        dL_dW2 = self.a1.T @ dL_dz2
        dL_db2 = dL_dz2.sum(axis=0, keepdims=True)

        # Hidden layer delta
        dL_da1 = dL_dz2 @ self.W2.T
        dL_dz1 = dL_da1 * sigmoid_deriv(self.z1)

        dL_dW1 = X.T @ dL_dz1
        dL_db1 = dL_dz1.sum(axis=0, keepdims=True)

        # Gradient descent step
        self.W2 -= self.lr * dL_dW2
        self.b2 -= self.lr * dL_db2
        self.W1 -= self.lr * dL_dW1
        self.b1 -= self.lr * dL_db1

    def train_step(self, X, y):
        self.forward(X)
        self.backward(X, y)
        return binary_cross_entropy(y, self.a2)

    def predict(self, X):
        return (self.forward(X) >= 0.5).astype(int)


# ── Data ───────────────────────────────────────────────────────────────────────

# XOR truth table
X = np.array([[0, 0],
              [0, 1],
              [1, 0],
              [1, 1]], dtype=float)

y = np.array([[0],
              [1],
              [1],
              [0]], dtype=float)


# ── Training ───────────────────────────────────────────────────────────────────

def train(epochs=10_000, log_every=1_000):
    net = NeuralNetwork(n_input=2, n_hidden=4, n_output=1, lr=0.5)

    print("Training XOR neural network")
    print(f"Architecture : 2 → 4 (sigmoid) → 1 (sigmoid)")
    print(f"Optimiser    : gradient descent  lr={net.lr}")
    print(f"Epochs       : {epochs:,}")
    print("─" * 40)

    for epoch in range(1, epochs + 1):
        loss = net.train_step(X, y)
        if epoch % log_every == 0 or epoch == 1:
            preds = net.predict(X)
            acc = (preds == y).mean() * 100
            print(f"epoch {epoch:>6,}  loss={loss:.6f}  acc={acc:.1f}%")

    print("─" * 40)

    # Final evaluation
    preds = net.predict(X)
    raw   = net.forward(X)
    acc   = (preds == y).mean() * 100

    print("\nFinal predictions:")
    print(f"{'Input':>10}  {'Target':>6}  {'Output':>8}  {'Predicted':>9}")
    for xi, yi, ri, pi in zip(X, y, raw, preds):
        inp = f"[{int(xi[0])},{int(xi[1])}]"
        print(f"{inp:>10}  {int(yi[0]):>6}  {ri[0]:>8.4f}  {int(pi[0]):>9}")

    print(f"\nAccuracy: {acc:.1f}%")

    if acc == 100.0:
        print("Network learned XOR perfectly!")
    else:
        print("Network did not converge — try more epochs or a different seed.")

    return net, acc


# ── Model persistence ──────────────────────────────────────────────────────────

def save_model(net, path="docs/model.json"):
    """Serialise weights to JSON for use by the browser frontend."""
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "architecture": "2-4-1",
        "activation": "sigmoid",
        # W1 shape (2,4): W1[input_i][hidden_j]
        "W1": net.W1.tolist(),
        "b1": net.b1.tolist(),
        # W2 shape (4,1): W2[hidden_i][output_j]
        "W2": net.W2.tolist(),
        "b2": net.b2.tolist(),
    }
    with open(path, "w") as f:
        json.dump(payload, f, separators=(",", ":"))
    size = pathlib.Path(path).stat().st_size
    print(f"Model saved  → {path}  ({size} bytes)")


if __name__ == "__main__":
    net, acc = train()
    save_model(net)
    # Exit with non-zero code if training failed, so CI catches it
    raise SystemExit(0 if acc == 100.0 else 1)
