"""Float 64-16-10 MLP trained on sklearn load_digits with numpy (per-sample SGD).

Reference point only, not the hardware's training setup: float64, softmax + cross-entropy, shuffled
order, numpy init. The hardware uses sigmoid outputs with BCE, fixed point and stored order (see
docs/hw_spec.md); the bit-exact model is python/hw_model.py.

Split: 75% train / 25% test, stratified, random_state=SEED. Inputs: pixel (0..16) / 16.
Run via `make ref`.
"""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

SEED = 0
HIDDEN = 16
EPOCHS = 30
LR = 0.05


def load_split():
    """Returns X_train, X_test (raw pixels 0..16, int), y_train, y_test."""
    d = load_digits()
    return train_test_split(d.data.astype(np.int64), d.target, test_size=0.25,
                            stratify=d.target, random_state=SEED)


def act(z):
    return 1.0 / (1.0 + np.exp(-z))


def act_deriv(a):
    """Sigmoid derivative expressed via its output a."""
    return a * (1.0 - a)


def forward(x, p):
    h = act(x @ p["w1"] + p["b1"])
    return h, h @ p["w2"] + p["b2"]


def predict(X, p):
    return np.argmax(forward(X / 16.0, p)[1], axis=1)


def train(Xtr, ytr, epochs=EPOCHS, lr=LR, seed=SEED):
    rng = np.random.RandomState(seed)
    p = {"w1": rng.randn(64, HIDDEN) * np.sqrt(1.0 / 64), "b1": np.zeros(HIDDEN),
         "w2": rng.randn(HIDDEN, 10) * np.sqrt(1.0 / HIDDEN), "b2": np.zeros(10)}
    for _ in range(epochs):
        for i in rng.permutation(len(Xtr)):
            x = Xtr[i] / 16.0
            h, z = forward(x, p)
            e = np.exp(z - z.max())
            d2 = e / e.sum()
            d2[ytr[i]] -= 1.0                       # softmax + cross-entropy gradient
            d1 = (p["w2"] @ d2) * act_deriv(h)
            p["w2"] -= lr * np.outer(h, d2)
            p["b2"] -= lr * d2
            p["w1"] -= lr * np.outer(x, d1)
            p["b1"] -= lr * d1
    return p


if __name__ == "__main__":
    Xtr, Xte, ytr, yte = load_split()
    acc = float(np.mean(predict(Xte, train(Xtr, ytr)) == yte))
    print(f"float model (seed {SEED}): test accuracy = {100 * acc:.2f}% ({len(yte)} test samples)")
