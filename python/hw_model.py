"""Bit-exact integer golden model of the on-chip 64-16-10 training network.

Implements docs/hw_spec.md. Pure integer numpy (int64); floats appear only when building the
sigmoid LUT. The RTL testbenches and the board are checked against this model.

Usage (via `make ref`):  python3 python/hw_model.py [--tune] [--lr-shift N] [--epochs E] [--seed S]
"""
import argparse
import math
import os
import numpy as np

LR_SHIFT = 4          # chosen by `--tune`
EPOCHS = 18           # chosen by `--tune`
DEFAULT_SEED = 0x12345678
NH, NI, NO = 16, 64, 10
MASK32 = 0xFFFFFFFF

TUNE_LR_SHIFTS = (4, 5, 6, 7)
TUNE_MAX_EPOCHS = 20

OUT_DIR = os.path.join("build", "vectors")


def s32(v):
    """Reinterpret the low 32 bits of v as a signed int32."""
    v &= MASK32
    return v - (1 << 32) if v & 0x80000000 else v


def rshr(v, n):
    """Right shift by n, rounding half up (arithmetic). n <= 0 shifts left by -n."""
    v = np.asarray(v, dtype=np.int64)
    if n <= 0:
        return v << (-n)
    return (v + (1 << (n - 1))) >> n


def sat(v, b):
    """Clamp to the signed b-bit range."""
    return np.clip(v, -(1 << (b - 1)), (1 << (b - 1)) - 1)


def lut():
    """1024-entry sigmoid ROM, 12 fraction bits (0..4096). Only place floats are used."""
    return np.array([int(math.floor(4096.0 / (1.0 + math.exp(-((a - 512) + 0.5) / 64.0)) + 0.5))
                     for a in range(1024)], dtype=np.int64)


LUT = lut()


def sig(z64):
    """LUT lookup from z*64 (integer array)."""
    return LUT[np.clip(z64, -512, 511) + 512]


def init_weights(seed=DEFAULT_SEED):
    """xorshift32 init in the spec's order. Returns dict W1(64,16), B1(16), W2(16,10), B2(10)."""
    s = seed & MASK32

    def r():
        nonlocal s
        s ^= (s << 13) & MASK32
        s ^= s >> 17
        s ^= (s << 5) & MASK32
        return s

    W1 = np.zeros((NI, NH), dtype=np.int64)
    W2 = np.zeros((NH, NO), dtype=np.int64)
    for j in range(NH):
        for i in range(NI):
            W1[i, j] = (r() & 0x3FFFF) - 0x20000
        for k in range(NO):
            W2[j, k] = (r() & 0x7FFFF) - 0x40000
    return {"W1": W1, "B1": np.zeros(NH, dtype=np.int64),
            "W2": W2, "B2": np.zeros(NO, dtype=np.int64)}


def forward(p, st):
    """st: 64 pixels (0..16). Returns acc1, h, acc2, o, pred."""
    st = np.asarray(st, dtype=np.int64)
    wq1 = p["W1"] >> 6
    wq2 = p["W2"] >> 6
    acc1 = st @ wq1 + (p["B1"] >> 2)
    h = sig(acc1 >> 12)
    acc2 = h @ wq2 + (p["B2"] << 6)
    o = sig(acc2 >> 20)
    pred = int(np.argmax(acc2))          # first max = lowest index on ties
    return acc1, h, acc2, o, pred


def train_step(p, label, st, lr_shift):
    """One SGD step on one sample; updates p in place. Returns the forward pred."""
    st = np.asarray(st, dtype=np.int64)
    _, h, _, o, pred = forward(p, st)
    wq2 = p["W2"] >> 6                    # W2 from before this update
    t = np.zeros(NO, dtype=np.int64)
    t[label] = 4096
    d2 = o - t
    e = sat(rshr(wq2 @ d2, 14), 18)
    hd = (h * (4096 - h)) >> 12
    d1 = sat(rshr(e * hd, 12), 18)
    p["W2"] = sat(p["W2"] - rshr(np.outer(h, d2), 4 + lr_shift), 24)
    p["B2"] = sat(p["B2"] - rshr(d2, lr_shift - 8), 24)
    p["W1"] = sat(p["W1"] - rshr(np.outer(st, d1), lr_shift - 4), 24)
    p["B1"] = sat(p["B1"] - rshr(d1, lr_shift - 8), 24)
    return pred


def infer(p, st):
    return forward(p, st)[4]


def accuracy(p, X, y):
    return float(np.mean([infer(p, x) == t for x, t in zip(X, y)]))


def tune(Xtr, ytr, Xte, yte, seed=DEFAULT_SEED):
    """Pick LR_SHIFT and epochs on a validation split, then report test accuracy once.

    Validation = last 20% of Xtr (in its given order); training = first 80%. The test set is
    only touched after the choice, by one run on the full Xtr with the chosen settings.
    Ties go to the smaller LR_SHIFT, then to fewer epochs.
    """
    n_fit = int(len(Xtr) * 0.8)
    Xf, yf, Xv, yv = Xtr[:n_fit], ytr[:n_fit], Xtr[n_fit:], ytr[n_fit:]
    best = None   # (val_acc, lr_shift, epochs)
    for lr in TUNE_LR_SHIFTS:
        p = init_weights(seed)
        for ep in range(1, TUNE_MAX_EPOCHS + 1):
            for x, y in zip(Xf, yf):
                train_step(p, int(y), x, lr)
            va = accuracy(p, Xv, yv)
            print(f"tune LR_SHIFT={lr} epoch {ep:2d}: val {100 * va:.2f}%")
            if best is None or va > best[0]:
                best = (va, lr, ep)
    va, lr, ep = best
    print(f"TUNE chosen: LR_SHIFT={lr} EPOCHS={ep} val acc {100 * va:.2f}% "
          f"({len(Xv)} val samples, trained on {n_fit})")
    p = init_weights(seed)
    for _ in range(ep):
        for x, y in zip(Xtr, ytr):
            train_step(p, int(y), x, lr)
    te = accuracy(p, Xte, yte)
    print(f"TUNE test accuracy (full Xtr, LR_SHIFT={lr}, epochs={ep}, evaluated once): "
          f"{100 * te:.2f}% ({len(yte)} test samples)")
    return lr, ep, va, te


def main():
    from ref_model import load_split
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true",
                    help="select LR_SHIFT in 4..7 and epochs 1..20 on a validation split")
    ap.add_argument("--lr-shift", type=int, default=LR_SHIFT)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--seed", type=lambda s: int(s, 0), default=DEFAULT_SEED)
    args = ap.parse_args()
    Xtr, Xte, ytr, yte = load_split()
    if args.tune:
        tune(Xtr, ytr, Xte, yte, args.seed)
        return
    p = init_weights(args.seed)
    for ep in range(1, args.epochs + 1):
        ok = sum(train_step(p, int(y), x, args.lr_shift) == y for x, y in zip(Xtr, ytr))
        te = accuracy(p, Xte, yte)
        print(f"LR_SHIFT={args.lr_shift} epoch {ep:2d}: train {100 * ok / len(ytr):.2f}%  "
              f"test {100 * te:.2f}%")


if __name__ == "__main__":
    main()
