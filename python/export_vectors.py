"""Write the board-demo and test vectors to build/vectors/ (run via `make ref`).

Both files hold one sample per line: <64 pixel bytes as 128 hex chars> <label>.
  vectors.txt  the held-out test split
  train.txt    the training split, in the order the board is loaded with
"""
import os
from ref_model import load_split
from hw_model import OUT_DIR


def write(name, X, y):
    with open(os.path.join(OUT_DIR, name), "w") as f:
        for x, t in zip(X, y):
            f.write(f"{bytes(int(v) for v in x).hex()} {int(t)}\n")
    print(f"wrote {len(y)} samples to {OUT_DIR}/{name}")


if __name__ == "__main__":
    Xtr, Xte, ytr, yte = load_split()
    os.makedirs(OUT_DIR, exist_ok=True)
    write("vectors.txt", Xte, yte)
    write("train.txt", Xtr, ytr)
