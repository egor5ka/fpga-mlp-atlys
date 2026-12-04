"""Write build/vectors/top_trace.txt for sim/tb_top.vhd (decimal integers only).

Scenario (matches the top defaults: SEED 0x12345678, LR_SHIFT = hw_model.LR_SHIFT):
  INIT; LOAD the first N_TRAIN training samples at idx 0..N_TRAIN-1;
  TRAIN cnt=N_TRAIN epochs=EPOCHS;
  INFER the first N_INFER test vectors before TRAIN (initial weights) and again after it.
Format:
  line 1: LR_SHIFT SEED(signed int32) N_TRAIN EPOCHS CORRECT_LAST_EPOCH N_INFER
  N_TRAIN lines: label p0..p63
  N_INFER lines: pred_before_train pred_after_train p0..p63
CORRECT_LAST_EPOCH counts forward pred == label during the last epoch (online, as the RTL does).
"""
import argparse
import os
from ref_model import load_split
import hw_model as hm
from hw_model import OUT_DIR, s32


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr-shift", type=int, default=hm.LR_SHIFT)
    ap.add_argument("--seed", type=lambda s: int(s, 0), default=hm.DEFAULT_SEED)
    ap.add_argument("--n-train", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--n-infer", type=int, default=5)
    args = ap.parse_args()
    Xtr, Xte, ytr, yte = load_split()
    p = hm.init_weights(args.seed)
    pre = [hm.infer(p, x) for x in Xte[:args.n_infer]]
    correct = 0
    for ep in range(args.epochs):
        correct = 0
        for x, y in zip(Xtr[:args.n_train], ytr[:args.n_train]):
            pred = hm.train_step(p, int(y), x, args.lr_shift)
            correct += int(pred == int(y))
    lines = [f"{args.lr_shift} {s32(args.seed)} {args.n_train} {args.epochs} {correct} "
             f"{args.n_infer}"]
    for x, y in zip(Xtr[:args.n_train], ytr[:args.n_train]):
        lines.append(" ".join(map(str, [int(y)] + [int(v) for v in x])))
    for x, pr in zip(Xte[:args.n_infer], pre):
        lines.append(" ".join(map(str, [pr, hm.infer(p, x)] + [int(v) for v in x])))
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "top_trace.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote top_trace.txt ({args.n_train} samples x {args.epochs} epochs, "
          f"correct in last epoch {correct}/{args.n_train}, {args.n_infer} infer vectors) "
          f"to {OUT_DIR}")
