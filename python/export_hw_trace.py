"""Write build/vectors/hw_trace.txt, the stimulus and expected results for sim/tb_mlp_core.vhd.

Whitespace-separated decimal integers only:
  line 1: LR_SHIFT SEED(signed int32) N_TRAIN N_TEST
  N_TRAIN lines: label pred_expected p0..p63      (forward pred during the train step)
  16 lines (lane j): W1[0..63,j] B1[j] W2[j,0..9]  (75 ints), weights after the N_TRAIN steps
  1 line: B2[0..9]
  N_TEST lines: pred_expected p0..p63             (inference with the trained weights)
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
    ap.add_argument("--n-train", type=int, default=300)
    ap.add_argument("--n-test", type=int, default=100)
    args = ap.parse_args()
    Xtr, Xte, ytr, yte = load_split()
    os.makedirs(OUT_DIR, exist_ok=True)
    p = hm.init_weights(args.seed)
    lines = [f"{args.lr_shift} {s32(args.seed)} {args.n_train} {args.n_test}"]
    for x, y in zip(Xtr[:args.n_train], ytr[:args.n_train]):
        pred = hm.train_step(p, int(y), x, args.lr_shift)
        lines.append(" ".join(map(str, [int(y), pred] + [int(v) for v in x])))
    for j in range(hm.NH):
        row = list(p["W1"][:, j]) + [p["B1"][j]] + list(p["W2"][j, :])
        lines.append(" ".join(str(int(v)) for v in row))
    lines.append(" ".join(str(int(v)) for v in p["B2"]))
    for x in Xte[:args.n_test]:
        lines.append(" ".join(map(str, [hm.infer(p, x)] + [int(v) for v in x])))
    with open(os.path.join(OUT_DIR, "hw_trace.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote hw_trace.txt ({args.n_train} train, {args.n_test} test) to {OUT_DIR}")
