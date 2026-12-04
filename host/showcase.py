"""Terminal showcase: train the MLP on the Atlys FPGA live and show what the board does.

Built for screen recordings. Every number printed comes from the board (cycle counts, predictions,
correct counts) or from the host clock (upload and UART wall time). Protocol, file loading and port
handling are shared with demo_uart.py.
"""
import argparse
import os
import random
import shutil
import sys
import time

import demo_uart as du

PIX_SHADES = ["  ", "░░", "▒▒", "▓▓", "██"]
ASCII_RAMP = " .:-=+*#%@"
CARD_W = 16          # 8 pixels x 2 chars
GAP = 3
MAX_COLS = 4


class Style:
    def __init__(self, color, ascii_mode):
        self.color = color
        self.ascii = ascii_mode
        self.ok = "OK" if ascii_mode else "✓"
        self.bad = "X" if ascii_mode else "✗"
        self.us = "us" if ascii_mode else "µs"
        self.times = "x" if ascii_mode else "×"

    def _c(self, code, s):
        return f"\033[{code}m{s}\033[0m" if self.color else s

    def dim(self, s):
        return self._c("2", s)

    def bold(self, s):
        return self._c("1", s)

    def green(self, s):
        return self._c("32", s)

    def red(self, s):
        return self._c("31", s)

    def hi(self, s):
        return self._c("1;36", s)

    def pixel(self, v):
        v = max(0, min(16, v))
        if self.ascii:
            return ASCII_RAMP[v * (len(ASCII_RAMP) - 1) // 16] * 2
        return PIX_SHADES[0 if v == 0 else 1 if v <= 4 else 2 if v <= 8 else 3 if v <= 12 else 4]


def digit_lines(st, pix):
    return ["".join(st.pixel(pix[r * 8 + c]) for c in range(8)) for r in range(8)]


def mark_label(st, true, pred):
    """One-line label `true 7 board 7 <mark>`, padded to CARD_W visible chars."""
    good = pred == true
    mark = st.green(st.ok) if good else st.red(st.bad)
    p = "?" if pred is None else str(pred)
    plain_len = len(f"true {true} board {p} ") + len(st.ok if good else st.bad)
    pad = " " * max(0, CARD_W - plain_len)
    pcol = st.green(p) if good else st.red(p)
    return [st.dim("true ") + str(true) + st.dim(" board ") + pcol + " " + mark + pad]


def mistake_label(st, true, pred):
    p = "?" if pred is None else str(pred)
    a = st.dim("board said ") + st.red(p)
    b = st.dim("true ") + str(true)
    return [a + " " * (CARD_W - len("board said ") - len(p)),
            b + " " * (CARD_W - len("true ") - len(str(true)))]


def blank_card(n_label):
    return [" " * CARD_W] * (8 + n_label)


def term_cols():
    return shutil.get_terminal_size((80, 24)).columns


def n_cols(want=MAX_COLS):
    return max(1, min(want, (term_cols() + GAP) // (CARD_W + GAP)))


def draw_grid(cards, per_row, indent=2):
    """Print finished cards (list of line-lists) in rows."""
    pad = " " * indent
    sep = " " * GAP
    for start in range(0, len(cards), per_row):
        row = cards[start:start + per_row]
        for ln in range(len(row[0])):
            print(pad + sep.join(c[ln] for c in row).rstrip())
        print()


def progress(st, label, done, total, extra="", final=False, tty=True):
    if not tty and not final:
        return
    width = max(10, min(30, term_cols() - len(label) - len(extra) - 20))
    fill = width * done // max(total, 1)
    bar = ("#" if st.ascii else "█") * fill + ("-" if st.ascii else "░") * (width - fill)
    line = f"  {label} [{bar}] {done}/{total}" + (f"  {extra}" if extra else "")
    sys.stdout.write("\r" + line + ("\n" if final else ""))
    sys.stdout.flush()


def pick_varied(labels, k, rng, first=()):
    """Pick k distinct indices spread over as many classes as possible (round-robin by class).

    Indices in `first` come first (in order). Deterministic for a given rng state.
    """
    chosen = list(first)[:k]
    by_class = {}
    for i, y in enumerate(labels):
        if i not in chosen:
            by_class.setdefault(y, []).append(i)
    for v in by_class.values():
        rng.shuffle(v)
    classes = sorted(by_class)
    rng.shuffle(classes)
    while len(chosen) < k and any(by_class.values()):
        for c in classes:
            if len(chosen) >= k:
                break
            if by_class[c]:
                chosen.append(by_class[c].pop())
    return chosen


def box(st, lines, width):
    """Draw a box; lines are (plain_text, styled_text) pairs."""
    tl, tr, bl, br, h, v = (("+", "+", "+", "+", "-", "|") if st.ascii
                            else ("┌", "┐", "└", "┘", "─", "│"))
    print("  " + tl + h * (width + 2) + tr)
    for plain, styled in lines:
        print("  " + v + " " + styled + " " * (width - len(plain)) + " " + v)
    print("  " + bl + h * (width + 2) + br)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", help="serial port (required unless --dry-run)")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--epochs", type=int, default=18, help="training epochs (1..255)")
    ap.add_argument("--n-train", type=int, default=None,
                    help=f"training samples to upload (default: all, max {du.MAX_SAMPLES})")
    ap.add_argument("--show", type=int, default=12, help="digits in the after-training showcase")
    ap.add_argument("--delay", type=float, default=0.6, help="seconds between revealed digits")
    ap.add_argument("--no-color", action="store_true",
                    help="plain text (also automatic if not a TTY or NO_COLOR is set)")
    ap.add_argument("--ascii", action="store_true", help="ASCII characters instead of block glyphs")
    ap.add_argument("--dry-run", action="store_true",
                    help="fake in-process board with random answers (no hardware, no pyserial)")
    ap.add_argument("--seed-show", type=int, default=0,
                    help="seed for choosing the showcased digits")
    ap.add_argument("--vectors", default="build/vectors/vectors.txt",
                    help="held-out test vectors written by `make ref` (default: %(default)s)")
    ap.add_argument("--train-file", default="build/vectors/train.txt",
                    help="training set, `hexpixels label` per line (default: %(default)s)")
    ap.add_argument("--timeout", type=float, default=1.0, help="serial read timeout in seconds")
    args = ap.parse_args()

    if not 1 <= args.epochs <= 255:
        sys.exit("--epochs must be in 1..255")
    if args.show < 0 or args.delay < 0:
        sys.exit("--show and --delay must be >= 0")
    if not args.dry_run and not args.port:
        sys.exit("--port is required (or use --dry-run)")
    for f in (args.vectors, args.train_file):
        if not os.path.isfile(f):
            sys.exit(f"file not found: {f}\nRun `make ref` first.")
    train = du.load_samples(args.train_file, args.n_train)[:du.MAX_SAMPLES]
    tests = du.load_samples(args.vectors, None)
    if not train or not tests:
        sys.exit("empty training or test file")

    is_tty = sys.stdout.isatty()
    color = is_tty and not args.no_color and not os.environ.get("NO_COLOR")
    st = Style(color, args.ascii)
    animate = is_tty  # cursor movement for the reveal only on a real terminal

    rng = random.Random(args.seed_show)
    labels = [y for _, y in tests]
    per_row = n_cols()
    results = {}   # test idx -> (pred or None, cycles)

    def infer(i):
        r = du.infer_one(ser, tests[i][0])
        return (None, 0) if r is None else r

    # 1. Header
    print()
    print("  " + st.bold("On-chip training: 64-16-10 MLP on a Spartan-6 FPGA "
                         "(Digilent Atlys, 100 MHz)"))
    print("  " + st.dim("Fixed-point arithmetic, 16 parallel DSP lanes, per-sample SGD running "
                        "on the board."))
    if args.dry_run:
        print("  " + st.dim("(dry run: fake board, answers are random)"))
    print()

    with du.open_port(args.port, args.baud, args.timeout, args.dry_run) as ser:
        ser.timeout = args.timeout
        ser.reset_input_buffer()

        # 2. Before training
        ser.write(b"I")
        du.expect_k(ser, "INIT")
        first_per_class = {}
        for i, y in enumerate(labels):
            first_per_class.setdefault(y, i)
        before = [first_per_class[c]
                  for c in rng.sample(sorted(first_per_class), min(4, len(first_per_class)))]
        print("  " + st.bold("Before training") + st.dim("  untrained (random weights)"))
        print()
        cards = []
        for i in before:
            pred, _ = infer(i)
            cards.append(digit_lines(st, tests[i][0]) + mark_label(st, labels[i], pred))
        draw_grid(cards, per_row)

        # 3. Upload
        print("  " + st.bold("Uploading the training set over UART"))
        t0 = time.perf_counter()
        step = max(1, len(train) // 100)
        for i, (pix, label) in enumerate(train):
            du.upload_sample(ser, i, pix, label)
            if (i + 1) % step == 0 or i + 1 == len(train):
                progress(st, "upload", i + 1, len(train), tty=is_tty)
        up_s = time.perf_counter() - t0
        progress(st, "upload", len(train), len(train), final=True, tty=is_tty)
        print(f"  {len(train)} digits uploaded in {up_s:.1f} s")
        print()

        # 4. Train
        cnt = len(train)
        print("  " + st.bold(f"Training on the FPGA: {args.epochs} epochs {st.times} "
                             f"{cnt} digits..."), flush=True)
        if args.delay > 0:
            time.sleep(1.0)  # cosmetic pause only
        cycles, correct = du.train_board(ser, cnt, args.epochs, args.timeout)
        train_ms = cycles / du.CLK_HZ * 1e3
        train_us_sample = cycles / (du.CLK_HZ / 1e6) / (cnt * args.epochs)
        print("  " + st.dim("board compute time: ")
              + st.hi(f"{train_ms:.1f} ms total, {train_us_sample:.2f} {st.us}/sample"))
        print("  " + st.dim("train accuracy (last epoch, online): ")
              + st.hi(f"{correct}/{cnt} = {100 * correct / cnt:.1f}%"))
        print()

        # 5. Showcase
        k = min(args.show, len(tests))
        print("  " + st.bold("After training") + st.dim(f"  {k} digits, live from the board"))
        print()
        show = pick_varied(labels, k, rng, first=before)
        for start in range(0, len(show), per_row):
            row = show[start:start + per_row]
            done = []
            height = 9                       # 8 pixel rows + 1 label line
            if animate:
                for _ in range(height):
                    print()
                print()
            for i in row:
                if args.delay > 0:
                    time.sleep(args.delay)
                pred, cyc = infer(i)
                results[i] = (pred, cyc)
                done.append(digit_lines(st, tests[i][0]) + mark_label(st, labels[i], pred))
                if animate:
                    sys.stdout.write(f"\033[{height + 1}A")
                    cur = done + [blank_card(1)] * (len(row) - len(done))
                    for ln in range(height):
                        line = (" " * GAP).join(c[ln] for c in cur).rstrip()
                        sys.stdout.write("\r\033[K  " + line + "\n")
                    sys.stdout.write("\033[1B")
                    sys.stdout.flush()
            if not animate:
                draw_grid(done, per_row)

        # 6. Full test set
        rest = [i for i in range(len(tests)) if i not in results]
        print("  " + st.bold(f"Full test set: {len(tests)} held-out digits"))
        ok = sum(results[i][0] == labels[i] for i in results)
        t0 = time.perf_counter()
        for n, i in enumerate(rest, 1):
            pred, cyc = infer(i)
            results[i] = (pred, cyc)
            ok += int(pred == labels[i])
            seen = len(results)
            if n % 5 == 0 or n == len(rest):
                progress(st, "test  ", seen, len(tests),
                         extra=f"acc {100 * ok / seen:.1f}%", final=(n == len(rest)), tty=is_tty)
        wall = time.perf_counter() - t0
        print()

    # 7. Mistakes
    total = len(tests)
    timeouts = sum(results[i][0] is None for i in results)
    wrong = [i for i in sorted(results) if results[i][0] != labels[i]]
    if wrong:
        pick = pick_varied([labels[i] for i in wrong], min(4, len(wrong)), rng)
        pick = [wrong[j] for j in pick]
        print("  " + st.bold("Mistakes")
              + st.dim(f"  {len(wrong)} of {total} misclassified, showing {len(pick)}"))
        print()
        draw_grid([digit_lines(st, tests[i][0]) + mistake_label(st, labels[i], results[i][0])
                   for i in pick], per_row)

    # 8. Summary
    good = total - len(wrong)
    inf_us = sum(results[i][1] for i in results if results[i][0] is not None) / du.CLK_HZ * 1e6 \
        / max(total - timeouts, 1)
    rows = [
        f"trained on-chip in {train_ms:.1f} ms ({train_us_sample:.2f} {st.us}/sample, "
        f"{cycles} cycles)",
        f"inference {inf_us:.2f} {st.us}/sample compute",
        f"test accuracy {good}/{total} = {100 * good / total:.2f}%",
    ]
    if timeouts:
        rows.append(f"{timeouts} board timeouts counted as wrong")
    if args.dry_run:
        rows.append("dry run: fake board, no UART, answers are random")
    else:
        rows.append(f"UART wall clock: {1e3 * wall / max(len(rest), 1):.1f} ms/digit,")
        rows.append(f"dominated by the {args.baud}-baud link")
    width = max(len(r) for r in rows)
    print("  " + st.bold("Summary"))
    box(st, [(r, r) for r in rows], width)
    print()


if __name__ == "__main__":
    main()
