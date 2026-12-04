"""Live board demo: train the MLP on the Atlys over USB-UART, then run inference on test digits.

UART protocol (115200 8N1, see docs/hw_spec.md):
  INIT  'I'                                   -> 'K'
  LOAD  'L' idx_hi idx_lo label 64*pixel      -> 'K'
  TRAIN 'T' cnt_hi cnt_lo epochs              -> 'K' cycles(4, BE) correct(2, BE)
  INFER 0xA5 64*pixel                         -> class(1) cycles(4, BE)
Input handling on the board (see docs/hw_spec.md): pixels > 16 are clamped to 16, labels > 9 to 9,
TRAIN cnt is clamped to 2048, LOAD with idx >= 2048 is ignored and answered with 'E' instead of 'K'.
This script only sends valid values. The board abandons a half-received command after about 10 ms
without a byte (BOARD_TIMEOUT_S), so a host that times out waits RESYNC_WAIT_S before continuing.
Board compute time = cycles / 100 MHz (core busy cycles only, UART transfer excluded).
"""
import argparse
import os
import random
import sys
import time

CLK_HZ = 100_000_000
SYNC = 0xA5
MAX_SAMPLES = 2048
BOARD_TIMEOUT_S = 0.010        # inter-byte timeout in rtl/top.vhd
RESYNC_WAIT_S = 2 * BOARD_TIMEOUT_S
FAKE_TRAIN_CYCLES = 194        # busy cycles per TRAIN sample, as the board counts them
FAKE_INFER_CYCLES = 107        # busy cycles per INFER


def load_samples(path, n):
    """Parse a vectors file: one line per sample, "<128 hex chars = 64 pixel bytes> <label> [...]".

    Works for build/vectors/vectors.txt (test split) and build/vectors/train.txt (train split).
    """
    out = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            h, y, *_ = line.split()
            pix = bytes.fromhex(h)
            if len(pix) != 64:
                sys.exit(f"{path}: expected 64 pixel bytes per line, got {len(pix)}")
            out.append((pix, int(y)))
    return out if n is None else out[:n]


class FakeSerial:
    """In-process stand-in for the board: speaks the protocol, answers randomly."""

    def __init__(self, seed=1):
        self.rng = random.Random(seed)
        self.timeout = 1.0
        self._in = bytearray()
        self._out = bytearray()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def reset_input_buffer(self):
        self._out.clear()

    def write(self, data):
        self._in += data
        while self._in:
            c = self._in[0]
            if c == ord("I"):
                del self._in[:1]
                self._out += b"K"
            elif c == ord("L"):
                if len(self._in) < 68:
                    return
                del self._in[:68]
                self._out += b"K"
            elif c == ord("T"):
                if len(self._in) < 4:
                    return
                cnt = (self._in[1] << 8) | self._in[2]
                ep = self._in[3]
                del self._in[:4]
                cycles = cnt * ep * FAKE_TRAIN_CYCLES
                correct = sum(self.rng.random() < 0.9 for _ in range(cnt))
                self._out += b"K" + cycles.to_bytes(4, "big") + correct.to_bytes(2, "big")
            elif c == SYNC:
                if len(self._in) < 65:
                    return
                del self._in[:65]
                self._out += bytes([self.rng.randint(0, 9)]) + \
                    FAKE_INFER_CYCLES.to_bytes(4, "big")
            else:
                del self._in[:1]

    def read(self, n):
        r = bytes(self._out[:n])
        del self._out[:n]
        return r


def open_port(port, baud, timeout, dry_run=False):
    """Return a context manager for the board: a pyserial port, or FakeSerial for --dry-run."""
    if dry_run:
        return FakeSerial()
    try:
        import serial
    except ImportError:
        sys.exit("pyserial missing. Create the host venv:\n"
                 "  python3 -m venv .venv && .venv/bin/pip install -r host/requirements.txt")
    return serial.Serial(port, baud, timeout=timeout)


def expect_k(ser, what):
    r = ser.read(1)
    if r != b"K":
        sys.exit(f"{what}: expected 'K' from the board, got {r!r}. "
                 "Check the port, the bitstream and that the board is not mid-command "
                 "(press the reset button).")


def upload_sample(ser, i, pix, label):
    """LOAD one training sample at index i and wait for 'K'."""
    ser.write(bytes([ord("L"), i >> 8, i & 0xFF, label]) + pix)
    expect_k(ser, f"LOAD sample {i}")


def train_board(ser, cnt, epochs, timeout):
    """TRAIN on samples 0..cnt-1; returns (cycles, correct_last_epoch). Exits on a bad reply."""
    ser.timeout = max(timeout, 5.0 + cnt * epochs * 50e-6)
    ser.write(bytes([ord("T"), cnt >> 8, cnt & 0xFF, epochs]))
    r = ser.read(7)
    ser.timeout = timeout
    if len(r) < 7 or r[0] != ord("K"):
        sys.exit(f"TRAIN: bad or missing reply ({r!r})")
    return int.from_bytes(r[1:5], "big"), int.from_bytes(r[5:7], "big")


def infer_one(ser, pix):
    """INFER one sample; returns (class, cycles), or None if the board reply timed out.

    After a timeout the board may be mid-command: stay silent longer than its inter-byte timeout so
    it returns to IDLE, and drop anything it sent meanwhile.
    """
    ser.write(bytes([SYNC]) + pix)
    r = ser.read(5)
    if len(r) < 5:
        ser.reset_input_buffer()
        time.sleep(RESYNC_WAIT_S)
        ser.reset_input_buffer()
        return None
    return r[0], int.from_bytes(r[1:5], "big")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", help="serial port (required unless --dry-run)")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--n-test", type=int, default=None,
                    help="number of test vectors to infer (default: all)")
    ap.add_argument("--n-train", type=int, default=None,
                    help=f"training samples to upload (default: all, max {MAX_SAMPLES})")
    ap.add_argument("--epochs", type=int, default=18, help="training epochs (1..255)")
    ap.add_argument("--vectors", default="build/vectors/vectors.txt",
                    help="held-out test vectors written by `make ref` (default: %(default)s)")
    ap.add_argument("--train-file", default="build/vectors/train.txt",
                    help="training set, `hexpixels label` per line (default: %(default)s)")
    ap.add_argument("--infer-only", action="store_true",
                    help="skip INIT/upload/train, infer with the weights already on the board")
    ap.add_argument("--dry-run", action="store_true",
                    help="fake in-process board with random answers (no hardware, no pyserial)")
    ap.add_argument("--timeout", type=float, default=1.0, help="serial read timeout in seconds")
    args = ap.parse_args()

    if not 1 <= args.epochs <= 255:
        sys.exit("--epochs must be in 1..255")
    if not args.dry_run and not args.port:
        sys.exit("--port is required (or use --dry-run)")

    if not os.path.isfile(args.vectors):
        sys.exit(f"vectors file not found: {args.vectors}\nRun `make ref` first.")
    train = []
    if not args.infer_only:
        if not os.path.isfile(args.train_file):
            sys.exit(f"training file not found: {args.train_file}\n"
                     "Run `make ref` first, or pass --train-file, or use --infer-only.")
        train = load_samples(args.train_file, args.n_train)[:MAX_SAMPLES]
        if not train:
            sys.exit(f"{args.train_file}: no samples")
    tests = load_samples(args.vectors, args.n_test)
    if args.n_test is not None:
        print(f"using a subset of {len(tests)} test vectors (--n-test {args.n_test})")

    with open_port(args.port, args.baud, args.timeout, args.dry_run) as ser:
        ser.timeout = args.timeout
        ser.reset_input_buffer()

        if not args.infer_only:
            ser.write(b"I")
            expect_k(ser, "INIT")
            print("INIT ok")

            t0 = time.perf_counter()
            for i, (pix, label) in enumerate(train):
                upload_sample(ser, i, pix, label)
                if (i + 1) % 100 == 0 or i + 1 == len(train):
                    print(f"uploaded {i + 1}/{len(train)} samples")
            print(f"upload took {time.perf_counter() - t0:.1f} s")

            cnt = len(train)
            cycles, correct = train_board(ser, cnt, args.epochs, args.timeout)
            total_us = cycles / CLK_HZ * 1e6
            print(f"TRAIN {args.epochs} epochs x {cnt} samples: "
                  f"board compute {total_us:.1f} us total, "
                  f"{cycles / (CLK_HZ / 1e6) / (cnt * args.epochs):.2f} us/sample "
                  f"({cycles} cycles)")
            print(f"train accuracy (last epoch, online): "
                  f"{correct}/{cnt} = {100 * correct / cnt:.1f}%")

        ok = total = timeouts = 0
        board_us = 0.0
        t0 = time.perf_counter()
        for i, (pix, label) in enumerate(tests, 1):
            r = infer_one(ser, pix)
            total += 1
            if r is None:
                timeouts += 1  # a timeout counts as a wrong sample
                print(f"[{i}] timeout waiting for board reply "
                      f"acc={100 * ok / total:.1f}% timeouts={timeouts}")
                continue
            ok += int(r[0] == label)
            board_us += r[1] / CLK_HZ * 1e6
            print(f"[{i}] true={label} pred={r[0]} acc={100 * ok / total:.1f}% "
                  f"timeouts={timeouts} board={board_us / max(total - timeouts, 1):.2f} us/sample")
        wall = time.perf_counter() - t0

    if total:
        print(f"\nFinal: {ok}/{total} correct ({100 * ok / total:.1f}%), timeouts: {timeouts}")
        print(f"Board inference compute: "
              f"{board_us / max(total - timeouts, 1):.2f} us/sample @ 100 MHz")
        print(f"Wall clock incl. UART transfer: {1e6 * wall / total:.0f} us/sample")
    if args.dry_run:
        print("(dry run: fake board, answers are random)")


if __name__ == "__main__":
    main()
