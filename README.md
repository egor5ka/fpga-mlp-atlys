# fpga-mlp-atlys

64-16-10 MLP trained on-chip on a Spartan-6: 96.67% on held-out digits, bit-exact with its Python model.

![make showcase running on the Atlys board](docs/showcase.svg)

*Output of `make showcase` on the board: untrained guesses, on-chip training, then test digits.*

The network (64 inputs, 16 sigmoid hidden units, 10 sigmoid outputs) does its forward pass,
backpropagation and per-sample SGD in fixed-point VHDL on a Digilent Atlys (xc6slx45, 100 MHz). A
UART host loads the training digits (scikit-learn `load_digits`, 8x8) once, tells the board to train,
and reads back predictions. Every number below was measured: in Python, in GHDL simulation, in the
ISE 14.7 reports and on the board.

## Results

| Metric | Value |
|---|---|
| Board test accuracy (1347 samples x 18 epochs trained on-chip) | **96.67% (435/450)**, equal to the bit-exact model |
| Board train accuracy, last epoch | 99.26% (1337/1347) |
| Float reference (`ref_model.py`) | 97.78% |
| Training time | **1.94 µs/sample** (194 busy cycles); 47.0 ms for 18 epochs x 1347 (4,703,724 cycles) |
| Inference time | 1.07 µs (107 busy cycles) |
| Simulated start to done | 196 cycles TRAIN, 109 cycles INFER (`tb_mlp_core`) |
| UART wall clock per INFER | about 6.6 ms (about 6.1 ms in theory: 70 bytes at 115200 baud) |
| Fmax | 101.0 MHz (9.899 ns), 0.10 ns slack at the 100 MHz constraint |
| DSP48A1 | 16 / 58 |
| Block RAM | 41 RAMB16 + 17 RAMB8 |
| Slice LUTs | 8,361 (30%) |
| Slice registers | 5,762 (10%) |
| Occupied slices | 2,587 (37%) |

Cycle counts come from the on-chip counter (core busy clocks, returned in the UART reply), so they
exclude the UART transfer. The full board log is in
[docs/board_run_2026-12-03.log](docs/board_run_2026-12-03.log).

## Architecture

```mermaid
flowchart LR
  PC[Host PC] -- UART 115200 8N1 --> RX[uart_rx]
  RX --> FSM[Command FSM in top: INIT / LOAD / TRAIN / INFER]
  FSM --> RAM[(sample_ram: 2048 x 64 pixels + labels)]
  FSM --> IB[INFER pixel buffer]
  subgraph CORE[mlp_core]
    SEQ[Sequencer]
    L[16 x mlp_lane: W1 column, B1, W2 row, one DSP48A1 each]
    T[Adder tree over the 16 lane products]
    ROM[Shared sigmoid ROM, 1024 entries]
    C[Central unit: B2, acc2, o, d2, argmax]
    SEQ --> L
    L --> T --> C
    L <--> ROM
    C <--> ROM
    C -- d2 --> L
  end
  RAM -- x_data --> CORE
  IB -- x_data --> CORE
  CORE -- pred, busy cycles --> FSM
  FSM --> TX[uart_tx] -- UART --> PC
```

- `mlp_lane` (x16): one hidden neuron. Holds its W1 column, B1, W2 row, h and d1, with one DSP48A1.
- `mlp_core`: sequencer and central unit (layer-2 adder tree, B2, output error d2, argmax) around a
  single sigmoid ROM shared by hidden and output activations.
- `top`: UART command FSM (INIT, LOAD, TRAIN, INFER), input clamping, cycle counter and LEDs.
- `sample_ram`: block RAM for 2048 training samples (5-bit pixels, 4-bit labels).
- `uart_rx` / `uart_tx`: 8N1 transceivers parameterized by `CLK_HZ` and `BAUD`.

## How it works

The arithmetic is fully specified in [docs/hw_spec.md](docs/hw_spec.md); this is the short version.

- **Formats.** Pixels are 5-bit integers 0..16. Master weights and biases are 24-bit with 20 fraction
  bits. The multiplier sees `W >> 6` (18 bits, 14 fraction bits), which fits the DSP48A1's 18x18
  multiplier. Activations have 12 fraction bits. The hidden error and delta (e, d1) saturate at
  18 bits; the output delta d2 is 14-bit (-4096..4096) and never needs to.
- **Sigmoid.** A 1024-entry ROM covers z in [-8, 8) at 1/64 steps and returns 0..4096. The loss is
  binary cross-entropy on sigmoid outputs, so the output error is just `d2 = o - t`. The ROM package
  is generated from the Python model by `python/gen_lut.py`.
- **16-lane schedule.** Layer 1 takes 64 steps, one pixel per step, with all 16 lanes multiplying the
  same pixel by their own weights. Layer 2 takes 10 steps through an adder tree over the lane
  products. The hidden error takes 10 steps, the W2 update 10 and the W1 update 64, plus sigmoid and
  pipeline overhead. One TRAIN sample is 194 busy cycles.
- **Bit-exact loop.** `python/hw_model.py` is an integer-only model of the spec. Its exporters
  (`export_hw_trace.py`, `export_top_trace.py`) write stimulus together with the expected
  predictions and weights. `tb_mlp_core` replays one trace and compares every TRAIN prediction, all
  weights and biases, and every INFER prediction; `tb_top` replays another through the UART,
  checking replies and cycle counts. The same model predicted the board's accuracy, and the board
  matched it exactly.

## Methodology

The split is 75/25 stratified (`random_state=0`): 1347 training and 450 test digits. LR_SHIFT (4..7)
and the epoch count (1..20) were chosen by `hw_model.py --tune` (part of `make ref`), which trains on
the first 80% of the training split and scores the last 20% (270 samples). LR_SHIFT=4 and 18 epochs gave
96.67% validation accuracy; the model was then trained on the full training split with those settings
and scored once on the test set, giving 96.67%. The float reference (97.78%) is a different training
setup, not a model of the RTL: float64 with softmax and cross-entropy, shuffled sample order and a
numpy init, where the hardware uses sigmoid outputs with BCE, fixed point, the stored sample order
and an xorshift init.

## Reproduce

Prerequisites: Docker, an ISE 14.7 environment (for the bitstream only), the board, and host
Python 3 (for the pyserial venv used by `make demo` and `make showcase`). Optional: `surfer` for
`make wave`. On Linux, serial access needs your user in the `dialout` group (or equivalent).

```
make sim-image          # build the GHDL + Python Docker image
make ref                # Python models, --tune, test vectors, traces, sigmoid LUT
make sim                # GHDL testbenches in Docker (about 7 minutes; needs make ref)
```

`make bit` runs `ISE_WORK=<repo> $(ISE_RUN) bash scripts/ise_build.sh`, and `make prog` runs
`ISE_WORK=<repo> $(ATLYS_PROG) build/top.bit`. The default wrappers `ise-run` and `atlys-prog` wrap
an ISE 14.7 Docker image and are not included. Set `ISE_RUN` and `ATLYS_PROG` (or put them in
`local.mk`, which is gitignored). On a machine with ISE 14.7 installed natively, use
`make bit ISE_RUN=env` (the script sources `/opt/Xilinx/14.7/ISE_DS/settings64.sh`, or the path in
`ISE_SETTINGS`) and load `build/top.bit` with your own tool. See
[docs/programming.md](docs/programming.md) for loading the bitstream.

```
make bit                # ISE build, writes build/top.bit (about 12 minutes)
make prog               # program the board
python3 -m venv .venv && .venv/bin/pip install -r host/requirements.txt
make demo PORT=/dev/cu.usbmodem101 EPOCHS=18       # N=50 limits the test vectors
make showcase PORT=/dev/cu.usbmodem101 EPOCHS=18   # paced terminal version for recordings
```

Both host scripts accept `--dry-run` to talk to a fake in-process board (answers are random):

```
python3 host/demo_uart.py --dry-run --n-test 5
python3 host/showcase.py --dry-run --delay 0 --no-color
```

To record a GIF (asciinema and agg are optional and not installed by this repo):

```
asciinema rec showcase.cast -c "make showcase"
agg showcase.cast showcase.gif
```

## UART protocol

115200 8N1.

| Command | Bytes in | Reply |
|---|---|---|
| INIT | `'I'` | `'K'` |
| LOAD | `'L'`, idx_hi, idx_lo, label, 64 pixels | `'K'`, or `'E'` if idx >= 2048 (nothing stored) |
| TRAIN | `'T'`, cnt_hi, cnt_lo, epochs | `'K'`, 4-byte busy cycles, 2-byte correct count of the last epoch |
| INFER | `0xA5`, 64 pixels | class byte, 4-byte busy cycles |

LEDs: 3:0 last prediction, 6 UART activity, 7 busy, 4 and 5 off.

Inputs are clamped, not rejected: pixels above 16 become 16, labels above 9 become 9, and a TRAIN
count above 2048 becomes 2048. A LOAD with idx >= 2048 is consumed and answered with `'E'`. A
multi-byte command that stalls for 10 ms is abandoned. Details are in
[docs/hw_spec.md](docs/hw_spec.md).

## Repository layout

```
rtl/          VHDL-93 sources, compile order in files.txt
              (sigmoid_lut_pkg.vhd is generated by `make ref` but committed)
sim/          self-checking testbenches: tb_mlp_core (bit-exact), tb_top (UART end to end)
python/       float reference, bit-exact model, trace/vector exporters, LUT generator
host/         UART demo and terminal showcase
constraints/  atlys.ucf pin and timing constraints
scripts/      sim.sh (GHDL runner), ise_build.sh (headless ISE flow)
docker/sim/   GHDL + numpy + scikit-learn image
docs/         hardware spec, programming notes, board run log
```

## License

MIT, Egor_ka. See [LICENSE](LICENSE).
