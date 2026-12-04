# fpga-mlp-atlys: trainable 64-16-10 fixed-point MLP on a Digilent Atlys (Spartan-6).
# Simulation and Python run in Docker; the ISE build and board tools are external wrappers.
-include local.mk

PLAT       ?= linux/amd64
SIM_IMG    ?= fpga-mlp-sim
# ISE 14.7 build and board-programming wrappers, expected on PATH (override or set in local.mk).
ISE_RUN    ?= ise-run
ATLYS_PROG ?= atlys-prog
# Atlys UART port: /dev/cu.usbmodem* on macOS, /dev/ttyUSB* on Linux
PORT       ?= /dev/cu.usbmodem101
N          ?=
EPOCHS     ?= 18
VENV       ?= .venv
RUN_SIM     = docker run --rm --user $$(id -u):$$(id -g) -e HOME=/tmp --platform $(PLAT) -v "$(CURDIR)":/work -w /work $(SIM_IMG)

.DEFAULT_GOAL := help
.PHONY: help sim-image sim wave ref bit prog check-host demo showcase clean

help:
	@echo "sim-image  build the GHDL + Python Docker image"
	@echo "sim        run every sim/tb_*.vhd in Docker (needs make ref)"
	@echo "wave       open the newest build/*.ghw in surfer"
	@echo "ref        Python models, test vectors, traces and the sigmoid LUT (Docker)"
	@echo "bit        ISE build, writes build/top.bit (ISE_RUN)"
	@echo "prog       load build/top.bit into the board (ATLYS_PROG)"
	@echo "demo       train and test on the board (PORT, EPOCHS, N=test vectors)"
	@echo "showcase   paced terminal demo for recordings (PORT, EPOCHS)"
	@echo "clean      remove build/"

sim-image:
	docker build --platform $(PLAT) -t $(SIM_IMG) docker/sim

sim:
	@if [ ! -f build/vectors/hw_trace.txt ] || [ ! -f build/vectors/top_trace.txt ]; then \
	  echo "build/vectors/{hw_trace,top_trace}.txt missing. Run 'make ref' first."; \
	  exit 1; \
	fi
	mkdir -p build
	$(RUN_SIM) bash scripts/sim.sh

wave:
	@f=$$(ls -t build/*.ghw 2>/dev/null | head -n1); \
	if [ -z "$$f" ]; then echo "No build/*.ghw found. Run 'make sim' first."; exit 1; fi; \
	echo "Opening $$f"; surfer "$$f"

ref:
	mkdir -p build
	$(RUN_SIM) bash -c "python3 python/ref_model.py \
	  && python3 python/export_vectors.py \
	  && python3 python/hw_model.py \
	  && python3 python/gen_lut.py \
	  && python3 python/export_hw_trace.py \
	  && python3 python/export_top_trace.py \
	  && python3 python/hw_model.py --tune"

bit:
	mkdir -p build
	@command -v "$(ISE_RUN)" >/dev/null || { echo "$(ISE_RUN) not found, set ISE_RUN"; exit 1; }
	ISE_WORK="$(CURDIR)" "$(ISE_RUN)" bash scripts/ise_build.sh

prog:
	@test -f build/top.bit || { echo "build/top.bit not found. Run 'make bit' first."; exit 1; }
	@command -v "$(ATLYS_PROG)" >/dev/null \
	  || { echo "$(ATLYS_PROG) not found, set ATLYS_PROG"; exit 1; }
	ISE_WORK="$(CURDIR)" "$(ATLYS_PROG)" build/top.bit

# Shared precondition of demo and showcase: host venv with pyserial, vectors from `make ref`.
check-host:
	@if [ ! -x "$(VENV)/bin/python" ] || ! "$(VENV)/bin/python" -c "import serial" 2>/dev/null; then \
	  echo "Host venv with pyserial not found. Create it:"; \
	  echo "  python3 -m venv $(VENV) && $(VENV)/bin/pip install -r host/requirements.txt"; \
	  exit 1; \
	fi
	@if [ ! -f build/vectors/vectors.txt ] || [ ! -f build/vectors/train.txt ]; then \
	  echo "build/vectors/{vectors,train}.txt missing. Run 'make ref' first."; \
	  exit 1; \
	fi

demo: check-host
	$(VENV)/bin/python host/demo_uart.py --port $(PORT) $(if $(N),--n-test $(N),) \
	  --epochs $(EPOCHS) --vectors build/vectors/vectors.txt

showcase: check-host
	$(VENV)/bin/python host/showcase.py --port $(PORT) --epochs $(EPOCHS)

clean:
	rm -rf build
