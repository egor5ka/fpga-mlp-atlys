# Simulation + Python reference image (GHDL, numpy, scikit-learn). Build with `make sim-image`.
# The GHDL images are published for linux/amd64; on Apple Silicon Docker Desktop runs them under
# emulation, hence the explicit --platform.
FROM --platform=linux/amd64 ghdl/ghdl:ubuntu22-mcode

RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-pip \
 && rm -rf /var/lib/apt/lists/*

# Pinned for reproducible reference numbers
RUN pip3 install --no-cache-dir numpy==1.26.4 scikit-learn==1.4.2

WORKDIR /work
