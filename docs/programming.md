# Programming the Atlys

`make prog` loads `build/top.bit` over the PROG micro-USB port by calling an `atlys-prog` wrapper
(set `ATLYS_PROG` or `local.mk` to point at it). `make bit` runs `ISE_WORK=<repo> $(ISE_RUN) bash scripts/ise_build.sh`, and `make prog` runs
`ISE_WORK=<repo> $(ATLYS_PROG) build/top.bit`. With a native ISE install, use `make bit ISE_RUN=env`
and program the board with your own tool.

The author's wrapper (macOS) forwards the USB device into
Docker Desktop with USB/IP (the author's macOS setup), then runs iMPACT with the Digilent plug-in. It takes about 1.5 min.

The UART micro-USB port enumerates as `/dev/cu.usbmodem*` on macOS (built-in CDC driver) and as
`/dev/ttyUSB*` on Linux. Pass it as `PORT=...` to `make demo` / `make showcase`.

Untested alternatives: Digilent Adept `djtgcfg`, or iMPACT on a native Linux or Windows machine.
