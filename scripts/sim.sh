#!/usr/bin/env bash
# Run inside the sim container: analyze rtl/files.txt and sim/tb_*.vhd, run every testbench.
set -euo pipefail
cd "$(dirname "$0")/.."

STD="--std=93"
WORK=build/ghdl
STOP="${STOP_TIME:-40ms}"
mkdir -p "$WORK"

# RTL in listed order (skip blanks and comments)
while IFS= read -r f; do
  f="${f%%#*}"; f="$(echo "$f" | xargs)"
  [ -z "$f" ] && continue
  echo "== analyze $f"
  ghdl -a $STD --workdir="$WORK" "$f"
done < rtl/files.txt

shopt -s nullglob
tbs=(sim/tb_*.vhd)
if [ ${#tbs[@]} -eq 0 ]; then echo "No testbenches in sim/"; exit 1; fi
for tb in "${tbs[@]}"; do
  echo "== analyze $tb"
  ghdl -a $STD --workdir="$WORK" "$tb"
done

fail=0
for tb in "${tbs[@]}"; do
  name="$(basename "$tb" .vhd)"
  echo "== run $name"
  ghdl -e $STD --workdir="$WORK" "$name"
  if ! ghdl -r $STD --workdir="$WORK" "$name" --stop-time="$STOP" --wave="build/$name.ghw"; then
    echo "!! $name FAILED"; fail=1
  fi
done
[ $fail -eq 0 ] && echo "ALL TESTBENCHES PASSED" || { echo "SOME TESTBENCHES FAILED"; exit 1; }
