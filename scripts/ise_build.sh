#!/usr/bin/env bash
# Headless ISE flow: xst -> ngdbuild -> map -> par -> trce -> bitgen.
# Run in any ISE 14.7 shell (ISE_SETTINGS overrides the settings64.sh path).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PART="xc6slx45-3csg324"
TOP="top"
UCF="$ROOT/constraints/atlys.ucf"
B="$ROOT/build/ise"
mkdir -p "$B/xst_tmp" "$B/xst_hdp"

# ISE's settings64.sh is not nounset-safe.
set +u
# shellcheck disable=SC1090
source "${ISE_SETTINGS:-/opt/Xilinx/14.7/ISE_DS/settings64.sh}"
set -u

# project file from rtl/files.txt (absolute paths)
: > "$B/$TOP.prj"
while IFS= read -r f; do
  f="${f%%#*}"; f="$(echo "$f" | xargs)"
  [ -z "$f" ] && continue
  echo "vhdl work \"$ROOT/$f\"" >> "$B/$TOP.prj"
done < rtl/files.txt

cat > "$B/$TOP.xst" <<XST
set -tmpdir $B/xst_tmp
set -xsthdpdir $B/xst_hdp
run
-ifn $B/$TOP.prj
-ifmt mixed
-ofn $B/$TOP
-ofmt NGC
-top $TOP
-p $PART
-opt_mode speed
-opt_level 1
XST

# Run every ISE tool from build/ise so scratch files land there.
cd "$B"
xst -ifn "$TOP.xst" -ofn "$TOP.syr"
ngdbuild -dd _ngo -uc "$UCF" -p "$PART" "$TOP.ngc" "$TOP.ngd"
map -w -p "$PART" -o "${TOP}_map.ncd" "$TOP.ngd" "$TOP.pcf"
par -w "${TOP}_map.ncd" "$TOP.ncd" "$TOP.pcf"
trce -v 12 -fastpaths -o "$TOP.twr" "$TOP.ncd" "$TOP.pcf"

# Timing gate: trce prints "N timing errors" / "Timing errors: N". Fail before bitgen unless
# ALLOW_TIMING_FAIL=1. A report with no recognizable zero-error line also counts as a failure.
ERR_RE="(^|[^0-9])[1-9][0-9]* timing errors?|Timing errors?: *[1-9]"
OK_RE="(^|[^0-9])0 timing errors?|Timing errors?: *0|All constraints were met"
if grep -Eiq "$ERR_RE" "$TOP.twr" || ! grep -Eiq "$OK_RE" "$TOP.twr"; then
  echo "!! TIMING ERRORS in $B/$TOP.twr:"
  grep -Ei "timing errors?|constraints? (were|not) met|Score" "$TOP.twr" | head -n 10 || true
  if [ "${ALLOW_TIMING_FAIL:-0}" = "1" ]; then
    echo "!! ALLOW_TIMING_FAIL=1 set: continuing to bitgen despite timing failure"
  else
    echo "!! Refusing to run bitgen. Fix timing or rerun with ALLOW_TIMING_FAIL=1."
    exit 1
  fi
else
  echo "Timing OK (0 timing errors)"
fi

bitgen -w -g StartUpClk:JtagClk "$TOP.ncd" "$ROOT/build/$TOP.bit" "$TOP.pcf"

echo "Bitstream: build/$TOP.bit"
echo "Reports in build/ise: $TOP.syr ${TOP}_map.mrp $TOP.par $TOP.twr"
