#!/usr/bin/env bash
# Run a program on the E203 with a 16 MiB DTCM (hardware/e203_yolo/rtl) in Icarus Verilog.
# Usage: run.sh <program>.verilog <dtcm_model>.hex
# Env:   MAX_CYCLES (default 50000000)  HEARTBEAT (default 1000000, 0 = off)  DUMPWAVE=1
# Output: printed and saved to build/<program>.log
set -euo pipefail

if [ $# -ne 2 ]; then
  echo "usage: $0 <program>.verilog <dtcm_model>.hex" >&2
  exit 2
fi
PROG=$(readlink -f "$1")
DTCM=$(readlink -f "$2")
HERE=$(cd "$(dirname "$0")" && pwd)
RTL=$(cd "$HERE/../../hardware/e203_yolo/rtl" && pwd)
OUT=$HERE/build
mkdir -p "$OUT"

# (Re)compile when the RTL copy, the testbench or this script changed
if [ ! -f "$OUT/vvp.exec" ] || [ -n "$(find "$RTL" "$HERE/tb_yolo.v" "$HERE/run.sh" -newer "$OUT/vvp.exec" -print -quit)" ]; then
  echo "Compiling E203 (16 MiB DTCM) + tb_yolo ..."
  T0=$SECONDS
  iverilog -o "$OUT/vvp.exec" -g2005-sv -s tb_yolo -D DISABLE_SV_ASSERTION=1 -D iverilog=1 \
    -I "$RTL/core/" -I "$RTL/perips/" -I "$RTL/perips/apb_i2c/" \
    $(ls "$RTL"/*/*.v "$RTL"/*/*/*.v) "$HERE/tb_yolo.v"
  echo "Compiled in $((SECONDS - T0)) s"
fi

LOG=$OUT/$(basename "${PROG%.verilog}").log
cd "$OUT"
T0=$SECONDS
vvp "$OUT/vvp.exec" -lxt2 +ITCM="$PROG" +DTCM="$DTCM" \
    +MAX_CYCLES="${MAX_CYCLES:-50000000}" +HEARTBEAT="${HEARTBEAT:-1000000}" +DUMPWAVE="${DUMPWAVE:-0}" \
    2>&1 | tee "$LOG"
echo "Simulation took $((SECONDS - T0)) s (wall clock)" | tee -a "$LOG"
echo "Log saved to $LOG"
