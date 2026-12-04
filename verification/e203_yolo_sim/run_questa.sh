#!/usr/bin/env bash
# Run a program on the E203 with a 16 MiB DTCM (hardware/e203_yolo/rtl) in QuestaSim.
# Same testbench (tb_yolo.v) and same arguments as run.sh (Icarus).
# Usage: run_questa.sh <program>.verilog <dtcm_model>.hex
# Env:   MAX_CYCLES (default 50000000)  HEARTBEAT (default 1000000, 0 = off)
#        LM_LICENSE_FILE / MGLS_LICENSE_FILE must point to the license (set in ~/.bashrc)
# Output: printed and saved to build/questa/<program>.log
set -euo pipefail

if [ $# -ne 2 ]; then
  echo "usage: $0 <program>.verilog <dtcm_model>.hex" >&2
  exit 2
fi
if [ -z "${LM_LICENSE_FILE:-}${MGLS_LICENSE_FILE:-}" ]; then
  echo "QuestaSim license not set: export LM_LICENSE_FILE=... (see ~/.bashrc)" >&2
  exit 1
fi
PROG=$(readlink -f "$1")
DTCM=$(readlink -f "$2")
HERE=$(cd "$(dirname "$0")" && pwd)
RTL=$(cd "$HERE/../../hardware/e203_yolo/rtl" && pwd)
OUT=$HERE/build/questa
mkdir -p "$OUT"
cd "$OUT"

# (Re)compile when the RTL copy, the testbench or this script changed
if [ ! -f "$OUT/compiled.stamp" ] || [ -n "$(find "$RTL" "$HERE/tb_yolo.v" "$HERE/run_questa.sh" -newer "$OUT/compiled.stamp" -print -quit)" ]; then
  echo "Compiling E203 (16 MiB DTCM) + tb_yolo with vlog/vopt ..."
  T0=$SECONDS
  rm -rf work && vlib work > /dev/null
  vlog -quiet +define+DISABLE_SV_ASSERTION=1 \
    +incdir+"$RTL/core" +incdir+"$RTL/perips" +incdir+"$RTL/perips/apb_i2c" \
    $(ls "$RTL"/*/*.v "$RTL"/*/*/*.v) "$HERE/tb_yolo.v" > compile.log 2>&1 || { tail -20 compile.log; exit 1; }
  vopt -quiet tb_yolo -o tb_opt >> compile.log 2>&1 || { tail -20 compile.log; exit 1; }
  touch compiled.stamp
  echo "Compiled in $((SECONDS - T0)) s"
fi

LOG=$OUT/$(basename "${PROG%.verilog}").log
T0=$SECONDS
vsim -c tb_opt +ITCM="$PROG" +DTCM="$DTCM" \
    +MAX_CYCLES="${MAX_CYCLES:-50000000}" +HEARTBEAT="${HEARTBEAT:-1000000}" \
    -do "run -all; quit -f" 2>&1 | tee "$LOG"
echo "Simulation took $((SECONDS - T0)) s (wall clock)" | tee -a "$LOG"
echo "Log saved to $LOG"
