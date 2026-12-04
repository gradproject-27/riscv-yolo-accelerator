#!/usr/bin/env bash
# Run a program on the E203 with a 16 MiB DTCM (hardware/e203_yolo/rtl) in Verilator.
# Same testbench (tb_yolo.v) and same arguments as run.sh (Icarus), much faster.
# Usage: run_verilator.sh <program>.verilog <dtcm_model>.hex
# Env:   MAX_CYCLES (default 50000000)  HEARTBEAT (default 1000000, 0 = off)
# Output: printed and saved to build/verilator/<program>.log
# Needs: verilator (tested 4.038), g++, make
set -euo pipefail

if [ $# -ne 2 ]; then
  echo "usage: $0 <program>.verilog <dtcm_model>.hex" >&2
  exit 2
fi
PROG=$(readlink -f "$1")
DTCM=$(readlink -f "$2")
HERE=$(cd "$(dirname "$0")" && pwd)
RTL=$(cd "$HERE/../../hardware/e203_yolo/rtl" && pwd)
OUT=$HERE/build/verilator
EXE=$OUT/obj_dir/Vtb_yolo
mkdir -p "$OUT"

# (Re)build when the RTL copy, the testbench, the C++ driver or this script changed
if [ ! -x "$EXE" ] || [ -n "$(find "$RTL" "$HERE/tb_yolo.v" "$HERE/sim_main.cpp" "$HERE/run_verilator.sh" -newer "$EXE" -print -quit)" ]; then
  echo "Verilating E203 (16 MiB DTCM) + tb_yolo (first time takes a few minutes) ..."
  T0=$SECONDS
  # -Wno-fatal: the E203 RTL gives many style/lint warnings; "<= #1" delays are ignored (fine
  # for synchronous RTL).  --x-assign/--x-initial fast: no X modelling (2-state), like hardware.
  # FPGA_SOURCE: the E203's own FPGA setting. It turns the latch-based clock gates
  # (e203_clkgate.v) into plain wires and drops simulation-only X checkers; Verilator 4.x
  # cannot simulate the latch gates (the CPU never starts). Cycle counts were checked equal
  # to Icarus (README.md).
  verilator --cc --exe --build -j "$(nproc)" -O3 \
    --top-module tb_yolo -Mdir "$OUT/obj_dir" \
    --x-assign fast --x-initial fast --noassert \
    -Wno-fatal -Wno-lint -Wno-style -Wno-STMTDLY -Wno-MULTIDRIVEN -Wno-UNOPTFLAT \
    +define+DISABLE_SV_ASSERTION=1 \
    +define+FPGA_SOURCE \
    +incdir+"$RTL/core" +incdir+"$RTL/perips" +incdir+"$RTL/perips/apb_i2c" \
    -CFLAGS "-O2" \
    $(ls "$RTL"/*/*.v "$RTL"/*/*/*.v) "$HERE/tb_yolo.v" "$HERE/sim_main.cpp" \
    > "$OUT/verilate.log" 2>&1 || { tail -40 "$OUT/verilate.log"; echo "Verilator build failed, see $OUT/verilate.log" >&2; exit 1; }
  echo "Built in $((SECONDS - T0)) s"
fi

LOG=$OUT/$(basename "${PROG%.verilog}").log
cd "$OUT"
T0=$SECONDS
"$EXE" +ITCM="$PROG" +DTCM="$DTCM" \
    +MAX_CYCLES="${MAX_CYCLES:-50000000}" +HEARTBEAT="${HEARTBEAT:-1000000}" \
    2>&1 | tee "$LOG"
echo "Simulation took $((SECONDS - T0)) s (wall clock)" | tee -a "$LOG"
echo "Log saved to $LOG"
