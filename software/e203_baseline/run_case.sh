#!/usr/bin/env bash
# Build layerbench.c for one test and run it on the E203 RTL (Verilator, 16 MiB DTCM, tb_yolo.v).
# Usage: run_case.sh <test> <layer> [oc]
#   test: conv_v0 conv_v4 pad pool_v0 pool_v1 upsample route decode
# Appends one CSV line to build/results.csv:
#   test,layer,oc,status,mismatches,work,cycles,instret,sim_seconds
# Needs: riscv-nuclei-elf-gcc (Nuclei 2020.08) on PATH, python3, gcc; the Verilator model built by
#        verification/e203_yolo_sim/run_verilator.sh (run_all.sh does that first).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
RUN=${RUN:-$REPO/software/reference/results/python_int8_dog}
ENGINE=$REPO/software/e203_yolo/engine
EXE=$REPO/verification/e203_yolo_sim/build/verilator/obj_dir/Vtb_yolo
B=$HERE/build
TEST=$1 LAYER=$2 OC=${3:-0}
case $TEST in
  conv_v0) T=0;; conv_v4) T=1;; pad) T=2;; pool_v0) T=3;; pool_v1) T=4;; upsample) T=5;; route) T=6;; decode) T=7;;
  *) echo "unknown test $TEST" >&2; exit 2;;
esac
mkdir -p "$B"
NAME=${TEST}_l${LAYER}_c${OC}

# decode tables (shared by all builds) and the host decode reference
[ -f "$B/decode_tables.h" ] || python3 -I "$REPO/software/c_inference/tools/gen_decode_tables.py" \
    "$RUN/model/layers.json" "$B/decode_tables.h" > /dev/null
if [ "$TEST" = decode ] && [ ! -x "$B/decode_ref" ]; then
  gcc -O2 -std=c99 -DYOLO_HOST -I"$ENGINE" -I"$REPO/software/e203_yolo" -I"$RUN/model" -I"$B" \
      "$HERE/decode_ref.c" "$ENGINE/yolo_int8.c" "$ENGINE/yolo_decode.c" -o "$B/decode_ref"
fi

# DTCM image for this test
python3 -I "$HERE/gen_case.py" --run "$RUN" --memmap "$REPO/software/e203_yolo/memmap.h" \
    --test "$TEST" --layer "$LAYER" --oc "$OC" --decode-ref "$B/decode_ref" --out "$B/$NAME.hex"

# program (same compiler flags as the SDK build of the engine: -O2, rv32imac, medany)
riscv-nuclei-elf-gcc -march=rv32imac -mabi=ilp32 -mcmodel=medany -O2 -ffunction-sections -fdata-sections \
    -fno-common -nostdlib -nostartfiles -DTEST=$T -DLAYER="$LAYER" -DOC="$OC" \
    -I"$ENGINE" -I"$REPO/software/e203_yolo" -I"$RUN/model" -I"$B" \
    -T "$HERE/link.ld" "$HERE/start.S" "$HERE/layerbench.c" "$ENGINE/yolo_decode.c" -lgcc -o "$B/$NAME.elf"
riscv-nuclei-elf-objcopy -O verilog "$B/$NAME.elf" "$B/$NAME.verilog"
sed -i 's/@800/@000/g' "$B/$NAME.verilog"

# simulate
T0=$SECONDS
( cd "$B" && "$EXE" +ITCM="$B/$NAME.verilog" +DTCM="$B/$NAME.hex" +MAX_CYCLES="${MAX_CYCLES:-2000000000}" \
      +HEARTBEAT=0 > "$B/$NAME.log" 2>&1 ) || true
S=$((SECONDS - T0))
field() { awk -F': ' -v k="$1" 'index($0, k) {print $2; exit}' "$B/$NAME.log"; }
ST=$(grep -o "E203 YOLO RUN: [A-Z]*" "$B/$NAME.log" | awk '{print $4}'); ST=${ST:-TIMEOUT}
LINE="$TEST,$LAYER,$OC,$ST,$(field mismatches),$(field detections),$(field 'measured cycles'),$(field 'measured instr'),$S"
echo "$LINE" >> "$B/results.csv"
echo "$LINE"
