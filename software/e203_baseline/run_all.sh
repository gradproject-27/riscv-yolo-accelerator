#!/usr/bin/env bash
# Measure and check every YOLOv3-tiny layer on the E203 RTL (Verilator), then summarize.
# Each conv/maxpool layer: first and last output channel, all rows, plain (Karam's engine code)
# and optimized kernels; plus padding, upsample, route and decode + NMS.
# Usage: run_all.sh [jobs]   (default: number of cores - 2)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
RUN=${RUN:-$REPO/software/reference/results/python_int8_dog}
JOBS=${1:-$(( $(nproc) > 2 ? $(nproc) - 2 : 1 ))}
export PATH=$HOME/Nuclei/gcc/bin:$PATH

# 1. Verilator model (Karam's flow builds it on first use; a smoke run also checks it works)
if [ ! -x "$REPO/verification/e203_yolo_sim/build/verilator/obj_dir/Vtb_yolo" ]; then
  (cd "$REPO/software/e203_yolo" && make sim MODE=smoke HEARTBEAT=0 > /dev/null)
fi

# 2. test list from layers.json
mkdir -p "$HERE/build"
rm -f "$HERE/build/results.csv"
python3 -I - "$RUN/model/layers.json" > "$HERE/build/cases.txt" <<'EOF'
import json, sys
layers = json.load(open(sys.argv[1]))['layers']
cases = []
for L in layers:
    i, t = L['idx'], L['type']
    if t == 'convolutional':
        for oc in sorted({0, L['c_out'] - 1}):
            cases += [('conv_v0', i, oc), ('conv_v4', i, oc)]
        if L['pad']:
            cases.append(('pad', i, 0))
    elif t == 'maxpool':
        for c in sorted({0, L['c_in'] - 1}):
            cases += [('pool_v0', i, c), ('pool_v1', i, c)]
    elif t == 'upsample':
        cases.append(('upsample', i, 0))
    elif t == 'route' and len(L['srcs']) == 2:
        cases.append(('route', i, 0))
cases.append(('decode', 23, 0))
# longest first (plain conv on the big layers), so the parallel run ends sooner
cost = lambda c: (c[0] != 'conv_v0', c[0] != 'conv_v4', c[1])
for c in sorted(cases, key=cost):
    print(*c)
EOF
N=$(wc -l < "$HERE/build/cases.txt")
echo "Running $N tests with $JOBS parallel jobs ..."
T0=$SECONDS
xargs -P "$JOBS" -L 1 "$HERE/run_case.sh" < "$HERE/build/cases.txt" > "$HERE/build/run_all.log" 2>&1 || true
echo "Done in $(( (SECONDS - T0) / 60 )) min $(( (SECONDS - T0) % 60 )) s"

# 3. summary
python3 -I "$HERE/summarize.py" "$RUN/model/layers.json" "$HERE/build/results.csv" "$HERE/results/baseline_results.md"
