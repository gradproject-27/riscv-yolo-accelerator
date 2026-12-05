# YOLOv3-tiny software baseline on the E203 (measured on the RTL, bit-exact)

This folder gives the **software-only reference numbers** that the NICE accelerator will be
compared against: the cycles of every YOLOv3-tiny layer on the Hummingbird E203, **measured** on
the E203 RTL (Verilator) with real data, and every layer **checked bit-exact** against the
Python INT8 golden output on the RTL.

| | |
|---|---|
| **Result** | **All 88 tests PASS, bit-exact** (every conv/maxpool layer on its first and last channel, padding, upsample, route, decode + NMS) |
| **Plain C** (the engine in `software/e203_yolo`, unchanged) | **81.21 G cycles per frame**, 29.0 cycles per MAC: 82 min at 16.5 MHz, 812 s at 100 MHz |
| **Optimized C** (same results, faster kernels) | **16.69 G cycles per frame**, 6.0 cycles per MAC: 17 min at 16.5 MHz, 167 s at 100 MHz (4.86× faster) |
| **Full network on the PC** | `make host MODE=full` in `software/e203_yolo`: all 22 layers bit-exact, 6 detections, PASS |
| **Simulation time** | ~15 min wall clock for all 88 tests (14 in parallel on 16 cores) instead of ~5 days for one full-network RTL run |

---

## 1. Results

**ALL 88 TESTS PASS (bit-exact)**

| Layer | Type | MACs | Plain: cycles | Plain: cyc/MAC | Optimized: cycles | Optimized: cyc/MAC | Speed-up | Karam's estimate | Bit-exact on RTL |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | conv 3x3, 3->16, 416x416 | 74.8 M | 2.041 G | 27.3 | 0.456 G | 6.1 | 4.47x | 2.05 G | yes |
| 1 | maxpool 2x2/2, 208x208 | — | 0.1862 G | 269 /out | 0.0111 G | 16 /out | 16.8x | 0.16 G | yes |
| 2 | conv 3x3, 16->32, 208x208 | 199.4 M | 5.287 G | 26.5 | 1.119 G | 5.6 | 4.73x | 5.29 G | yes |
| 3 | maxpool 2x2/2, 104x104 | — | 0.0931 G | 269 /out | 0.0056 G | 16 /out | 16.8x | 0.08 G | yes |
| 4 | conv 3x3, 32->64, 104x104 | 199.4 M | 5.323 G | 26.7 | 1.103 G | 5.5 | 4.83x | 5.32 G | yes |
| 5 | maxpool 2x2/2, 52x52 | — | 0.0466 G | 269 /out | 0.0028 G | 16 /out | 16.7x | 0.04 G | yes |
| 6 | conv 3x3, 64->128, 52x52 | 199.4 M | 5.429 G | 27.2 | 1.087 G | 5.5 | 5.00x | 5.43 G | yes |
| 7 | maxpool 2x2/2, 26x26 | — | 0.0233 G | 269 /out | 0.0014 G | 16 /out | 16.5x | 0.02 G | yes |
| 8 | conv 3x3, 128->256, 26x26 | 199.4 M | 5.650 G | 28.3 | 1.202 G | 6.0 | 4.70x | 5.65 G | yes |
| 9 | maxpool 2x2/2, 13x13 | — | 0.0117 G | 270 /out | 0.0007 G | 17 /out | 15.6x | 0.01 G | yes |
| 10 | conv 3x3, 256->512, 13x13 | 199.4 M | 6.068 G | 30.4 | 1.206 G | 6.0 | 5.03x | 6.07 G | yes |
| 11 | maxpool 2x2/1, 13x13 | — | 0.0225 G | 260 /out | 0.0225 G | 260 /out | 1.0x | 0.02 G | yes |
| 12 | conv 3x3, 512->1024, 13x13 | 797.4 M | 24.264 G | 30.4 | 4.782 G | 6.0 | 5.07x | 24.27 G | yes |
| 13 | conv 1x1, 1024->256, 13x13 | 44.3 M | 1.498 G | 33.8 | 0.333 G | 7.5 | 4.50x | 1.50 G | yes |
| 14 | conv 3x3, 256->512, 13x13 | 199.4 M | 6.068 G | 30.4 | 1.206 G | 6.0 | 5.03x | 6.07 G | yes |
| 15 | conv 1x1, 512->255, 13x13 | 22.1 M | 0.746 G | 33.8 | 0.166 G | 7.5 | 4.50x | 0.75 G | yes |
| 16 | yolo | — | 0 (decoded after the last layer) | — | 0 | — | — | — | — |
| 17 | route | — | 0 (alias of layer 13) | — | 0 | — | — | — | — |
| 18 | conv 1x1, 256->128, 13x13 | 5.5 M | 0.188 G | 33.9 | 0.042 G | 7.5 | 4.51x | — | yes |
| 19 | upsample | — | 0.0109 G | — | 0.0109 G (same code) | — | 1.0x | — | yes |
| 20 | route (concat 19 + 8) | — | 0.0004 G | — | 0.0004 G (same code) | — | 1.0x | — | yes |
| 21 | conv 3x3, 384->256, 26x26 | 598.1 M | 16.937 G | 28.3 | 3.601 G | 6.0 | 4.70x | 16.94 G | yes |
| 22 | conv 1x1, 256->255, 26x26 | 44.1 M | 1.320 G | 29.9 | 0.338 G | 7.7 | 3.91x | 1.32 G | yes |
| 23 | yolo | — | 0 (decoded after the last layer) | — | 0 | — | — | — | — |
| — | decode + NMS (6 detections) | — | 94,050 cycles | — | same code | — | 1.0x | not measured | yes |

| | Plain C (Karam's engine) | Optimized C | Speed-up |
|---|---:|---:|---:|
| Forward pass (24 layers) | 81.21 G cycles | 16.69 G cycles | 4.86x |
| Decode + NMS | 0.0001 G cycles | 0.0001 G cycles | 1.0x |
| **Whole frame** | **81.21 G cycles** | **16.69 G cycles** | **4.86x** |
| Average per MAC (conv layers) | 29.0 cycles | 6.0 cycles | |
| At 16.5 MHz (current FPGA clock) | 82.0 min | 16.9 min | |
| At 100 MHz (paper clock) | 812.1 s | 166.9 s | |

The optimized column includes the cost of zero-padding each conv layer's input (measured by the
`pad` tests, e.g. 4.2 M cycles for layer 2) and the 2×2/stride-2 maxpool fast path. Layer 11
(stride 1) has no fast path and uses the plain code in both columns.

### Where the time goes (plain C)

- **Convolution is 99.5%** of the frame. Layers **12 (30%)** and **21 (21%)** are half of it.
- One MAC is 8 instructions in the plain kernel, one of which is `mul`, which takes **17 cycles**
  on the E203 (iterative radix-4 Booth, `e203_exu_alu_muldiv.v`); `div` takes 33 cycles.
- The 13×13 layers cost 30–34 cycles per MAC instead of 27, because the loop bounds are computed
  with two `div` and one `mul` per kernel tap, and the inner loop runs only 13 times.
- Maxpool costs ~269 cycles per output: its address computations use `mul` (8 per output).
- Decode + NMS is negligible (94 k cycles for 6 detections).

### What makes the optimized kernels faster (all bit-exact)

| Change | Effect |
|---|---|
| int8 × int8 **product lookup table** (65,536 int16 = 128 KiB) instead of `mul` | removes the 17-cycle multiply from every MAC |
| **4 outputs in registers** (output-stationary), accumulated over all C·K·K taps | removes the accumulator load/store from every MAC |
| **zero-padded input** (padding timed separately) | no bounds checks and no `div` in the loops |
| maxpool with **pointer increments** | no `mul` for addresses: 16 instead of 269 cycles per output |

They are software tricks for this CPU only; the NICE accelerator replaces them. The lookup table
needs 128 KiB of RAM (fine in FPGA BRAM).

---

## 2. Use for the accelerator

Compare the accelerated E203 with **both** columns:

| Software baseline | Cycles per frame | Accelerator must reach, for the paper's ratios |
|---|---:|---|
| Plain C (what the engine runs today) | 81.21 G | 4.89× on convolution: ~16.6 G for conv; 2.34× end to end: ~34.7 G |
| Optimized C (best plain software we have) | 16.69 G | anything below 16.7 G beats optimized software |

Note: a 4.89× convolution speed-up over plain C (the paper's ratio) lands at about the same time
as the optimized software (16.7 G). To be clearly better than good software, the accelerator has
to be faster than 6 cycles per MAC, i.e. do several MACs per cycle.

The base paper's absolute numbers (52.84 ms ≈ 5.28 M cycles for the whole network) cannot be a
full 416×416 frame on this core (it would need ~527 MACs per cycle); see
`software/e203_yolo/README.md` §7.4. Use only its ratios.

---

## 3. How it was measured

- **Same code as the engine.** `layerbench.c` `#include`s `../e203_yolo/engine/yolo_int8.c` and
  calls Karam's `conv_layer`, `maxpool_layer` and `upsample_layer` with the real `LAYERS[]` table
  (in ITCM, as in the engine). It is compiled with the same flags as the engine's full mode;
  `conv_layer`'s machine code was checked identical (objdump) to the full-mode `e203_yolo.elf`.
  (A build with the smoke-mode limits gives different code and ~3.5% fewer cycles: compiler
  scheduling matters at this level.)
- **Golden inputs.** `gen_case.py` loads the Python golden INT8 input of the layer (the output of
  the layer that feeds it), the real weights and bias of the tested channel, and the golden
  output into the DTCM image. So every layer is tested on exactly the data the engine would give
  it, without simulating the layers before it.
- **Whole channels.** Each conv/maxpool test computes one whole output channel (all rows, both
  padded borders). Layer cycles = channel cycles × number of channels. The first and last channel
  were both measured: for the plain conv they agree within 0.35% (layer 0) and within 0.01% for
  most layers, so the scaling is exact for practical purposes.
- **Timing.** `mcycle`/`minstret` (64-bit) around the kernel only. No SDK boot and no `printf`:
  results go to the `tb_yolo.v` mailbox.
- **Decode + NMS.** The golden raw outputs of layers 15 and 22 are loaded into the arena; the
  E203 runs `yolo_decode` and its 6 detections are compared with the same code run on the PC
  (`decode_ref.c`): identical.
- **Not simulated:** the full network in one RTL run (~5 days in Verilator). Layer timing on the
  E203 does not depend on the other layers (no caches, single-cycle TCM), so per-layer
  measurements add up to the full-network time. Chaining is checked on the PC (host build); the
  final end-to-end run belongs on the FPGA.
- **Compiler sensitivity of the small layers.** Maxpool, upsample and route are compiled in a
  different context here than inside `yolo_forward` (inlining), which changes their cost (e.g.
  upsample 10.9 M cycles here vs ~4 M in the engine's profile build). Together they are < 0.4% of
  the frame, so this does not affect the totals.

### Agreement with the profile-mode estimate

Karam's profile mode (1 channel × 4 rows per layer, scaled) estimated 81.2 G before his +1.6%
correction; after slicing maxpool too it gives 81.14 G. The exact measurement here is
**81.21 G**, so the profile estimate is accurate to ~0.1%. The +1.6% correction came from comparing
against a smoke-mode build of `conv_layer` (different machine code) and is not needed for the
full-mode engine.

---

## 4. Run it

Requirements: the same as `software/e203_yolo` (Nuclei GCC 2020.08 on `PATH`, Verilator 4.038,
Python 3, gcc). The Verilator model of the 16 MiB-DTCM E203 is built on first use.

```bash
cd ~/riscv-yolo-accelerator/software/e203_baseline
./run_all.sh            # all 88 tests in parallel (default: cores - 2), then the summary
cat results/baseline_results.md
```

One test:

```bash
./run_case.sh conv_v0 12 0      # plain conv, layer 12, output channel 0
./run_case.sh conv_v4 12 1023   # optimized conv, layer 12, last channel
./run_case.sh pool_v0 1 15      # plain maxpool, layer 1, channel 15
./run_case.sh decode 23         # decode + NMS
```

Tests: `conv_v0` (plain conv), `conv_v4` (optimized conv), `pad` (padding cost), `pool_v0`
(plain maxpool), `pool_v1` (fast maxpool), `upsample`, `route`, `decode`. Each prints a CSV line
`test,layer,channel,status,mismatches,work,cycles,instret,sim_seconds` and appends it to
`build/results.csv`; logs are in `build/<test>_l<layer>_c<channel>.log`.

| File | Purpose |
|---|---|
| `layerbench.c` | the E203 program: one test per build, Karam's kernels + optimized kernels |
| `gen_case.py` | DTCM image for one test (golden input, weights, bias, golden output, lookup table) |
| `decode_ref.c` | PC reference for the decode test |
| `start.S`, `link.ld` | minimal startup, code + tables in ITCM |
| `run_case.sh` | build + simulate one test |
| `run_all.sh` | all tests in parallel + summary |
| `summarize.py` | per-layer table and totals (`results/baseline_results.md`) |
| `results/baseline_results.md` | the table above, as generated |

Tested with the same versions as the rest of the repo: hbird-sdk `0e0e908`, E203 RTL copy in
`hardware/e203_yolo` (from e203_hbirdv2 `9f3e34f`, 16 MiB DTCM), Nuclei GCC 2020.08,
Verilator 4.038, Ubuntu 22.04.
