# YOLOv3-tiny INT8 on the E203 RISC-V core (16 MiB DTCM)

This folder runs the bare-metal INT8 engine from `software/c_inference` on the Hummingbird
E203 RTL in simulation. The E203's DTCM is enlarged to **16 MiB (2^24 bytes)** so the whole
model (weights, bias, input image and feature-map arena) fits in memory.

| | |
|---|---|
| **Status** | Full network bit-exact in the host build of the same program; on the E203 RTL a slice of layer 0 and a whole output channel of layer 0 are bit-exact; full-network time measured per layer: **~82.5 billion cycles** — see [Results](#7-results) |
| **Simulators** | Verilator (default, ~10 s smoke test), QuestaSim (~30 s), Icarus Verilog (~35 min): same testbench, same compute cycle counts — [comparison](#same-smoke-test-in-the-three-simulators) |
| **Base paper** | Its 52.84 ms (~5.3 M cycles) for the whole network cannot be a full 416×416 frame on the E203 — [why](#74-comparison-with-the-base-paper) |
| **Simulation only** | 16 MiB of on-chip RAM does not exist on the target FPGA, see [§9](#9-limitations-and-next-steps) |
| **Original sources** | Not modified. The E203 RTL, the SDK linker script and the C engine were **copied** into this repo and edited here |

---

## 1. What was done

| # | Step | Where |
|---|---|---|
| 1 | Copied the E203 RTL (`e203_hbirdv2` commit `9f3e34f`, `rtl/e203`) into the repo and set `E203_CFG_DTCM_ADDR_WIDTH` from **16 (64 KiB) to 24 (16 MiB)**. That is the only RTL change; every DTCM width in the core is derived from it | `hardware/e203_yolo/rtl/core/config.v` |
| 2 | Checked the ITCM: the program needs **~32 KB** of the stock **64 KiB** ITCM (full mode), so the ITCM was **not** changed | [§4](#4-itcm-does-it-need-to-grow) |
| 3 | Defined one memory map for the 16 MiB DTCM, used by the C code, the linker script, the image tool and the testbench | `memmap.h`, [§3](#3-memory-map) |
| 4 | Copied the C engine and ported it: same API, same integer math; only *where* buffers live changed, plus optional limits for a short simulation run | `engine/` ([§5](#5-what-changed-in-the-c-engine-copy)) |
| 5 | Wrote the E203 main program: checks the preloaded model, runs the network, times each layer with `mcycle`/`minstret`, checks every layer's CRC-32 against the Python INT8 golden dumps, decodes, prints detections, reports PASS/FAIL | `main.c` |
| 6 | Copied the SDK linker script: 512 KiB program RAM, 16 KiB stack, a `.noinit` section | `e203_yolo_ilm.ld` |
| 7 | Wrote a tool that packs input + bias + weights + an info header into a DTCM image, and generates the expected checksums | `tools/make_dtcm_image.py` |
| 8 | Wrote a new testbench for this SoC: preloads ITCM and DTCM, prints UART, heartbeat, mailbox PASS/FAIL, 64-bit cycle counter, timeout | `verification/e203_yolo_sim/tb_yolo.v`, `run.sh` |
| 9 | Added a host build of the same program for a fast full-network check on the PC | `make host` |
| 10 | Made the testbench run on **Verilator** (C++ clock driver) and **QuestaSim**, besides Icarus; Verilator is ~150× faster than Icarus | `sim_main.cpp`, `run_verilator.sh`, `run_questa.sh` |
| 11 | Added a **profile mode** that measures every layer on the RTL (conv slices scaled up) to estimate the full-network time, and validated it against a real 416-row run | `make sim MODE=profile`, [§7.3](#73-full-network-time) |
| 12 | Compared the measured cycles with the base paper's numbers | [§7.4](#74-comparison-with-the-base-paper) |

### New files

```
hardware/e203_yolo/
  rtl/                     copy of e203_hbirdv2/rtl/e203; only core/config.v changed (DTCM 16 MiB)
  LICENSE                  Apache-2.0, from e203_hbirdv2
software/e203_yolo/
  README.md                this file
  Makefile                 build (SDK), image, sim, host
  main.c                   the E203 program
  memmap.h                 the memory map (single source of truth)
  e203_yolo_ilm.ld         linker script (copy of the SDK ilm script, edited)
  engine/                  copy of software/c_inference (yolo_int8.c/.h, yolo_decode.c/.h), ported
  tools/make_dtcm_image.py DTCM image + expected checksums
verification/e203_yolo_sim/
  tb_yolo.v                testbench for the 16 MiB-DTCM E203 (Icarus, QuestaSim, Verilator)
  run.sh                   Icarus:    compile (iverilog), run (vvp), save the log
  run_questa.sh            QuestaSim: compile (vlog + vopt), run (vsim -c), save the log
  run_verilator.sh         Verilator: build the C++ model, run it, save the log
  sim_main.cpp             Verilator C++ driver: clocks and reset
```

Generated (git-ignored): `software/e203_yolo/build/` (`dtcm_model.hex/.bin`, `expected.h`,
`decode_tables.h`, host binary and logs), `e203_yolo.elf/.verilog/.dump/...`, `*.o`, and
`verification/e203_yolo_sim/build/` (compiled simulators, logs, waveform; `build/verilator/`,
`build/questa/` for those two).

---

## 2. How it fits together

```mermaid
flowchart LR
    M[("software/reference/results/python_int8_dog/<br/>model/ weights, bias, layers.h<br/>int8/ input + golden layer_XX.bin")]
    M --> T["tools/make_dtcm_image.py"]
    T --> H["build/dtcm_model.hex<br/>(DTCM image)"]
    T --> E["build/expected.h<br/>(golden CRC-32 per layer)"]
    C["main.c + engine/ + memmap.h"] --> G["riscv-nuclei-elf-gcc<br/>+ hbird-sdk + e203_yolo_ilm.ld"]
    E --> G
    G --> P["e203_yolo.verilog<br/>(ITCM image)"]
    P --> TB["tb_yolo.v<br/>E203, 16 MiB DTCM<br/>(Icarus Verilog)"]
    H --> TB
    TB --> L["log: per-layer CRC + cycles,<br/>detections, PASS/FAIL"]
```

The testbench writes the DTCM image straight into the DTCM RAM at time 0 (as a debugger or
DMA would load it on a board). The program never copies the model: it reads weights, bias and
the input image in place, and writes feature maps into the arena window.

---

## 3. Memory map

All addresses are in `memmap.h`. The linker script, `make_dtcm_image.py` (parses `memmap.h`)
and `tb_yolo.v` (mailbox address) use the same numbers.

| Region | Address | Size | Content | Written by |
|---|---|---|---|---|
| **ITCM** | `0x8000_0000` – `0x8000_FFFF` | 64 KiB | code + read-only data (~32 KB used) | testbench (`.verilog`) |
| **DTCM** | `0x9000_0000` – `0x90FF_FFFF` | **16 MiB** | | |
| program RAM | `0x9000_0000` | 512 KiB | `.data`, `.noinit` (decode buffers, 200 KB), `.bss`, heap, 16 KiB stack | linker / program |
| arena | `0x9008_0000` | 3.5 MiB | feature maps; planned peak 3,461,120 B | program |
| input | `0x9040_0000` | 512 KiB | INT8 image 3×416×416 = 519,168 B | testbench |
| bias | `0x9048_0000` | 64 KiB | INT32, 14,776 B | testbench |
| weights | `0x9049_0000` | 8.44 MiB | INT8 OIHW, 8,845,488 B | testbench |
| model info | `0x90D0_0000` | 256 B | magic `YOLO`, sizes, CRC-32 of each blob | testbench |
| free | `0x90D0_0100` | ~3 MiB | — | |
| mailbox | `0x90FF_FF00` | 32 B | status, layer, mismatches, cycles, instret, detections | program → testbench |

**Total used: ~13 MiB** of the 16 MiB.

Mailbox words (offset from `0x90FF_FF00`): `+0x00` status (`0xC0DE0001` PASS, `0xC0DE0002`
FAIL, 0 running), `+0x04` layers finished, `+0x08` mismatches, `+0x0C/+0x10` mcycle lo/hi,
`+0x14/+0x18` minstret lo/hi, `+0x1C` number of detections.

**Why these addresses work in the E203:** with `E203_CFG_DTCM_ADDR_WIDTH 24` the core decodes
a DTCM access when address bits `[31:24]` equal `0x90`, so `0x9000_0000`–`0x90FF_FFFF` is
DTCM and nothing else in the E203 map uses that range (peripherals are at `0x1xxx_xxxx`, CLINT
`0x0200_0000`, PLIC `0x0C00_0000`). The program checks the info header at `0x90D0_0000` first:
if the DTCM were still 64 KiB, that address would alias `0x9000_0000` and the check would fail.

---

## 4. ITCM: does it need to grow?

No. Measured with `riscv-nuclei-elf-size -A e203_yolo.elf`:

| Section | Full mode | Smoke mode |
|---|---|---|
| `.init` + `.text` | 14,486 B | 11,052 B |
| `.rodata` (decode tables, layer table, …) | 17,752 B | 3,148 B |
| `.data` (load image, also in ITCM) | 120 B | 112 B |
| **ITCM used** | **~32 KB of 64 KiB (49%)** | **~14 KB of 64 KiB (22%)** |

The weights are *not* in the ITCM (they are in the DTCM), so the code stays small. If the
program grows past 64 KiB later, set `E203_CFG_ITCM_ADDR_WIDTH` to 20 (1 MiB) in
`hardware/e203_yolo/rtl/core/config.v` **and** `LENGTH` of `ilm` in `e203_yolo_ilm.ld`;
`tb_yolo.v` follows the RTL size automatically.

---

## 5. What changed in the C engine copy

`engine/` is a copy of `software/c_inference/{src,include}`. The integer math is identical;
every change is marked `E203 PORT` in the code:

| File | Change | Why |
|---|---|---|
| `yolo_int8.h` | `YOLO_ARENA_BYTES` = `ARENA_SIZE` from `memmap.h`; new optional macros `YOLO_RUN_LAYERS`, `YOLO_LIMIT_OC`, `YOLO_LIMIT_ROWS` (0 = off) | arena size from the memory map; short simulation runs |
| `yolo_int8.c` | `s_input` and `s_arena` are fixed DTCM windows instead of static arrays | the testbench preloads the input in place; 4 MB of arrays are not zeroed at boot |
| `yolo_int8.c` | `conv_layer` can stop after `YOLO_LIMIT_OC` channels / `YOLO_LIMIT_ROWS` rows (output layout unchanged); `yolo_forward` can stop after `YOLO_RUN_LAYERS` layers | smoke test |
| `yolo_decode.c` | `s_ent`, `s_dead` (200 KB) in `.noinit` | startup does not spend ~100k cycles zeroing them; they are always written before read |
| `yolo_decode.h` | none | |

With the three limit macros at 0 (`MODE=full`) the engine does exactly what the host engine does.

---

## 6. Run it yourself

### 6.1 Requirements (already set up on this machine)

The same tools as `software/e203_baremetal` ([its README](../e203_baremetal/README.md)):
Nuclei RISC-V GCC 2020.08 in `~/Nuclei/gcc`, `hbird-sdk` in `~/hbird-sdk` (commit `0e0e908`),
Python 3 (standard library only), and at least one RTL simulator:

| Simulator | Version here | Needed for |
|---|---|---|
| Verilator | 4.038 (`/usr/bin/verilator`), plus `g++`/`make` | `SIM=verilator` (default) |
| QuestaSim | 2021.2 (`~/mgc/questasim`), license via `LM_LICENSE_FILE` in `~/.bashrc` | `SIM=questa` |
| Icarus Verilog | 11.0 | `SIM=icarus` |

The E203 RTL comes from this repo (`hardware/e203_yolo/rtl`), so `~/e203_hbirdv2` is **not**
needed here.

```bash
export PATH=~/Nuclei/gcc/bin:$PATH        # in ~/.bashrc already on this machine
```

### 6.2 Fast check on the PC (full network, a few seconds)

```bash
cd ~/riscv-yolo-accelerator/software/e203_yolo
make host MODE=full
```

Expected: 22 layer lines with `OK`, 6 detections, `RESULT: PASS`. This runs the *same*
`main.c` and engine (the 16 MiB DTCM is a static array on the PC) and proves the port and the
DTCM image are right before spending time in RTL simulation.

### 6.3 Smoke test on the E203 RTL (seconds)

```bash
cd ~/riscv-yolo-accelerator/software/e203_yolo
make sim MODE=smoke
```

This builds the program, builds the DTCM image, builds the 16 MiB-DTCM E203 + `tb_yolo.v` with
Verilator (first time only, ~1 minute), and runs layer 0 for 1 output channel × 2 rows
(~1.3M cycles) in **~10–13 seconds**. The same run with the other simulators:

```bash
make sim MODE=smoke SIM=questa     # ~30 s
make sim MODE=smoke SIM=icarus     # ~35 min (10 min of it loading the 9 MB DTCM image)
```

Expected end of the log:

```
layer  0 conv       832 B  crc 4a2b5abb  OK    cycles ...
RESULT: PASS
...
  E203 YOLO RUN: PASS
```

The log is saved to `~/riscv-yolo-accelerator/verification/e203_yolo_sim/build/verilator/e203_yolo.log`
(`build/questa/` for QuestaSim, `build/` for Icarus).

A bigger slice: `make sim MODE=smoke SMOKE_OC=2 SMOKE_ROWS=4` (cost grows linearly). A whole
output channel of layer 0: `make sim MODE=smoke SMOKE_ROWS=416 MAX_CYCLES=200000000` (~14 min
in Verilator).

### 6.4 Step by step (what `make sim` does)

```bash
cd ~/riscv-yolo-accelerator/software/e203_yolo
# 1. decode tables (sigmoid/exp lookup) from the model
python3 ../c_inference/tools/gen_decode_tables.py \
    ../reference/results/python_int8_dog/model/layers.json build/decode_tables.h
# 2. DTCM image + golden checksums
python3 tools/make_dtcm_image.py --model ../reference/results/python_int8_dog/model \
    --int8 ../reference/results/python_int8_dog/int8 --out build --smoke-oc 1 --smoke-rows 2
# 3. program -> e203_yolo.elf / .verilog / .dump  (MODE=smoke adds the YOLO_LIMIT_* flags)
make dasm MODE=smoke
# 4. simulate (pick one; same arguments)
../../verification/e203_yolo_sim/run_verilator.sh e203_yolo.verilog build/dtcm_model.hex
../../verification/e203_yolo_sim/run_questa.sh    e203_yolo.verilog build/dtcm_model.hex
../../verification/e203_yolo_sim/run.sh           e203_yolo.verilog build/dtcm_model.hex   # Icarus
```

### 6.5 Options

| Variable | Default | Meaning |
|---|---|---|
| `MODE` | `smoke` | `smoke` = slice of layer 0, checked bit-exact; `profile` = every layer, conv slices scaled up, prints the full-network estimate; `full` = whole network + decode |
| `SIM` | `verilator` | `verilator`, `questa` or `icarus` |
| `SMOKE_OC`, `SMOKE_ROWS` | 1, 2 | smoke slice size |
| `PROF_OC`, `PROF_ROWS` | 1, 4 | profile: conv slice per layer |
| `RUN` | `python_int8_dog` | folder under `software/reference/results/` with `model/` and `int8/` |
| `MAX_CYCLES` | 50,000,000 | testbench timeout |
| `HEARTBEAT` | 1,000,000 | progress line every N cycles (0 = off) |
| `DUMPWAVE` | 0 | 1 = write `verification/e203_yolo_sim/build/tb_yolo.vcd` (Icarus/QuestaSim only) |

Examples:

```bash
make sim MODE=smoke HEARTBEAT=200000
make sim MODE=smoke SIM=icarus DUMPWAVE=1   # waveform; slower, large file
make distclean                        # remove all build outputs
```

`make clean` only removes the SDK objects; `make distclean` removes everything generated.
Changing `MODE`, `SMOKE_*` or `PROF_*` rebuilds the program automatically.

### 6.6 Estimate the full network (profile mode, ~5 min in Verilator)

```bash
make sim MODE=profile MAX_CYCLES=2000000000 HEARTBEAT=0
```

Prints, for every layer, the measured cycles and the cycles scaled to the whole layer, then
`estimated full-network forward cycles`. Results: [§7.3](#73-full-network-time).

Conv, maxpool and upsample layers all run a slice (`PROF_OC` channels × `PROF_ROWS` rows) that is
scaled up; route runs in full. Before maxpool was sliced too, the run took ~45 min, ~88% of it in
the maxpool layers (0.4% of the network time). The estimate barely changes (81.14 G vs 81.2 G).
For exact per-layer numbers checked bit-exact, see `software/e203_baseline/`.

### 6.7 Full network on the RTL

```bash
make sim MODE=full MAX_CYCLES=100000000000 HEARTBEAT=1000000000
```

It works, but read [§7.3](#73-full-network-time) first: ~1 week even in Verilator.

---

## 7. Results

### 7.1 Host build, full network

`make host MODE=full`: all 22 golden layers `OK` (CRC-32 equal to the Python INT8 dumps;
layers 16 and 23 are YOLO layers with no output of their own), and the detections are
identical to `software/c_inference` (`make test`):

```
16 0.808594 0.328380 0.632515 0.324519 0.521635      dog
7  0.703186 0.756891 0.220425 0.146641 0.108582      truck
2  0.627670 0.752099 0.221600 0.250014 0.153514      car
7  0.627670 0.752099 0.221600 0.250014 0.153514      truck
2  0.396072 0.756891 0.220425 0.146641 0.108582      car
1  0.372238 0.509418 0.555592 0.416691 0.406250      bicycle
RESULT: PASS
```

### 7.2 E203 RTL, smoke test

`make sim MODE=smoke` (layer 0, 1 output channel × 2 rows = 832 outputs, 22,464 MACs):

```
[tb] E203 + 16 MiB DTCM (0x90000000..0x90ffffff), 64 KiB ITCM
[tb] ITCM[0] = 3040507330047073, DTCM model info @0x90D00000 = 4f4c4f59 (expect 4f4c4f59 'YOLO')
YOLOv3-tiny INT8 on E203  (SMOKE mode)
DTCM 16 MiB: arena 90080000  input 90400000  bias 90480000  weights 90490000  mailbox 90ffff00
model: weights 8845488 B, bias 14776 B, input 519168 B
arena peak 3461120 B of 3670016 B
layer  0 conv       832 B  crc 4a2b5abb  OK    cycles 509171  instr 186338
RESULT: PASS
  E203 YOLO RUN: PASS
  measured cycles (mcycle): 711951
  measured instr (minstret): 261471
  testbench cycles total  : 1337753
```

| | Value |
|---|---|
| Result | **PASS**, slice bit-exact with the Python INT8 golden `layer_00.bin` (CRC-32 `4a2b5abb`) |
| 16 MiB DTCM | works: the info header at `0x90D0_0000` (above 64 KiB, would alias without the change) and the mailbox at `0x90FF_FF00` are read/written correctly |
| Convolution | 509,171 cycles, 186,338 instructions for 22,464 MACs → **~22.7 cycles and ~8.3 instructions per MAC** |
| Measured part (init check + plan + layer + printing) | 711,951 cycles |
| Whole simulation | 1,337,753 cycles (boot, SDK init, UART printing) |
| Wall clock (Icarus) | compile 4 s, simulation 2,015 s (33.6 min), 743 MB RAM |

(These numbers are from the first build. Later builds of `main.c` shift the code layout and
give 509,918 cycles for the same slice; all simulators agree on each build.)

#### Same smoke test in the three simulators

| | Icarus Verilog 11.0 | QuestaSim 2021.2 | **Verilator 4.038** |
|---|---|---|---|
| Build | 4 s | 8 s (`vlog` + `vopt`) | ~50 s (C++ compile, first time) |
| Loading the 9 MB DTCM image | ~10 min | 4 s | ~1 s |
| Speed | ~1,000 cycles/s | ~46,000 cycles/s | **~110,000–150,000 cycles/s** |
| Smoke test, wall clock | 33.6 min | 28–33 s | **10–13 s** |
| Layer 0 slice | 509,171 cycles | 509,918 * | 509,171 / 509,918 * |

\* same program build → identical compute cycles in every simulator. The *total* run length can
differ by a few thousand cycles: at boot the SDK measures the CPU clock against the
low-frequency clock (16.43–16.57 MHz in the logs) and sets the UART baud divisor from it, so
`printf` time depends slightly on the clock phase each simulator uses.

Verilator is built with the E203's own `FPGA_SOURCE` setting: it turns the latch-based clock
gates (`e203_clkgate.v`) into wires, which Verilator 4.x needs (with the latch gates the CPU
never starts). The identical cycle counts above show it does not change the timing.

#### A whole output channel of layer 0 (Verilator)

`make sim MODE=smoke SMOKE_ROWS=416`: 416 rows × 416 columns = 173,056 outputs,
**bit-exact** (CRC-32 `d6d6a907`), 130,428,380 cycles, 45,686,857 instructions, 854 s.

Like the other E203 programs, the start of the `printf` text can also appear at the top of the
log, before the testbench lines; that is a simulator output-buffering artifact, not a second run.

Measured on the E203 RTL (Verilator) with `make sim MODE=profile`: every layer runs; each
conv layer computes 1 output channel × 4 rows and is scaled up to the whole layer (conv cost is
the same for every channel and every row, and the padded border rows are counted exactly);
maxpool, upsample and route ran in full in this measurement (they are sliced too now, §6.6).

| Layer | Type | MACs | Cycles (full layer) | Cycles/MAC | Share |
|---|---|---:|---:|---:|---:|
| 0 | conv 3×3, 3→16, 416² | 74.8 M | 2.05 G | 27.5 | 2.5% |
| 1 | maxpool | — | 0.16 G | — | 0.2% |
| 2 | conv 3×3, 16→32, 208² | 199.4 M | 5.29 G | 26.5 | 6.5% |
| 3 | maxpool | — | 0.08 G | — | 0.1% |
| 4 | conv 3×3, 32→64, 104² | 199.4 M | 5.32 G | 26.7 | 6.6% |
| 5 | maxpool | — | 0.04 G | — | |
| 6 | conv 3×3, 64→128, 52² | 199.4 M | 5.43 G | 27.2 | 6.7% |
| 7 | maxpool | — | 0.02 G | — | |
| 8 | conv 3×3, 128→256, 26² | 199.4 M | 5.65 G | 28.4 | 7.0% |
| 9 | maxpool | — | 0.01 G | — | |
| 10 | conv 3×3, 256→512, 13² | 199.4 M | 6.07 G | 30.4 | 7.5% |
| 11 | maxpool (stride 1) | — | 0.02 G | — | |
| 12 | conv 3×3, 512→1024, 13² | 797.4 M | **24.27 G** | 30.4 | **29.9%** |
| 13 | conv 1×1, 1024→256 | 44.3 M | 1.50 G | 33.8 | 1.8% |
| 14 | conv 3×3, 256→512 | 199.4 M | 6.07 G | 30.4 | 7.5% |
| 15 | conv 1×1, 512→255 | 22.1 M | 0.75 G | 33.8 | 0.9% |
| 17–20 | route, conv 1×1 (layer 18), upsample | 5.5 M | 0.19 G | 33.9 | 0.2% |
| 21 | conv 3×3, 384→256, 26² | 598.1 M | **16.94 G** | 28.3 | **20.9%** |
| 22 | conv 1×1, 256→255 | 44.1 M | 1.32 G | 29.9 | 1.6% |
| **Total** | | **2.78 G** | **81.2 G** | **29.1** | |

**Check of the method:** the profile predicts 128,301,413 cycles for one output channel of
layer 0; the real 416-row run ([§7.2](#72-e203-rtl-smoke-test)) took **130,428,380** — the
profile is **1.6% low**. Corrected, the full network is **~82.5 billion cycles**
(decode + NMS not included; it is small next to the convolutions).

Observations: convolution is **99.6%** of the time; layers 12 and 21 alone are **51%**. Cost per
MAC rises from ~27 to ~34 cycles on the 13×13 layers, because the inner loop runs over only 13
columns and its fixed overhead weighs more. Maxpool is cheap overall but surprisingly slow per
output (~230 cycles), because of its generic bounds checks.

| Where | Speed | One image (~82.5 G cycles) |
|---|---|---|
| E203 on the FPGA at ~16.5 MHz | 16.5 M cycles/s | **~83 minutes** |
| Verilator | ~145,000 cycles/s | **~6.6 days** |
| QuestaSim | ~46,000 cycles/s | ~21 days |
| Icarus Verilog | ~1,000 cycles/s | ~2.7 years |

So: the RTL checks are slices (bit-exact), the full network is checked with the host build of
the same program, and the profile gives the full-network time. ~82.5 G cycles is also the
software baseline the NICE accelerator has to beat; layers 12 and 21 are where it pays most.

### 7.4 Comparison with the base paper

The base paper (*RISC-V-based YOLOv3-tiny acceleration with runtime-reconfigurable systolic
arrays and custom instructions*, PDF in `docs/`) reports, at 100 MHz on the same E203 core and
for a 416×416×3 input:

| Paper | Software only (plain E203) | With their accelerator |
|---|---|---|
| Whole YOLOv3-tiny (Table 8) | 52.84 ms = **~5.28 M cycles** | 22.55 ms = ~2.26 M cycles (2.34×) |
| Convolution (Table 9) | **3,325,059 cycles** (33.25 ms) | 680,257 cycles (4.89×) |
| Sorting / IoU (Table 10) | 4,502 / 2,306 cycles | 1,776 / 1,258 cycles |

| | Paper, software only | **This work, measured on the E203 RTL** |
|---|---|---|
| Whole network | ~5.28 M cycles | **~82.5 G cycles** (~15,600× more) |
| At 100 MHz | 52.84 ms | **~825 s ≈ 13.8 min** |

**Why the numbers differ.** The paper's figure cannot be the full 416×416 network on this core:

- One frame needs **2.78 G multiply-accumulates** (fixed by the network; it matches the usual
  ~5.6 GFLOPs of YOLOv3-tiny).
- The E203 issues at most one instruction per cycle, has no SIMD, and its shared iterative
  multiplier takes many cycles per `mul`. Even one MAC per cycle would need ≥ 2.78 G cycles;
  5.28 M cycles would mean ~527 MACs per cycle.
- The accelerated figure has the same problem: 15×7 = 105 PEs need ≥ 26.5 M cycles for 2.78 G
  MACs at 100% utilization; the paper reports 2.26 M.
- Our 27–34 cycles per MAC is what this core does with straightforward C (one multiply plus
  loads, add and loop control per MAC). Better software might gain 1.5–2×, not 15,000×.

**Likely explanations** (the paper does not give the size of its benchmarks, so these are
inferences):

1. **A small test instead of the full network.** The only concrete example in the paper is a
   32×32 input with a 3×3 kernel. At ~27 cycles per MAC, 3.3 M cycles is ~120,000 MACs, the size
   of one small convolution, not of YOLOv3-tiny.
2. **32-bit cycle-counter overflow.** `mcycle` is 64 bits (`mcycle` + `mcycleh`). Reading only
   the low 32 bits wraps every 2^32 cycles (43 s at 100 MHz) and leaves a meaningless remainder.
   This project reads all 64 bits (`__get_rv_cycle()`).
3. Parts left out (batch-norm, route, upsample run in software in the paper) are far too small
   to explain the gap.

**Use for this project:** take the paper's **ratios** (4.89× convolution, 2.34× end to end) as
targets, not its absolute times or 44 FPS. With a 4.89× faster convolution the full network
would still be ~17 G cycles (~2.8 min per frame at 100 MHz). A next check: run our engine on the
paper's 32×32, 3×3 example on the RTL and see whether it lands near 3.3 M cycles.

---

## 8. Testbench (`tb_yolo.v`)

| Feature | Detail |
|---|---|
| SoC | stock `e203_soc_top`, wired as in the stock `tb_top.v` (boot ROM → ITCM `0x8000_0000`) |
| ITCM load | `+ITCM=<prog>.verilog` (objcopy, rebased to `@00000000`), packed into the 64-bit ITCM words |
| DTCM load | `+DTCM=<dtcm_model.hex>` read with `$readmemh` straight into the DTCM RAM (32-bit words, `@<word index>`) |
| Output | UART0 bytes printed (the program's `printf`) |
| End | mailbox status PASS/FAIL → summary (layers, mismatches, detections, mcycle, minstret, cycles) and `$finish`; or `TIMEOUT` after `+MAX_CYCLES` |
| Progress | `[tb] cycle N  pc XXXXXXXX  layer L` every `+HEARTBEAT` cycles |
| Counters | 64-bit (the stock testbench is 32-bit with a 10M-cycle timeout) |
| Waveform | `+DUMPWAVE=1` → `tb_yolo.vcd` (LXT2) |
| No `timescale` | on purpose: the E203 flip-flops use `<= #1` with the default time unit, like the stock testbench |
| Simulators | one file for Icarus, QuestaSim and Verilator; under `` `VERILATOR `` the clock and reset are ports driven by `sim_main.cpp` (Verilator 4.x cannot run `#` delays) with the same timing: clk period 4, lfextclk period 66, reset low for 120 time units |

Each run script rebuilds its simulator when anything in `hardware/e203_yolo/rtl`, `tb_yolo.v`
or the script itself changes, and saves the output to
`verification/e203_yolo_sim/build/[verilator/|questa/]<program>.log`.

---

## 9. Limitations and next steps

- **16 MiB DTCM is simulation only.** The Artix-7 XC7A200T has 365 × 36 Kb block RAMs ≈
  **1.6 MB** on chip. On the board, the weights (8.4 MiB) and the arena (3.3 MiB) must live in
  the external DDR (or be streamed), reached through the E203 system bus, with only the working
  set in TCM/BRAM. The memory map here keeps every big buffer behind a single base address
  (`memmap.h`), so moving them is a change of addresses, not of code.
- **Full network on the RTL is still long**: ~6.6 days in Verilator, ~83 minutes on the FPGA
  ([§7.3](#73-full-network-time)). Whole single layers are practical in Verilator (layer 0 ≈ 4 h).
- Verilator runs the E203 with `FPGA_SOURCE` (clock gates as wires); Icarus/QuestaSim run the
  stock simulation setting. Compute cycle counts match.
- The checksum of a whole layer (CRC-32) and the model CRC check add work (~80M cycles for the
  model, ~10 cycles per byte for layer outputs), which is small next to the convolution but is
  not part of the "forward compute cycles" number (each layer's time is measured before its
  check).
- Detections print fixed-point values with 6 decimals using integers (round half up), which
  matches `%.6f` on the host except for exact ties.
- Same E203 settings as `conv2d_sim` (SDK `SOC=hbirdv2 BOARD=ddr200t DOWNLOAD=ilm SIMU=rtl`,
  `-O2`, rv32imac).
