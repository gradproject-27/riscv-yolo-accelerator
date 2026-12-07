# RISC-V-Based YOLOv3-Tiny Hardware Acceleration on FPGA

Object detection (YOLOv3-tiny, INT8) running on the open-source **Hummingbird E203 RISC-V**
core, with the convolution layers offloaded to a custom **systolic-array accelerator** attached
through the E203's **NICE** custom-instruction interface, targeting a Xilinx **Artix-7
XC7A200T** FPGA.

**Graduation project, Electronics and Electrical Communications Engineering, Faculty of
Engineering, Cairo University, Class of 2027 (EECE27).**

**Progress summary (slides, PDF):** [docs/RISC-V YOLOv3-Tiny Progress Summary.pdf](docs/RISC-V%20YOLOv3-Tiny%20Progress%20Summary.pdf)

| | |
|---|---|
| **Team** | Mohamed Karam, Mohamed Amr, Youssef Sameh, Ahmed Bahaa, Abdelrahman Mohy, Ahmed Abdelmonem |
| **Supervisor** | Dr. Omar Nasr |
| **Mentors** | Eng. Dina Saad, Eng. Mahmoud Samy |
| **Base paper** | *RISC-V-based YOLOv3-tiny acceleration with runtime-reconfigurable systolic arrays and custom instructions* ([docs/](docs/)) |

---

## Table of contents

1. [Why this project](#1-why-this-project)
2. [System architecture](#2-system-architecture)
3. [Project stages and status](#3-project-stages-and-status)
4. [Verification chain](#4-verification-chain)
5. [Results so far](#5-results-so-far)
6. [Repository layout](#6-repository-layout)
7. [Getting started](#7-getting-started)
8. [Running the host INT8 pipeline](#8-running-the-host-int8-pipeline)
9. [Running code on the E203 RISC-V core](#9-running-code-on-the-e203-risc-v-core)
10. [Key design decisions](#10-key-design-decisions)
11. [Tools and tested versions](#11-tools-and-tested-versions)
12. [Documentation index](#12-documentation-index)
13. [Known limitations and files not in the repo](#13-known-limitations-and-files-not-in-the-repo)
14. [Roadmap](#14-roadmap)
15. [Working with this repository (git)](#15-working-with-this-repository-git)
16. [References](#16-references)

---

## 1. Why this project

Running YOLOv3-tiny in pure software on a small embedded RISC-V core is too slow for real-time
use. Measurements from the base paper on a plain E203:

| Metric | Software only (E203) | With the paper's accelerator |
|---|---|---|
| Time per frame | 52.84 ms (18.9 FPS) | 22.55 ms (44.4 FPS), **2.34×** end-to-end |
| Convolution | ~63% of the frame time | **4.89×** faster (3.33M → 0.68M cycles) |
| Sorting / IoU (post-processing) | — | 2.54× / 1.83× faster cycles |

Convolution latency by architecture (paper, Table 9): E203 software 33.25 ms, adder tree
11.24 ms, systolic array 9.41 ms, Eyeriss 9.14 ms, **paper's design 6.80 ms**.

**Goal:** reproduce this kind of speed-up on our own design: keep control flow on the RISC-V
CPU and move the heavy multiply-accumulate work into hardware.

---

## 2. System architecture

```mermaid
flowchart LR
    subgraph SoC["E203 SoC (Artix-7 XC7A200T)"]
        CPU["Hummingbird E203<br/>RV32IMAC, 2-stage pipeline"]
        ITCM["ITCM<br/>instructions"]
        DTCM["DTCM<br/>data"]
        NICE["NICE interface<br/>custom instructions"]
        ACC["Convolution accelerator<br/>systolic array + buffers"]
        PER["UART / GPIO / timers"]
        CPU --- ITCM
        CPU --- DTCM
        CPU -- custom instr. --> NICE --> ACC
        CPU --- PER
    end
    W[("INT8 weights<br/>+ layer table")] --> SoC
    IMG[("INT8 input image")] --> SoC
    SoC --> DET["Detections<br/>class, prob, box"]
```

**Split of work:**

| E203 CPU (software) | Accelerator via NICE (hardware) |
|---|---|
| Control flow, layer sequencing | Convolution multiply-accumulate (systolic array) |
| Route and upsample layers | Data reuse in on-chip buffers |
| YOLO decode + NMS (integer only, lookup tables) | Optional: sorting / IoU units |
| Issues custom instructions over NICE | |

Batch-norm is folded into the convolution weights offline, so neither side computes it at run time.

---

## 3. Project stages and status

| # | Stage | Tools | Output | Status |
|---|---|---|---|---|
| 1 | **Reference inference** | Darknet (AlexeyAB), GCC, Python | Reference detections + feature maps | ✅ Done |
| 2 | **Golden vectors** | Darknet dumps, Python + NumPy, C | INT8 inputs, weights, biases, expected outputs per layer | ✅ Done |
| 3 | **Software baseline on the E203** | RISC-V GCC, Hummingbird SDK, Verilator / QuestaSim / Icarus | Inference time, cycles, detections on the E203 | ✅ Done: the full C INT8 engine runs on the E203 RTL (16 MiB DTCM), every layer bit-exact; one frame = **81.21 G cycles** ([§5.3](#53-full-yolov3-tiny-on-the-e203-software-baseline), [software/e203_yolo](software/e203_yolo/README.md), [software/e203_baseline](software/e203_baseline/README.md)) |
| 4 | **Accelerator architecture** | Paper, block diagrams, cycle models | RISC-V + convolution accelerator on the E203 NICE interface: buffers, custom instructions | ⬜ Next |
| 5 | **RTL design** | Verilog / SystemVerilog, Verilator / QuestaSim, cocotb (optional) | RTL of each accelerator module, each verified against the golden data | ⬜ Planned |
| 6 | **Integration and profiling evaluation** | Hummingbird SDK, the per-layer bit-exact tests, Python | Speed-up, latency, FPS and accuracy vs. the 81.21 G-cycle baseline; heaviest layers (12, 21) first | ⬜ Planned |
| 7 | **ASIC flow** | — | After the accelerator design is complete | ⬜ Planned |

---

## 4. Verification chain

Every step is checked against the step before it, so a mismatch is caught where it is introduced.

```mermaid
flowchart LR
    A["Darknet<br/>Float32, PC"] -->|"all 24 layers<br/>error ~1e-6"| B["Python ref<br/>Float32"]
    B -->|"calibrate +<br/>quantize"| C["Python ref<br/>INT8, frozen model"]
    C -->|"every layer<br/>bit-exact"| D["C INT8 engine<br/>host x86"]
    D -->|"same C files"| E["E203 core<br/>RTL sim / FPGA"]
    E -.->|"next"| F["E203 + NICE<br/>accelerator"]
```

1. **Python Float32 = Darknet:** all 24 layers match (relative error 1e-7 to 3e-6).
2. **C INT8 = Python INT8:** every layer is bit-exact.
3. **C decode + NMS = Python:** same detections, probability difference 0.0000.
4. **E203:** the same C INT8 engine runs on the E203 RTL. Every layer is bit-exact against the Python
   golden output (88 per-layer tests), and decode + NMS gives the same 6 detections.

---

## 5. Results so far

### 5.1 Host-side INT8 detection (C engine vs. Darknet Float32)

| Image | Darknet Float32 | Our C engine, INT8 | C vs. Python INT8 |
|---|---|---|---|
| `dog.jpg` | dog 0.81, bicycle 0.38, car 0.71, truck | dog 80.9%, bicycle 37.2%, car 39.6%, truck | ✅ `ALL LAYERS BIT-EXACT`, `PASS` (6/6 matched) |
| `eagle.jpg` | bird 0.76 | bird 77.7%, almost the same box | ✅ `ALL LAYERS BIT-EXACT`, `PASS` (1/1 matched) |
| `person.jpg` | person 0.98, dog 0.89, sheep 0.83 | person 97.7%, dog 94.8%, cow 38.2% (horse is a weak class for this model) | see [workflow doc §11](docs/yolov3_tiny_int8_workflow.md) |

<table>
<tr>
<td align="center"><b>Darknet Float32 (dog)</b><br/><img src="software/reference/results/darknet_float32_dog/predictions.jpg" width="360"/></td>
<td align="center"><b>Our C engine, INT8 (dog)</b><br/><img src="software/c_inference/results/visualizations/dog_int8.jpg" width="360"/></td>
</tr>
<tr>
<td align="center"><b>C engine, INT8 (eagle)</b><br/><img src="software/c_inference/results/visualizations/eagle_int8.jpg" width="360"/></td>
<td align="center"><b>C engine, INT8 (person)</b><br/><img src="software/c_inference/results/visualizations/person_int8.jpg" width="360"/></td>
</tr>
</table>

**C engine memory footprint:** INT8 weights 8.44 MiB (external), feature-map arena 3.30 MiB,
INT8 input image 0.50 MiB.

> Host timings are measured on the x86 PC and are **not** E203 performance numbers.

### 5.2 Running on the E203 RISC-V core (RTL simulation)

Programs compiled with the Nuclei RISC-V GCC + Hummingbird SDK and run on the E203 Verilog RTL
in Icarus Verilog. Full write-up: [docs/E203_SIMULATION_REPORT.md](docs/E203_SIMULATION_REPORT.md).

| Program | Result | Whole run | Measured section (`mcycle` / `minstret`) |
|---|---|---|---|
| `1 + 1` | ✅ `TEST_PASS` | 4,410 cycles, 23 instructions | — |
| 5×5 image * 3×3 kernel convolution | ✅ `PROGRAM PASS`, output `63 72 81 / 108 117 126 / 153 162 171` | 350,309 cycles | **Convolution: 2,306 cycles, 836 instructions** |

- 81 multiply-accumulates take 2,306 cycles, about **28 cycles per MAC** in software. The E203
  multiplier is multi-cycle, which is exactly the cost the accelerator is meant to remove.
- Printing the 3×3 result with `printf` takes 85,219 cycles, 37× more than the math. So
  whole-run cycle counts mostly measure startup and printing. **Use the section counters when
  comparing hardware against software.**

### 5.3 Full YOLOv3-tiny on the E203 (software baseline)

The C INT8 engine was ported to bare metal and runs on a copy of the E203 RTL whose data memory
(DTCM) was enlarged from 64 KiB to **16 MiB** (`hardware/e203_yolo`, one line in `config.v`); the
program (~32 KB) fits in the unchanged 64 KiB ITCM. Weights (8.4 MiB), biases, input image,
activation arena (3.5 MiB) and a result mailbox sit at fixed DTCM addresses
([software/e203_yolo/memmap.h](software/e203_yolo/memmap.h)).

| Measurement | Result |
|---|---|
| Correctness | Every layer bit-exact vs. Python INT8 (CRC-32 per layer); decode + NMS: same 6 detections on the E203 RTL (94,050 cycles) |
| Smoke test | One whole layer-0 output channel on the RTL: 130,428,380 cycles, bit-exact |
| Work per frame | 2.78 G multiply-accumulates (MACs), 24 layers |
| **Cycles per frame** | **81.21 G** (sum of exact per-layer RTL runs) ≈ **29 cycles per MAC** |
| Time per frame | 82 min at 16.5 MHz, 812 s at 100 MHz |
| Where the time goes | Convolution 99.5%; **layer 12 (24.26 G, 30%) and layer 21 (16.94 G, 21%) are half the frame**, then layers 10 and 14 (6.07 G each) and 8 (5.65 G) |
| Why so slow | E203 `mul` ≈ 17 cycles, `div` ≈ 33 cycles, single-issue core, index math in the inner loop |

**How the frame time was measured without simulating a whole frame.** A full frame would take
~6–8 days even in Verilator, so it was never run in one piece. Two quick methods were used
instead; both rely on the E203 having no cache (single-cycle TCM), so cycles grow exactly with
the work:

1. **Profiling** (`make sim MODE=profile`, ~5 min): every layer computes a small slice (conv:
   1 output channel × 4 rows; maxpool/upsample: a few channels and rows), its cycles are measured
   with `mcycle` and scaled up to the whole layer → **81.14 G cycles**.
2. **Exact per-layer measurement** ([software/e203_baseline](software/e203_baseline/README.md)):
   each layer runs alone on the RTL, fed with its golden input, for its first and last full output
   channel (× number of channels). **88 tests, all bit-exact** (first and last channel of all 13
   conv and 6 maxpool layers, padding, upsample, route, decode + NMS) → **81.21 G cycles**. The
   profiling estimate is within 0.1%.

The whole frame chained layer to layer is checked with the same C code on the PC
(`make host MODE=full`): every layer's CRC-32 equals the Python golden one, same 6 detections.

**Simulators** (same RTL, same testbench, identical cycle counts):

| Simulator | Speed | One full frame (81 G cycles) |
|---|---|---|
| Icarus Verilog 11 | ~1,000 cycles/s | ~2.6 years |
| QuestaSim 2021.2 | ~46,000 cycles/s | ~20 days |
| **Verilator 4.038** (used for all runs) | ~110,000–150,000 cycles/s | ~6–8 days |

**Base paper comparison.** The paper reports 52.84 ms per frame at 100 MHz (≈ 5.3 M cycles) for
the software-only E203. For 2.78 G MACs that is ~500 MACs per cycle, impossible in software on a
core that needs ~29 cycles per MAC, so the paper most likely measures a reduced workload. We use
its **ratios** as targets (4.89× on convolution, 2.34× end to end); 81.21 G cycles is the
baseline our accelerator is measured against.

---

## 6. Repository layout

```
riscv-yolo-accelerator/
├── README.md                          this file
├── docs/
│   ├── yolov3_tiny_int8_workflow.md   host workflow: Darknet → Python → C (step-by-step commands)
│   ├── E203_SIMULATION_REPORT.md      running C on the E203 RTL: steps, problems, fixes, results
│   ├── GP_Progress_RISCV_YOLOv3tiny.pdf   progress report (slides)
│   ├── RISC-V YOLOv3-Tiny Progress Summary.pdf   progress summary up to the E203 software baseline (slides)
│   └── RISC-V-based YOLOv3-tiny acceleration ... .pdf   base paper
├── software/
│   ├── reference/
│   │   ├── darknet/                   AlexeyAB Darknet source + DUMP_DIR hook in src/network.c
│   │   ├── python/yolov3_tiny_ref.py  golden reference: Float32 + INT8, calibration, export, compare
│   │   └── results/                   Darknet + Python dumps (dog, eagle, person) and the exported INT8 model
│   │       └── python_int8_dog/model/ weights_q.bin, bias_i32.bin, layers.json, layers.h
│   ├── c_inference/                   bare-metal C99 INT8 engine (no malloc, no libm, no OS)
│   │   ├── src/                       yolo_int8.c (forward pass), yolo_decode.c (LUT decode + NMS)
│   │   ├── include/                   public headers
│   │   ├── tests/                     host test harness, detection compare + visualization scripts
│   │   ├── tools/                     gen_decode_tables.py (sigmoid/exp lookup tables)
│   │   └── results/                   C detections and visualizations
│   ├── e203_baremetal/                programs for the E203 core (see its README)
│   │   ├── add/                       1 + 1 with a minimal startup file
│   │   └── conv2d_sim/                5×5 * 3×3 convolution with cycle counters (Hummingbird SDK)
│   ├── e203_yolo/                     the INT8 engine ported to the E203 with a 16 MiB DTCM (see its README)
│   ├── e203_baseline/                 exact per-layer cycle measurement on the RTL, 88 bit-exact tests (see its README)
│   └── datasets/coco2017/             200 COCO val2017 calibration images + selection script
├── verification/
│   ├── e203_sim/                      run.sh, tb_monitor.v, GTKWave view for the E203 RTL
│   └── e203_yolo_sim/                 tb_yolo.v + run scripts for Verilator, QuestaSim and Icarus (16 MiB-DTCM E203)
└── hardware/
    └── e203_yolo/rtl/                 copy of the E203 RTL with a 16 MiB DTCM (accelerator RTL to be added)
```

---

## 7. Getting started

### 7.1 Requirements

| Needed for | What |
|---|---|
| Everything | Ubuntu 22.04 (tested in a VM), `git`, `make`, `gcc` |
| Python reference + scripts | Python 3 with **NumPy** and **Pillow** (`pip install numpy pillow`) |
| Darknet reference | `yolov3-tiny.cfg`, `yolov3-tiny.weights`, `coco.names`, test images (see [§13](#13-known-limitations-and-files-not-in-the-repo)) |
| E203 programs | Nuclei RISC-V GCC 2020.08, `hbird-sdk`, `e203_hbirdv2`, Icarus Verilog, GTKWave; **Verilator** for the YOLO engine |

```bash
sudo apt install -y git build-essential python3-pip iverilog gtkwave verilator
pip install numpy pillow
```

### 7.2 Clone

```bash
cd ~
git clone https://github.com/gradproject-27/riscv-yolo-accelerator.git
cd riscv-yolo-accelerator
```

All commands below assume the repo is at `~/riscv-yolo-accelerator`.

---

## 8. Running the host INT8 pipeline

Full commands and expected outputs are in
**[docs/yolov3_tiny_int8_workflow.md](docs/yolov3_tiny_int8_workflow.md)**. In short:

```bash
# 1. Build the patched Darknet and dump every layer (Float32)
cd ~/riscv-yolo-accelerator/software/reference/darknet
make GPU=0 CUDNN=0 OPENCV=0
DUMP_DIR="$PWD/../results/darknet_float32_dog" ./darknet detector test \
    cfg/coco.data cfg/yolov3-tiny.cfg yolov3-tiny.weights data/dog.jpg -dont_show -thresh 0.25

# 2. Python: calibrate once, quantize, export the INT8 model
cd ../python
python3 yolov3_tiny_ref.py run --cfg ../darknet/cfg/yolov3-tiny.cfg \
    --weights ../darknet/yolov3-tiny.weights --image ../darknet/data/dog.jpg \
    --input-bin ../results/darknet_float32_dog/input.bin --names ../darknet/data/coco.names \
    --calib-dir ../../datasets/coco2017/calib_images --bits 8 --out ../results/python_int8_dog

# 3. C INT8 engine: run and check every layer is bit-exact against Python
cd ../../c_inference
make test MODEL=../reference/results/python_int8_dog/model \
          INPUT=../reference/results/python_int8_dog/int8/input.bin \
          REF=../reference/results/python_int8_dog/int8
# expected: ALL LAYERS BIT-EXACT
```

The exported INT8 model in `software/reference/results/python_int8_dog/model/` is already in the
repo, so step 3 can be run on its own. For a new image, run `yolov3_tiny_ref.py infer-int8`
with the **same** frozen model (do not recalibrate).

---

## 9. Running code on the E203 RISC-V core

Full write-up with every problem we hit and how it was solved:
**[docs/E203_SIMULATION_REPORT.md](docs/E203_SIMULATION_REPORT.md)**.

### 9.1 One-time setup

```bash
# Hummingbird SDK and E203 RTL, pinned to the tested commits
git clone https://github.com/riscv-mcu/hbird-sdk.git ~/hbird-sdk
git -C ~/hbird-sdk checkout 0e0e9083569721578c42f07a95b05a26c0760db6
git clone https://github.com/riscv-mcu/e203_hbirdv2.git ~/e203_hbirdv2
git -C ~/e203_hbirdv2 checkout 9f3e34f337f5d0a1236a285871ffa2032491617a
cd ~/e203_hbirdv2/vsim && make install          # run only once

# Nuclei RISC-V GCC 2020.08 (GCC 9.2) into ~/Nuclei/gcc
mkdir -p ~/Nuclei && cd ~/Nuclei
wget https://download.nucleisys.com/upload/files/toolchain/gcc/nuclei_riscv_newlibc_prebuilt_linux64_2020.08.tar.bz2
tar xjf nuclei_riscv_newlibc_prebuilt_linux64_2020.08.tar.bz2 && rm nuclei_riscv_newlibc_prebuilt_linux64_2020.08.tar.bz2
echo "NUCLEI_TOOL_ROOT=$HOME/Nuclei" > ~/hbird-sdk/setup_config.sh
```

> Use the **2020.08** toolchain. Newer Nuclei toolchains are named `riscv64-unknown-elf-` and
> need `_zicsr` in `-march`, which `hbird-sdk` does not handle.

### 9.2 Run the programs

```bash
# 1 + 1  (≈1 second)
cd ~/riscv-yolo-accelerator/software/e203_baremetal/add
make && make sim                      # → TEST_PASS

# 2D convolution  (≈3 minutes in Icarus Verilog)
cd ~/riscv-yolo-accelerator/software/e203_baremetal/conv2d_sim
export PATH=~/Nuclei/gcc/bin:$PATH
make dasm && make sim                 # → PROGRAM PASS, prints output and cycle counts
```

Every run also saves what it printed to `verification/e203_sim/build/<program>.log`
(`add.log`, `conv2d_sim.log`), overwritten by the next run of the same program. Read the last
result without re-running:

```bash
cat ~/riscv-yolo-accelerator/verification/e203_sim/build/conv2d_sim.log
```

### 9.3 Look at the waveform

```bash
cd ~/riscv-yolo-accelerator
DUMPWAVE=1 verification/e203_sim/run.sh software/e203_baremetal/conv2d_sim/conv2d_sim.verilog
gtkwave verification/e203_sim/build/tb_top.vcd verification/e203_sim/conv2d_sim.gtkw
```

The view shows clock/reset, the committed PC, register `x3`, DTCM writes (the `0xC0DE0001`
pass value at `0x90001000`) and the UART bytes of `printf`.

- Recording the waveform is slow: about **10 minutes** for `conv2d_sim` (vs. ~3 without
  `DUMPWAVE=1`), and `tb_top.vcd` is about **108 MB**. Leave `DUMPWAVE=1` off unless you need it.
- If the run worked, the log contains the line `iverlog used` (spelling from `tb_top.v`). The
  waveform already exists after that, so to look at it again just run the `gtkwave` line.
- `gtkwave` only **opens** the saved waveform; it does not run the program, so it does not print
  the `PROGRAM PASS` summary. That text comes from the simulation run and is kept in
  `build/conv2d_sim.log`.
- The file is named `.vcd` but is written in GTKWave's compressed LXT2 format; GTKWave opens it
  normally.
- `Gtk-Message: Failed to load module "canberra-gtk-module"` is a harmless GTK warning.

### 9.4 Memory map used by the E203 programs

| Region | Address | Size | Use |
|---|---|---|---|
| ITCM | `0x8000_0000` | 64 KB | program code (`.verilog` image is loaded here) |
| DTCM | `0x9000_0000` | 64 KB | data, stack |
| `SIM_RESULT` | `0x9000_1000` | 4 B | `0xC0DE0001` = pass, `0xC0DE0002` = fail |
| Section counters | `0x9000_1004` / `_1008` / `_100C` | 3 × 4 B | cycles / instructions / extra cycles reported by the program |
| UART0 | `0x1001_3000` | — | `printf` output |

The YOLO engine uses its own copy of the E203 with a **16 MiB DTCM** (`0x9000_0000`–`0x90FF_FFFF`);
its memory map is in [software/e203_yolo/memmap.h](software/e203_yolo/memmap.h).

### 9.5 Run the YOLOv3-tiny engine on the E203

```bash
export PATH=~/Nuclei/gcc/bin:$PATH
cd ~/riscv-yolo-accelerator/software/e203_yolo

make sim MODE=smoke                                     # slice of layer 0 on the RTL, bit-exact (seconds)
make sim MODE=profile MAX_CYCLES=2000000000 HEARTBEAT=0 # whole-frame estimate, every layer sliced (~5 min)
make host MODE=full                                     # whole frame on the PC: all layers bit-exact, 6 detections

cd ../e203_baseline
./run_case.sh conv_v0 12 0                              # exact: layer 12, one whole output channel on the RTL
./run_all.sh                                            # all 88 per-layer tests + summary table
```

`SIM=verilator` is the default; `SIM=questa` and `SIM=icarus` run the same testbench. Details:
[software/e203_yolo/README.md](software/e203_yolo/README.md) and
[software/e203_baseline/README.md](software/e203_baseline/README.md).

---

## 10. Key design decisions

- **We did not port Darknet to RISC-V.** The E203 has no OS, no MMU and no FPU. Darknet stays
  on the PC as the golden reference; a small purpose-built C engine runs on the E203.
- **Bare-metal C99 INT8 engine:** no `malloc`, no `libm`, no OS. A memory planner places all
  feature maps in one static arena (3.30 MiB peak).
- **INT8 with power-of-2 scales:** rescaling is a shift, not a multiply/divide. Calibrated once
  on 200 COCO val2017 images; the frozen model is reused for every image.
- **Batch-norm folded offline** into weights and INT32 biases.
- **Decode without floating point:** raw YOLO outputs are INT8, so `sigmoid` and `exp` only ever
  see 256 values and are replaced by lookup tables. Probabilities are Q16, boxes Q20, IoU in
  64-bit integers.
- **Bit-exact verification at every layer** between Python INT8 and C, so the hardware can later
  be checked against the same golden files.
- **Accelerator through NICE:** the E203's custom-instruction interface lets the CPU drive the
  systolic array directly with custom instructions, as in the base paper.

---

## 11. Tools and tested versions

| Tool | Version | Used for |
|---|---|---|
| Ubuntu | 22.04.5 LTS (VMware VM) | host |
| Darknet | AlexeyAB fork, CPU build, with `DUMP_DIR` hook | Float32 reference |
| Python | 3 + NumPy + Pillow | golden reference, quantization, scripts |
| GCC (host) | system `gcc`, `-std=c99` | C INT8 engine on x86 |
| Nuclei RISC-V GCC | 2020.08 (`riscv-nuclei-elf-gcc` 9.2.0) | E203 programs |
| hbird-sdk | commit `0e0e908` (2023-01-17) | E203 startup, drivers, `printf` |
| e203_hbirdv2 | commit `9f3e34f` (2025-08-06) | E203 core + SoC RTL, testbench |
| Icarus Verilog | 11.0 | RTL simulation |
| GTKWave | 3.3.104 | waveforms |
| Verilator | 4.038 | fast RTL simulation of the E203 YOLO port (~150× Icarus) |
| QuestaSim | 2021.2 | RTL simulation (~45× Icarus) |
| Vivado | — | FPGA synthesis (planned) |

---

## 12. Documentation index

| Document | What it covers |
|---|---|
| [docs/yolov3_tiny_int8_workflow.md](docs/yolov3_tiny_int8_workflow.md) | Step-by-step host workflow: build Darknet, dump layers, Python Float32/INT8, C engine, compare, visualize, troubleshooting |
| [docs/E203_SIMULATION_REPORT.md](docs/E203_SIMULATION_REPORT.md) | Running C on the E203 RTL: setup, the 13 problems hit and their fixes, results, cycle breakdown |
| [software/e203_baremetal/README.md](software/e203_baremetal/README.md) | The E203 programs, tested versions, how to build and run |
| [software/e203_yolo/README.md](software/e203_yolo/README.md) | YOLOv3-tiny INT8 engine ported to the E203 with a 16 MiB DTCM: memory map, testbench, how to run, results |
| [software/e203_baseline/README.md](software/e203_baseline/README.md) | Exact per-layer cycle measurement on the RTL (88 bit-exact tests): method, per-layer table, how to run |
| [verification/e203_sim/README.md](verification/e203_sim/README.md) | The simulation script and monitor, how a run ends |
| [docs/GP_Progress_RISCV_YOLOv3tiny.pdf](docs/GP_Progress_RISCV_YOLOv3tiny.pdf) | Progress report slides |
| [docs/RISC-V YOLOv3-Tiny Progress Summary.pdf](docs/RISC-V%20YOLOv3-Tiny%20Progress%20Summary.pdf) | Progress summary slides: stages 1–5, E203 software baseline (81.21 G cycles), next stages |
| docs/RISC-V-based YOLOv3-tiny acceleration … .pdf | Base paper |

---

## 13. Known limitations and files not in the repo

- **Darknet model files are not committed:** `cfg/`, `data/` (including `coco.names`, `coco.data`
  and test images) and `yolov3-tiny.weights` must be added to `software/reference/darknet/`
  from the [AlexeyAB Darknet](https://github.com/AlexeyAB/darknet) repository and the official
  `yolov3-tiny.weights` release before running stage 1.
- `software/reference/darknet_upstream/` (an unmodified upstream clone) is git-ignored.
- `software/c_inference/Makefile` defaults point to `ref_out_int8/`, which does not exist. Always
  pass `MODEL=`, `INPUT=` and `REF=` as shown in [§8](#8-running-the-host-int8-pipeline).
- `make test` overwrites `results/detections/detections_c.txt` on every run; copy it to an
  image-specific name if you want to keep it.
- A **whole frame has not been simulated in one RTL run** (~6–8 days even in Verilator). Its time
  comes from the exact per-layer runs (valid because the E203 has no cache); chaining all layers
  is checked with the same C code on the PC.
- The 16 MiB DTCM exists only in simulation (the real E203 SoC has 64 KiB); on hardware the
  weights and feature maps will need external memory or tiling.
- E203 simulation in Icarus Verilog is slow (~1,000 cycles/s); use Verilator for the YOLO engine.
- In the E203 simulation log the `printf` text appears twice; this is a logging artifact, not a
  second run (see the E203 report).
- `hardware/` holds only the E203 RTL copy with the 16 MiB DTCM; the accelerator RTL has not been
  started.

---

## 14. Roadmap

- [x] Darknet Float32 reference with per-layer dumps
- [x] Python Float32 reference matching Darknet (24/24 layers)
- [x] INT8 calibration, quantization and model export
- [x] Bare-metal C99 INT8 engine, bit-exact with Python on the host
- [x] E203 toolchain + RTL simulation flow; small C programs pass on the E203
- [x] Software convolution baseline on the E203 (cycle-accurate counters)
- [x] Run the full C INT8 engine on the E203 RTL with a 16 MiB DTCM, bit-exact (software/e203_yolo)
- [x] Move E203 simulation to Verilator for whole-layer runs (`SIM=verilator`); QuestaSim also supported
- [x] Profiling mode: whole-frame estimate in ~5 min (81.14 G cycles)
- [x] Exact per-layer software baseline: **81.21 G cycles per frame**, 88 bit-exact tests (software/e203_baseline)
- [ ] Accelerator architecture: RISC-V + convolution accelerator on the NICE interface (buffers, custom instructions)
- [ ] RTL of each accelerator module, verified with the golden data
- [ ] Integration and profiling evaluation: speed-up, latency, FPS, accuracy (layers 12 and 21 first)
- [ ] ASIC flow, after the accelerator design is complete

---

## 15. Working with this repository (git)

- `main` holds reviewed work. Do your work on your own branch and open a pull request into `main`.

```bash
git switch main && git pull                 # start from the latest main
git switch -c <your-branch>                 # create your branch (first time)
git add <files> && git commit -m "Describe the change"
git push -u origin <your-branch>            # first push; later just: git push
```

- Pushing over HTTPS asks for your GitHub username and a **personal access token** (classic,
  `repo` scope) as the password, not your GitHub password. Never paste a token anywhere except
  the terminal prompt.
- Build outputs (`*.elf`, `*.verilog`, `*.dump`, simulation `build/` folders, waveforms) are
  git-ignored; commit sources only.

---

## 16. References

- Base paper: *RISC-V-based YOLOv3-tiny acceleration with runtime-reconfigurable systolic arrays
  and custom instructions* (PDF in [docs/](docs/)).
- J. Redmon and A. Farhadi, *YOLOv3: An Incremental Improvement*, 2018.
- AlexeyAB Darknet: https://github.com/AlexeyAB/darknet
- Hummingbird E203 (v2) RISC-V core: https://github.com/riscv-mcu/e203_hbirdv2
- Hummingbird SDK: https://github.com/riscv-mcu/hbird-sdk
- Nuclei RISC-V toolchain: https://nucleisys.com/download.php
- COCO dataset (val2017 used for calibration): https://cocodataset.org
