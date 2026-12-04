#!/usr/bin/env python3
"""Build the DTCM image and the expected checksums for the E203 YOLO run.

Inputs (from the frozen INT8 model exported by yolov3_tiny_ref.py):
  <model>/weights_q.bin   INT8 weights, OIHW, layer order
  <model>/bias_i32.bin    INT32 biases
  <int8>/input.bin        INT8 input image, CHW (3x416x416)
  <int8>/layer_XX.bin     golden INT8 output of every layer (for the checksums)

Outputs (in --out):
  dtcm_model.hex   $readmemh file of 32-bit DTCM words ("@<word index>" lines), loaded by
                   tb_yolo.v into the DTCM at time 0
  dtcm_model.bin   the same bytes, raw, starting at DTCM offset DTCM_IMAGE_OFF (host build)
  expected.h       CRC-32 of every golden layer output, and of the smoke-test slice

Every address comes from ../memmap.h, so the C code and the image always agree.
No third-party packages: Python 3 standard library only.
"""
import argparse
import os
import re
import struct
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
MEMMAP = os.path.join(HERE, "..", "memmap.h")


def read_memmap(path):
    """#define NAME 0x...u  ->  {NAME: int} (plain hex constants only)."""
    vals = {}
    with open(path) as f:
        for line in f:
            m = re.match(r"\s*#define\s+(\w+)\s+0x([0-9A-Fa-f]+)u\b", line)
            if m:
                vals[m.group(1)] = int(m.group(2), 16)
    return vals


def read_layers_h(path):
    """(type, c_out, h_out, w_out) per layer from the generated layers.h."""
    types = {}
    with open(path) as f:
        text = f.read()
    m = re.search(r"enum\s*\{\s*(L_CONV[^}]*)\}", text)
    for i, name in enumerate(n.strip() for n in m.group(1).split(",")):
        types[name] = i
    layers = []
    for m in re.finditer(r"\{(L_\w+),\s*ACT_\w+,\s*([^}]*)\},\s*/\*\s*(\d+)\s*\*/", text):
        nums = [int(x) for x in m.group(2).split(",")]
        # k, stride, pad, c_in, h_in, w_in, c_out, h_out, w_out, ...
        layers.append((m.group(1), nums[6], nums[7], nums[8]))
    return layers


def read(path):
    with open(path, "rb") as f:
        return f.read()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="folder with weights_q.bin, bias_i32.bin, layers.h")
    ap.add_argument("--int8", required=True, help="folder with input.bin and layer_XX.bin")
    ap.add_argument("--out", required=True, help="output folder (build/)")
    ap.add_argument("--smoke-oc", type=int, default=1, help="smoke test: layer-0 output channels")
    ap.add_argument("--smoke-rows", type=int, default=2, help="smoke test: layer-0 output rows")
    a = ap.parse_args()

    mm = read_memmap(MEMMAP)
    layers = read_layers_h(os.path.join(a.model, "layers.h"))
    weights = read(os.path.join(a.model, "weights_q.bin"))
    bias = read(os.path.join(a.model, "bias_i32.bin"))
    inp = read(os.path.join(a.int8, "input.bin"))

    blobs = [("input", inp, mm["INPUT_OFF"], mm["INPUT_SIZE"]),
             ("bias", bias, mm["BIAS_OFF"], mm["BIAS_SIZE"]),
             ("weights", weights, mm["WEIGHTS_OFF"], mm["WEIGHTS_SIZE"])]
    for name, data, off, size in blobs:
        if len(data) > size:
            sys.exit(f"ERROR: {name} is {len(data)} B but its DTCM window is {size} B (memmap.h)")
        print(f"  {name:8s} {len(data):9d} B  at DTCM 0x{0x90000000 + off:08X} (window {size} B)")

    info = struct.pack("<7I", 0x4F4C4F59, len(weights), len(bias), len(inp),
                       zlib.crc32(weights), zlib.crc32(bias), zlib.crc32(inp))
    info = info.ljust(mm["INFO_SIZE"], b"\0")

    img_off, img_end = mm["INPUT_OFF"], mm["INFO_OFF"] + mm["INFO_SIZE"]
    img = bytearray(img_end - img_off)
    for _, data, off, _ in blobs:
        img[off - img_off: off - img_off + len(data)] = data
    img[mm["INFO_OFF"] - img_off: mm["INFO_OFF"] - img_off + len(info)] = info

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "dtcm_model.bin"), "wb") as f:
        f.write(img)

    # $readmemh: one 32-bit little-endian word per line; "@index" = DTCM word index.
    # Each blob is written in full (zeros included); the gaps between windows are not
    # written at all, so the testbench only touches these four regions.
    with open(os.path.join(a.out, "dtcm_model.hex"), "w") as f:
        for _, data, off, _ in blobs + [("info", info, mm["INFO_OFF"], mm["INFO_SIZE"])]:
            padded = data + b"\0" * (-len(data) % 4)
            words = struct.unpack(f"<{len(padded) // 4}I", padded)
            f.write(f"@{off // 4:x}\n")
            f.write("\n".join(f"{w:08x}" for w in words) + "\n")

    # golden checksums
    crcs, have = [], []
    for i, (typ, c, h, w) in enumerate(layers):
        p = os.path.join(a.int8, f"layer_{i:02d}.bin")
        if os.path.exists(p):
            d = read(p)
            if len(d) != c * h * w:
                sys.exit(f"ERROR: {p} has {len(d)} B, expected {c * h * w}")
            crcs.append(zlib.crc32(d)); have.append(1)
        else:
            crcs.append(0); have.append(0)        # yolo layers alias their input: no file

    typ0, c0, h0, w0 = layers[0]
    l0 = read(os.path.join(a.int8, "layer_00.bin"))
    oc_n, oh_n = min(a.smoke_oc, c0), min(a.smoke_rows, h0)
    smoke = 0
    for oc in range(oc_n):
        start = oc * h0 * w0
        smoke = zlib.crc32(l0[start: start + oh_n * w0], smoke)

    with open(os.path.join(a.out, "expected.h"), "w") as f:
        f.write("/* generated by tools/make_dtcm_image.py -- do not edit */\n")
        f.write("#ifndef YOLO_EXPECTED_H\n#define YOLO_EXPECTED_H\n#include <stdint.h>\n\n")
        f.write(f"/* golden data: {os.path.abspath(a.int8)} */\n")
        f.write("static const uint32_t EXPECTED_LAYER_CRC[%d] = {\n" % len(crcs))
        f.write(",\n".join(f"    0x{c:08x}u  /* {i:2d} */" for i, c in enumerate(crcs)) + "\n};\n")
        f.write("static const uint8_t EXPECTED_HAS_LAYER[%d] = {%s};\n\n" % (len(have), ", ".join(map(str, have))))
        f.write(f"/* smoke slice: layer 0, channels [0,{oc_n}), rows [0,{oh_n}) = {oc_n * oh_n * w0} B */\n")
        f.write(f"#define SMOKE_CRC 0x{smoke:08x}u\n\n#endif\n")
    print(f"  wrote {a.out}/dtcm_model.hex, dtcm_model.bin ({len(img)} B), expected.h")


if __name__ == "__main__":
    main()
