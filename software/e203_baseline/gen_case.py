#!/usr/bin/env python3
"""DTCM image for one layerbench.c test (loaded by tb_yolo.v with +DTCM=).

Inputs are the Python golden INT8 dumps (python_int8_dog/int8): the input of layer L is the
golden output of the layer that feeds it, so every layer is tested on exactly the data the
engine would give it. Standard library only.
"""
import argparse
import json
import os
import re
import struct
import subprocess

B_IN, B_IN2, B_LUT, B_GOLD, B_STAGE = 0x00080000, 0x00380000, 0x00D10000, 0x00D40000, 0x00E40000


def memmap(path):
    """WEIGHTS_OFF / BIAS_OFF from memmap.h (single source of truth)."""
    txt = open(path).read()
    get = lambda name: int(re.search(r'#define\s+%s\s+(0x[0-9a-fA-F]+)u?' % name, txt).group(1), 16)
    return get('WEIGHTS_OFF'), get('BIAS_OFF')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True, help='software/reference/results/python_int8_dog')
    ap.add_argument('--memmap', required=True, help='software/e203_yolo/memmap.h')
    ap.add_argument('--test', required=True, choices=['conv_v0', 'conv_v4', 'pad', 'pool_v0', 'pool_v1',
                                                       'upsample', 'route', 'decode'])
    ap.add_argument('--layer', type=int, required=True)
    ap.add_argument('--oc', type=int, default=0, help='output channel (conv, maxpool)')
    ap.add_argument('--decode-ref', help='host decode_ref binary (decode test)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    meta = json.load(open(os.path.join(a.run, 'model', 'layers.json')))
    layers = meta['layers']
    L = layers[a.layer]
    gold_dir = os.path.join(a.run, 'int8')
    dump = lambda i: open(os.path.join(gold_dir, 'input.bin' if i < 0 else 'layer_%02d.bin' % i), 'rb').read()
    weights_off, bias_off = memmap(a.memmap)
    C, H, W = L['c_in'], L['h_in'], L['w_in']
    O, OH, OW = L['c_out'], L['h_out'], L['w_out']
    regions = []

    if a.test in ('conv_v0', 'conv_v4', 'pad'):
        x = dump(a.layer - 1)
        assert len(x) == C * H * W, 'input size mismatch'
        regions.append((B_IN, x))
        if a.test == 'pad':
            P = L['pad']
            Hp, Wp = H + 2 * P, W + 2 * P
            xp = bytearray(C * Hp * Wp)
            for c in range(C):
                for y in range(H):
                    d = (c * Hp + y + P) * Wp + P
                    xp[d:d + W] = x[(c * H + y) * W:(c * H + y + 1) * W]
            regions.append((B_GOLD, bytes(xp)))
        else:
            K = L['size']
            ckk = C * K * K
            wts = open(os.path.join(a.run, 'model', 'weights_q.bin'), 'rb').read()
            bias = open(os.path.join(a.run, 'model', 'bias_i32.bin'), 'rb').read()
            w0 = L['w_off'] + a.oc * ckk
            b0 = L['b_off'] + a.oc
            regions.append((weights_off + w0, wts[w0:w0 + ckk]))
            regions.append((bias_off + 4 * b0, bias[4 * b0:4 * b0 + 4]))
            regions.append((B_GOLD, dump(a.layer)[a.oc * OH * OW:(a.oc + 1) * OH * OW]))
            if a.test == 'conv_v4':
                lut = struct.pack('<65536h', *[(wi - 128) * (xi - 128) for wi in range(256) for xi in range(256)])
                regions.append((B_LUT, lut))
    elif a.test in ('pool_v0', 'pool_v1'):
        x = dump(a.layer - 1)
        regions.append((B_IN, x[a.oc * H * W:(a.oc + 1) * H * W]))            # one channel
        regions.append((B_GOLD, dump(a.layer)[a.oc * OH * OW:(a.oc + 1) * OH * OW]))
    elif a.test == 'upsample':
        regions += [(B_IN, dump(a.layer - 1)), (B_GOLD, dump(a.layer))]
    elif a.test == 'route':
        s0, s1 = L['srcs']
        regions += [(B_IN, dump(s0)), (B_IN2, dump(s1)), (B_GOLD, dump(a.layer))]
    elif a.test == 'decode':
        out = subprocess.run([a.decode_ref, os.path.join(gold_dir, 'layer_15.bin'),
                              os.path.join(gold_dir, 'layer_22.bin')],
                             check=True, capture_output=True, text=True).stdout.split()
        vals = [int(v) for v in out]
        regions += [(B_STAGE, dump(15)), (B_STAGE + 0x10000, dump(22)),
                    (B_GOLD, struct.pack('<%dI' % len(vals), *vals))]

    with open(a.out, 'w') as f:
        for off, data in regions:
            pre = off % 4                       # unaligned start (e.g. one channel's weights)
            off, data = off - pre, b'\0' * pre + data
            data = data + b'\0' * (-len(data) % 4)
            f.write('@%x\n' % (off // 4))
            f.write('\n'.join('%08x' % v for v in struct.unpack('<%dI' % (len(data) // 4), data)) + '\n')


if __name__ == '__main__':
    main()
