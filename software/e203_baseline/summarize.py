#!/usr/bin/env python3
"""Turn build/results.csv (run_all.sh) into the per-layer software-baseline table.

Layer cycles = (measured cycles of one whole output channel) x (number of channels).
The first and last channel are both measured; for the plain conv kernel they must be equal
(no data-dependent work), which is checked and reported.
Usage: summarize.py layers.json results.csv out.md
"""
import csv
import json
import sys
from collections import defaultdict

# Karam's profile-mode estimate (software/e203_yolo/README.md §7.3), G cycles, for comparison
KARAM = {0: 2.05, 1: 0.16, 2: 5.29, 3: 0.08, 4: 5.32, 5: 0.04, 6: 5.43, 7: 0.02, 8: 5.65, 9: 0.01,
         10: 6.07, 11: 0.02, 12: 24.27, 13: 1.50, 14: 6.07, 15: 0.75, 21: 16.94, 22: 1.32}


def main():
    layers = json.load(open(sys.argv[1]))['layers']
    rows = list(csv.DictReader(open(sys.argv[2]), fieldnames=[
        'test', 'layer', 'oc', 'status', 'bad', 'work', 'cycles', 'instret', 'sec']))
    last = {}                                    # a test that was re-run: keep its last result
    for r in rows:
        last[(r['test'], r['layer'], r['oc'])] = r
    rows = list(last.values())
    res = defaultdict(list)                     # (test, layer) -> [(oc, cycles, instret, ok)]
    failed = []
    for r in rows:
        ok = r['status'] == 'PASS' and r['bad'] == '0'
        if not ok:
            failed.append(r)
        try:
            res[(r['test'], int(r['layer']))].append((int(r['oc']), int(r['cycles']), int(r['instret']), ok))
        except ValueError:                       # TIMEOUT: no numbers
            failed.append(r)

    def per(test, i):
        v = res.get((test, i), [])
        if not v:
            return None, None, False, 0.0
        cyc = [c for _, c, _, _ in v]
        spread = (max(cyc) - min(cyc)) / max(1, min(cyc))
        return sum(cyc) / len(cyc), sum(n for _, _, n, _ in v) / len(v), all(o for *_, o in v), spread

    out = []
    tot_p = tot_o = macs_tot = conv_p = conv_o = 0
    out.append('| Layer | Type | MACs | Plain: cycles | Plain: cyc/MAC | Optimized: cycles | Optimized: cyc/MAC | Speed-up | Karam estimate | Bit-exact on RTL |')
    out.append('|---|---|---:|---:|---:|---:|---:|---:|---:|---|')
    notes = []
    for L in layers:
        i, t = L['idx'], L['type']
        if t == 'convolutional':
            O, C, K = L['c_out'], L['c_in'], L['size']
            macs = O * C * K * K * L['h_out'] * L['w_out']
            p, _, okp, sp = per('conv_v0', i)
            o, _, oko, _ = per('conv_v4', i)
            pad, _, okd, _ = per('pad', i)
            if p is None or o is None:
                notes.append('layer %d: missing results' % i)
                continue
            lp, lo = p * O, o * O + (pad or 0)
            ok = okp and oko and (okd or not L['pad'])
            if sp > 0.001:
                notes.append('layer %d: plain kernel cycles differ by %.2f%% between first and last channel' % (i, 100 * sp))
            desc = 'conv %dx%d, %d->%d, %dx%d' % (K, K, C, O, L['h_out'], L['w_out'])
            out.append('| %d | %s | %.1f M | %.3f G | %.1f | %.3f G | %.1f | %.2fx | %s | %s |' % (
                i, desc, macs / 1e6, lp / 1e9, lp / macs, lo / 1e9, lo / macs, lp / lo,
                '%.2f G' % KARAM[i] if i in KARAM else '—', 'yes' if ok else '**NO**'))
            tot_p += lp; tot_o += lo; macs_tot += macs; conv_p += lp; conv_o += lo
        elif t == 'maxpool':
            C = L['c_in']
            p, _, okp, _ = per('pool_v0', i)
            o, _, oko, _ = per('pool_v1', i)
            if p is None or o is None:
                notes.append('layer %d: missing results' % i)
                continue
            lp, lo = p * C, o * C
            outs = C * L['h_out'] * L['w_out']
            desc = 'maxpool %dx%d/%d, %dx%d' % (L['size'], L['size'], L['stride'], L['h_out'], L['w_out'])
            out.append('| %d | %s | — | %.4f G | %.0f /out | %.4f G | %.0f /out | %.1fx | %s | %s |' % (
                i, desc, lp / 1e9, lp / outs, lo / 1e9, lo / outs, lp / lo,
                '%.2f G' % KARAM[i] if i in KARAM else '—', 'yes' if okp and oko else '**NO**'))
            tot_p += lp; tot_o += lo
        elif t in ('upsample', 'route') and (t == 'upsample' or len(L['srcs']) == 2):
            p, _, okp, _ = per(t, i)
            if p is None:
                notes.append('layer %d: missing results' % i)
                continue
            out.append('| %d | %s | — | %.4f G | — | %.4f G (same code) | — | 1.0x | — | %s |' % (
                i, t, p / 1e9, p / 1e9, 'yes' if okp else '**NO**'))
            tot_p += p; tot_o += p
        else:
            out.append('| %d | %s | — | 0 (no work: %s) | — | 0 | — | — | — | — |' % (
                i, t, 'alias of layer %d' % L['srcs'][0] if t == 'route' else 'decoded after the last layer'))
    dec, _, okdec, _ = per('decode', 23)
    dec = dec or 0
    out.append('| — | decode + NMS (6 detections) | — | %.6f G | — | %.6f G (same code) | — | 1.0x | not measured | %s |' % (
        dec / 1e9, dec / 1e9, 'yes' if okdec else '**NO**'))
    fp, fo = tot_p + dec, tot_o + dec
    summary = [
        '',
        '| | Plain C (Karam\'s engine) | Optimized C | Speed-up |',
        '|---|---:|---:|---:|',
        '| Forward pass (24 layers) | %.2f G cycles | %.2f G cycles | %.2fx |' % (tot_p / 1e9, tot_o / 1e9, tot_p / tot_o),
        '| Decode + NMS | %.4f G cycles | %.4f G cycles | 1.0x |' % (dec / 1e9, dec / 1e9),
        '| **Whole frame** | **%.2f G cycles** | **%.2f G cycles** | **%.2fx** |' % (fp / 1e9, fo / 1e9, fp / fo),
        '| Average per MAC (conv layers) | %.1f cycles | %.1f cycles | |' % (
            conv_p / macs_tot if macs_tot else 0, conv_o / macs_tot if macs_tot else 0),
        '| At 16.5 MHz (current FPGA clock) | %.1f min | %.1f min | |' % (fp / 16.5e6 / 60, fo / 16.5e6 / 60),
        '| At 100 MHz (paper clock) | %.1f s | %.1f s | |' % (fp / 100e6, fo / 100e6),
    ]
    status = 'ALL %d TESTS PASS (bit-exact)' % len(rows) if not failed else '%d of %d TESTS FAILED' % (len(failed), len(rows))
    text = '\n'.join(['**%s**' % status, ''] + out + summary + ([''] + ['- ' + n for n in notes] if notes else []))
    if failed:
        text += '\n\nFailed:\n' + '\n'.join('- %s layer %s ch %s: %s, %s mismatches' % (
            r['test'], r['layer'], r['oc'], r['status'], r['bad']) for r in failed)
    open(sys.argv[3], 'w').write(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
