**ALL 88 TESTS PASS (bit-exact)**

| Layer | Type | MACs | Plain: cycles | Plain: cyc/MAC | Optimized: cycles | Optimized: cyc/MAC | Speed-up | Karam estimate | Bit-exact on RTL |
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
| 16 | yolo | — | 0 (no work: decoded after the last layer) | — | 0 | — | — | — | — |
| 17 | route | — | 0 (no work: alias of layer 13) | — | 0 | — | — | — | — |
| 18 | conv 1x1, 256->128, 13x13 | 5.5 M | 0.188 G | 33.9 | 0.042 G | 7.5 | 4.51x | — | yes |
| 19 | upsample | — | 0.0109 G | — | 0.0109 G (same code) | — | 1.0x | — | yes |
| 20 | route | — | 0.0004 G | — | 0.0004 G (same code) | — | 1.0x | — | yes |
| 21 | conv 3x3, 384->256, 26x26 | 598.1 M | 16.937 G | 28.3 | 3.601 G | 6.0 | 4.70x | 16.94 G | yes |
| 22 | conv 1x1, 256->255, 26x26 | 44.1 M | 1.320 G | 29.9 | 0.338 G | 7.7 | 3.91x | 1.32 G | yes |
| 23 | yolo | — | 0 (no work: decoded after the last layer) | — | 0 | — | — | — | — |
| — | decode + NMS (6 detections) | — | 0.000094 G | — | 0.000094 G (same code) | — | 1.0x | not measured | yes |

| | Plain C (Karam's engine) | Optimized C | Speed-up |
|---|---:|---:|---:|
| Forward pass (24 layers) | 81.21 G cycles | 16.69 G cycles | 4.86x |
| Decode + NMS | 0.0001 G cycles | 0.0001 G cycles | 1.0x |
| **Whole frame** | **81.21 G cycles** | **16.69 G cycles** | **4.86x** |
| Average per MAC (conv layers) | 29.0 cycles | 6.0 cycles | |
| At 16.5 MHz (current FPGA clock) | 82.0 min | 16.9 min | |
| At 100 MHz (paper clock) | 812.1 s | 166.9 s | |

- layer 0: plain kernel cycles differ by 0.35% between first and last channel
