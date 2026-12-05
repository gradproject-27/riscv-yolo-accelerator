/* Host reference for TEST_DECODE: runs the same yolo_decode() on the PC on the golden raw
 * outputs of layers 15 and 22 and prints the expected detections as raw integers:
 *   <count>
 *   <cls> <prob_q16> <cx_q20> <cy_q20> <w_q20> <h_q20>     (one line per detection)
 * Build: see run_case.sh (gcc -DYOLO_HOST with the engine sources). */
#include <stdio.h>
#include <stdlib.h>
#include "yolo_int8.h"
#include "yolo_decode.h"
#include "layers.h"

uint8_t yolo_host_dtcm[1u << 24];

static void load(const char *path, int layer)
{
    const layer_t *L = &LAYERS[layer];
    size_t n = (size_t)L->c_out * L->h_out * L->w_out;
    FILE *f = fopen(path, "rb");
    if (!f || fread((void *)yolo_layer_output(layer), 1, n, f) != n) {
        fprintf(stderr, "cannot read %s (%zu bytes)\n", path, n);
        exit(1);
    }
    fclose(f);
}

int main(int argc, char **argv)
{
    yolo_det_t dets[64];
    size_t peak;
    int nd, d, dropped = 0;
    if (argc != 3) { fprintf(stderr, "usage: %s layer_15.bin layer_22.bin\n", argv[0]); return 2; }
    if (yolo_init(&peak)) { fprintf(stderr, "yolo_init failed\n"); return 1; }
    load(argv[1], 15);
    load(argv[2], 22);
    nd = yolo_decode(16384u, 45u, dets, 64, &dropped);
    if (dropped) { fprintf(stderr, "dropped %d candidates\n", dropped); return 1; }
    printf("%d\n", nd);
    for (d = 0; d < nd; d++)
        printf("%u %u %u %u %u %u\n", (unsigned)dets[d].cls, (unsigned)dets[d].prob, (unsigned)dets[d].cx,
               (unsigned)dets[d].cy, (unsigned)dets[d].w, (unsigned)dets[d].h);
    return 0;
}
