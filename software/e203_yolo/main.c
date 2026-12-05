/* YOLOv3-tiny INT8 inference on the Hummingbird E203 (16 MiB DTCM), bare metal.
 *
 * The testbench (verification/e203_yolo_sim/tb_yolo.v) preloads the DTCM image made by
 * tools/make_dtcm_image.py: input image, bias, weights and a small info header, at the
 * addresses in memmap.h.  This program then:
 *   1. checks the info header (magic, sizes; full mode also the CRC-32 of every blob),
 *   2. plans the feature-map arena (yolo_init),
 *   3. runs the network (yolo_forward), timing every layer with mcycle/minstret and
 *      checking the CRC-32 of every layer output against the Python INT8 golden dumps
 *      (expected.h, generated from software/reference/results/<run>/int8/layer_XX.bin),
 *   4. full mode: runs the integer decode + NMS and prints the detections,
 *   5. writes PASS/FAIL and the counters to the mailbox, which ends the simulation.
 *
 * Smoke mode (make MODE=smoke) runs only a slice of layer 0 (YOLO_LIMIT_OC channels x
 * YOLO_LIMIT_ROWS rows) and checks that slice bit-exact, because the full network is far
 * too long for an RTL simulator (see README.md).
 *
 * Profile mode (make MODE=profile) runs every layer, but each conv layer computes only
 * YOLO_LIMIT_OC channels x YOLO_LIMIT_ROWS rows; its measured cycles are scaled up to the
 * whole layer (conv cost is the same for every output channel and, apart from the padded
 * border rows, which are accounted for exactly, for every row).  Maxpool, upsample and route
 * run in full.  Result: an estimate of the full-network cycle count per layer.  No checks.
 *
 * Build with -DYOLO_HOST to run the same program on the PC (make host). */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "memmap.h"
#include "layers.h"
#include "yolo_int8.h"
#include "yolo_decode.h"
#include "expected.h"

#ifdef YOLO_HOST
#include <stdlib.h>
uint8_t yolo_host_dtcm[DTCM_SIZE];
static mailbox_t s_host_mailbox;
#undef  MAILBOX
#define MAILBOX (&s_host_mailbox)
static uint64_t rd_cycle(void)   { return 0; }
static uint64_t rd_instret(void) { return 0; }
#else
#include "hbird_sdk_soc.h"
static uint64_t rd_cycle(void)   { return __get_rv_cycle(); }
static uint64_t rd_instret(void) { return __get_rv_instret(); }
#endif

#define BARRIER() __asm__ volatile ("" ::: "memory")

#if defined(YOLO_PROFILE)
#define PROFILE 1
#define SMOKE   0
#elif YOLO_LIMIT_OC > 0 || YOLO_LIMIT_ROWS > 0 || YOLO_RUN_LAYERS > 0
#define PROFILE 0
#define SMOKE   1
#else
#define PROFILE 0
#define SMOKE   0
#endif

/* ------------------------------------------------------------------ helpers */
static uint32_t s_crc_tab[256];

static void crc32_init(void)
{
    uint32_t i, j, c;
    for (i = 0; i < 256; i++) {
        c = i;
        for (j = 0; j < 8; j++) c = (c & 1) ? (c >> 1) ^ 0xEDB88320u : c >> 1;
        s_crc_tab[i] = c;
    }
}

/* standard CRC-32 (same as Python zlib.crc32); start with crc = 0, chain calls */
static __attribute__((unused)) uint32_t crc32_update(uint32_t crc, const void *buf, size_t n)
{
    const uint8_t *p = (const uint8_t *)buf;
    crc = ~crc;
    while (n--) crc = s_crc_tab[(crc ^ *p++) & 0xFFu] ^ (crc >> 8);
    return ~crc;
}

/* newlib-nano printf has no %llu: print a uint64_t by hand */
static void print_u64(uint64_t v)
{
    char buf[24];
    int i = 0;
    do { buf[i++] = (char)('0' + (int)(v % 10u)); v /= 10u; } while (v);
    while (i--) putchar(buf[i]);
}

/* print v / 2^frac_bits with 6 decimals using integers only (round half up) */
static __attribute__((unused)) void print_fixed6(uint32_t v, int frac_bits)
{
    const uint64_t scaled = ((uint64_t)v * 1000000u + (1u << (frac_bits - 1))) >> frac_bits;
    printf("%lu.%06lu", (unsigned long)(scaled / 1000000u), (unsigned long)(scaled % 1000000u));
}

/* ------------------------------------------------------------------ per-layer check */
typedef struct {
    uint64_t t_prev, i_prev;       /* counters at the end of the previous layer's check */
    uint64_t fwd_cycles;           /* sum of pure layer compute cycles */
    uint64_t est_cycles;           /* profile mode: estimated full-network cycles */
    int bad;
} run_t;

#if PROFILE
/* kernel rows that fall inside the input for output row oy (the conv skips the others) */
static uint32_t valid_krows(const layer_t *L, int oy)
{
    uint32_t n = 0;
    int ky;
    for (ky = 0; ky < L->k; ky++) {
        const int iy = oy * L->stride + ky - L->pad;
        if (iy >= 0 && iy < L->h_in) n++;
    }
    return n;
}

/* scale the cycles of a conv slice (O_RUN channels x OH_RUN rows) up to the whole layer */
static uint64_t scale_conv(const layer_t *L, uint64_t slice_cycles)
{
    const int o_run  = (YOLO_LIMIT_OC   > 0 && YOLO_LIMIT_OC   < L->c_out) ? YOLO_LIMIT_OC   : L->c_out;
    const int oh_run = (YOLO_LIMIT_ROWS > 0 && YOLO_LIMIT_ROWS < L->h_out) ? YOLO_LIMIT_ROWS : L->h_out;
    uint64_t v_slice = 0, v_full = 0;
    int oy;
    for (oy = 0; oy < L->h_out; oy++) {
        const uint32_t v = valid_krows(L, oy);
        v_full += v;
        if (oy < oh_run) v_slice += v;
    }
    return slice_cycles * (uint64_t)L->c_out * v_full / ((uint64_t)o_run * v_slice);
}

/* scale a maxpool/upsample slice (YOLO_LIMIT_OC channels x YOLO_LIMIT_ROWS rows, see
 * PROF_CH/PROF_ROWS in engine/yolo_int8.c) up to the whole layer */
static uint64_t scale_slice(const layer_t *L, uint64_t slice_cycles)
{
    const int c_run  = (YOLO_LIMIT_OC   > 0 && YOLO_LIMIT_OC   < L->c_in)  ? YOLO_LIMIT_OC   : L->c_in;
    const int oh_run = (YOLO_LIMIT_ROWS > 0 && YOLO_LIMIT_ROWS < L->h_out) ? YOLO_LIMIT_ROWS : L->h_out;
    return slice_cycles * (uint64_t)L->c_in * L->h_out / ((uint64_t)c_run * oh_run);
}
#endif

static const char *layer_name(int t)
{
    switch (t) {
    case L_CONV: return "conv";  case L_MAXPOOL: return "max";
    case L_ROUTE: return "route"; case L_UPSAMPLE: return "up";
    default: return "yolo";
    }
}

static void on_layer(int idx, const int8_t *out, size_t n, void *user)
{
    run_t *r = (run_t *)user;
    const uint64_t t = rd_cycle(), in = rd_instret();
    const uint64_t dc = t - r->t_prev, di = in - r->i_prev;
    const layer_t *L = &LAYERS[idx];
    uint32_t crc, want;
    int ok;

    BARRIER();
#if PROFILE
    {
        const int sliced = (L->type == L_MAXPOOL || L->type == L_UPSAMPLE);
        const uint64_t est = (L->type == L_CONV) ? scale_conv(L, dc) : sliced ? scale_slice(L, dc) : dc;
        r->est_cycles += est;
        r->fwd_cycles += dc;
        printf("layer %2d %-5s measured ", idx, layer_name(L->type));
        print_u64(dc);
        printf("  -> full layer ");
        print_u64(est);
        printf("%s\n", (L->type == L_CONV || sliced) ? "  (scaled)" : "");
        (void)n; (void)out; (void)di; (void)crc; (void)want; (void)ok;
    }
#elif SMOKE
    {   /* only the computed slice of a conv layer: channels [0,OC), rows [0,ROWS) */
        const int oc_n = (YOLO_LIMIT_OC > 0 && YOLO_LIMIT_OC < L->c_out) ? YOLO_LIMIT_OC : L->c_out;
        const int oh_n = (YOLO_LIMIT_ROWS > 0 && YOLO_LIMIT_ROWS < L->h_out) ? YOLO_LIMIT_ROWS : L->h_out;
        int oc;
        crc = 0;
        for (oc = 0; oc < oc_n; oc++)
            crc = crc32_update(crc, out + (size_t)oc * L->h_out * L->w_out, (size_t)oh_n * L->w_out);
        want = (idx == 0) ? SMOKE_CRC : 0;
        ok = (idx == 0) && crc == want;
        n = (size_t)oc_n * oh_n * L->w_out;
    }
#else
    crc = crc32_update(0, out, n);
    want = EXPECTED_LAYER_CRC[idx];
    ok = !EXPECTED_HAS_LAYER[idx] || crc == want;   /* layers without a golden file are only reported */
#endif
#if !PROFILE
    if (!ok) r->bad++;
    r->fwd_cycles += dc;

    printf("layer %2d %-5s %8lu B  crc %08lx  %s  cycles ", idx, layer_name(L->type),
           (unsigned long)n, (unsigned long)crc,
#if SMOKE
           ok ? "OK  " : "BAD ");
#else
           !EXPECTED_HAS_LAYER[idx] ? "--  " : (ok ? "OK  " : "BAD "));
#endif
    print_u64(dc);
    printf("  instr ");
    print_u64(di);
    printf("\n");
    if (!ok) printf("          expected crc %08lx\n", (unsigned long)want);
#endif

    MAILBOX->layer = (uint32_t)idx + 1u;
    MAILBOX->mismatches = (uint32_t)r->bad;
    BARRIER();
    r->t_prev = rd_cycle();          /* the CRC + printf above are not counted as layer time */
    r->i_prev = rd_instret();
}

/* ------------------------------------------------------------------ main */
static int finish(int bad, uint64_t cycles, uint64_t instret, uint32_t ndets)
{
    MAILBOX->mismatches = (uint32_t)bad;
    MAILBOX->cycles_lo  = (uint32_t)cycles;
    MAILBOX->cycles_hi  = (uint32_t)(cycles >> 32);
    MAILBOX->instret_lo = (uint32_t)instret;
    MAILBOX->instret_hi = (uint32_t)(instret >> 32);
    MAILBOX->ndets      = ndets;
    printf("\n%s\n", bad ? "RESULT: FAIL" : "RESULT: PASS");
    BARRIER();
    MAILBOX->status = bad ? STATUS_FAIL : STATUS_PASS;   /* the testbench stops here */
    return bad ? 1 : 0;
}

int main(int argc, char **argv)
{
    const model_info_t *info = (const model_info_t *)DTCM_PTR(INFO_OFF);
    const int8_t  *weights = (const int8_t *)DTCM_PTR(WEIGHTS_OFF);
    const int32_t *bias    = (const int32_t *)DTCM_PTR(BIAS_OFF);
    size_t expect_w = 0, expect_b = 0, peak = 0;
    run_t run;
    uint64_t c0, i0;
    int i;

#ifdef YOLO_HOST
    {   /* load the same DTCM image the testbench preloads */
        FILE *f;
        long off = 0, sz;
        if (argc != 2) { fprintf(stderr, "usage: %s build/dtcm_model.bin\n", argv[0]); return 2; }
        f = fopen(argv[1], "rb");
        if (!f) { fprintf(stderr, "cannot open %s\n", argv[1]); return 2; }
        fseek(f, 0, SEEK_END); sz = ftell(f); fseek(f, 0, SEEK_SET);
        off = DTCM_IMAGE_OFF;
        if (sz + off > (long)DTCM_SIZE || fread(yolo_host_dtcm + off, 1, (size_t)sz, f) != (size_t)sz) {
            fprintf(stderr, "bad image %s\n", argv[1]); return 2;
        }
        fclose(f);
    }
#else
    (void)argc; (void)argv;
#endif
    memset(&run, 0, sizeof run);
    MAILBOX->status = 0;
    MAILBOX->layer = 0;
    crc32_init();

    printf("\nYOLOv3-tiny INT8 on E203  (%s mode)\n", PROFILE ? "PROFILE" : (SMOKE ? "SMOKE" : "FULL"));
#if PROFILE
    printf("profile: every layer; conv computes %d output channel(s) x %d row(s), scaled up\n",
           YOLO_LIMIT_OC, YOLO_LIMIT_ROWS);
#endif
#if SMOKE
    printf("smoke: layers %d, conv output channels %d, rows %d\n",
           YOLO_RUN_LAYERS, YOLO_LIMIT_OC, YOLO_LIMIT_ROWS);
#endif
    printf("DTCM 16 MiB: arena %08lx  input %08lx  bias %08lx  weights %08lx  mailbox %08lx\n",
           (unsigned long)(uintptr_t)DTCM_PTR(ARENA_OFF), (unsigned long)(uintptr_t)DTCM_PTR(INPUT_OFF),
           (unsigned long)(uintptr_t)DTCM_PTR(BIAS_OFF), (unsigned long)(uintptr_t)DTCM_PTR(WEIGHTS_OFF),
           (unsigned long)(uintptr_t)MAILBOX);

    /* 1. the preloaded model */
    for (i = 0; i < NUM_LAYERS; i++)
        if (LAYERS[i].type == L_CONV) {
            expect_w += (size_t)LAYERS[i].c_out * LAYERS[i].c_in * LAYERS[i].k * LAYERS[i].k;
            expect_b += (size_t)LAYERS[i].c_out * sizeof(int32_t);
        }
    if (info->magic != INFO_MAGIC) {
        printf("ERROR: no model in DTCM (magic %08lx). Was the DTCM image preloaded?\n", (unsigned long)info->magic);
        return finish(1, 0, 0, 0);
    }
    printf("model: weights %lu B, bias %lu B, input %lu B\n", (unsigned long)info->weights_bytes,
           (unsigned long)info->bias_bytes, (unsigned long)info->input_bytes);
    if (info->weights_bytes != expect_w || info->bias_bytes != expect_b ||
        info->input_bytes != (uint32_t)(INPUT_C * INPUT_H * INPUT_W)) {
        printf("ERROR: model sizes do not match layers.h (weights %lu, bias %lu)\n",
               (unsigned long)expect_w, (unsigned long)expect_b);
        return finish(1, 0, 0, 0);
    }
#if !SMOKE && !PROFILE   /* ~80M cycles: fine on hardware, skipped in smoke/profile */
    {
        const int okw = crc32_update(0, weights, info->weights_bytes) == info->weights_crc;
        const int okb = crc32_update(0, bias, info->bias_bytes) == info->bias_crc;
        const int oki = crc32_update(0, yolo_input(), info->input_bytes) == info->input_crc;
        printf("model crc: weights %s, bias %s, input %s\n", okw ? "OK" : "BAD", okb ? "OK" : "BAD", oki ? "OK" : "BAD");
        if (!(okw && okb && oki)) return finish(1, 0, 0, 0);
    }
#endif

    /* 2. arena plan */
    if (yolo_init(&peak)) {
        printf("ERROR: yolo_init failed (arena %lu B too small?)\n", (unsigned long)ARENA_SIZE);
        return finish(1, 0, 0, 0);
    }
    printf("arena peak %lu B of %lu B\n\n", (unsigned long)peak, (unsigned long)ARENA_SIZE);

    /* 3. forward pass */
    BARRIER();
    c0 = rd_cycle(); i0 = rd_instret();
    run.t_prev = c0; run.i_prev = i0;
    BARRIER();
    if (yolo_forward(weights, bias, on_layer, &run)) {
        printf("ERROR: yolo_forward failed\n");
        return finish(1, 0, 0, 0);
    }
    printf("\nforward compute cycles (sum of layers): ");
    print_u64(run.fwd_cycles);
    printf("\n");

#if PROFILE
    printf("estimated full-network forward cycles: ");
    print_u64(run.est_cycles);
    printf("\n(decode + NMS not included; it depends on the detections)\n");
    MAILBOX->ndets = 0;
    return finish(0, run.est_cycles, rd_instret() - i0, 0);   /* cycles field = the estimate */
#elif SMOKE
    return finish(run.bad, rd_cycle() - c0, rd_instret() - i0, 0);
#else
    {   /* 4. decode + NMS, same thresholds as the host test (0.25, 0.45) */
        static yolo_det_t dets[64];
        int dropped = 0, nd, d;
        uint64_t t0 = rd_cycle();
        nd = yolo_decode(16384u /* 0.25 in Q16 */, 45u, dets, 64, &dropped);
        printf("decode: %d detections, dropped %d, cycles ", nd, dropped);
        print_u64(rd_cycle() - t0);
        printf("\n# class prob cx cy w h (relative to the network input)\n");
        for (d = 0; d < nd; d++) {
            printf("%lu ", (unsigned long)dets[d].cls);
            print_fixed6(dets[d].prob, 16); putchar(' ');
            print_fixed6(dets[d].cx, 20);   putchar(' ');
            print_fixed6(dets[d].cy, 20);   putchar(' ');
            print_fixed6(dets[d].w, 20);    putchar(' ');
            print_fixed6(dets[d].h, 20);    putchar('\n');
        }
        if (dropped) run.bad++;
        return finish(run.bad, rd_cycle() - c0, rd_instret() - i0, (uint32_t)nd);
    }
#endif
}
