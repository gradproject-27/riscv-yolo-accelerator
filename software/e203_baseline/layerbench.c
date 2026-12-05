/* E203 software baseline: measure one YOLOv3-tiny layer on the RTL and check it bit-exact.
 *
 * One build = one test (-DTEST=..., -DLAYER=n, -DOC=channel). The testbench (tb_yolo.v)
 * preloads the Python golden INT8 input of the layer, the real weights/bias of the tested
 * channel and the golden output (gen_case.py). The kernel is timed with mcycle/minstret,
 * its output compared byte for byte with the golden output, and the result written to the
 * tb_yolo.v mailbox: layer, mismatches, cycles, instret, work (MACs or outputs).
 *
 * Plain baseline   = Karam's engine kernels, used unchanged: this file #includes
 *                    ../e203_yolo/engine/yolo_int8.c and calls conv_layer, maxpool_layer,
 *                    upsample_layer with the real LAYERS[] table (in ITCM, as in the engine).
 * Optimized baseline = conv_v4 (4 outputs in registers + int8 product lookup table, zero-padded
 *                    input; the padding is timed separately by TEST_PAD) and maxpool_fast.
 *
 * Every conv/maxpool test computes one whole output channel (all rows, both borders); the
 * layer cost is (channel cost) x (number of channels). conv_layer is compiled with the same
 * settings as the engine's full mode, so its machine code is identical to the engine's.
 */
/* No simulation limits: conv_layer is compiled exactly as in the engine's full-mode build (same
 * machine code, checked with objdump). One output channel is selected by calling it with a copy
 * of the layer entry that has c_out = 1 and the weights/bias pointers of that channel. */
#define YOLO_LIMIT_OC   0
#define YOLO_LIMIT_ROWS 0
#include "yolo_int8.c"         /* Karam's engine, unchanged (-I ../e203_yolo/engine)             */
#include "yolo_decode.h"

#define TEST_CONV_V0 0
#define TEST_CONV_V4 1
#define TEST_PAD     2
#define TEST_POOL_V0 3
#define TEST_POOL_V1 4
#define TEST_UPSAMPLE 5
#define TEST_ROUTE   6
#define TEST_DECODE  7

/* bench buffers (DTCM offsets); weights/bias sit at their engine offsets (memmap.h) */
#define B_IN     0x00080000u   /* layer input (CHW), up to 3 MiB          */
#define B_IN2    0x00380000u   /* route: 2nd source; conv_v4: padded input */
#define B_LUT    0x00D10000u   /* int16 product table, 128 KiB             */
#define B_GOLD   0x00D40000u   /* golden output / expected detections      */
#define B_OUT    0x00DC0000u   /* computed output                          */
#define B_STAGE  0x00E40000u   /* decode: golden raw yolo inputs (15, 22)  */

#define BP(off) ((void *)DTCM_PTR(off))

/* writable copy of a layer entry, kept in ITCM like LAYERS[] (maxpool on one channel) */
static layer_t s_lcopy __attribute__((section(".itcm_bss")));

void *memcpy(void *d, const void *s, size_t n)
{
    uint8_t *dp = (uint8_t *)d;
    const uint8_t *sp = (const uint8_t *)s;
    if ((((uintptr_t)dp | (uintptr_t)sp) & 3u) == 0) {
        while (n >= 4) { *(uint32_t *)dp = *(const uint32_t *)sp; dp += 4; sp += 4; n -= 4; }
    }
    while (n--) *dp++ = *sp++;
    return d;
}

void *memset(void *d, int c, size_t n)
{
    uint8_t *dp = (uint8_t *)d;
    while (n--) *dp++ = (uint8_t)c;
    return d;
}

static inline uint64_t rd_cycle(void)
{
    uint32_t hi0, lo, hi;
    do {
        __asm__ volatile ("csrr %0, mcycleh" : "=r"(hi0));
        __asm__ volatile ("csrr %0, mcycle"  : "=r"(lo));
        __asm__ volatile ("csrr %0, mcycleh" : "=r"(hi));
    } while (hi0 != hi);
    return ((uint64_t)hi << 32) | lo;
}

static inline uint64_t rd_instret(void)
{
    uint32_t hi0, lo, hi;
    do {
        __asm__ volatile ("csrr %0, minstreth" : "=r"(hi0));
        __asm__ volatile ("csrr %0, minstret"  : "=r"(lo));
        __asm__ volatile ("csrr %0, minstreth" : "=r"(hi));
    } while (hi0 != hi);
    return ((uint64_t)hi << 32) | lo;
}

/* ---------------------------------------------------------------- optimized kernels */
/* exactly the output math of conv_layer */
static inline int8_t requant(int32_t v, int sh, int act)
{
    if (sh > 0)      v = (v + (1 << (sh - 1))) >> sh;
    else if (sh < 0) v = v * (1 << -sh);
    if (act == ACT_RELU)       { if (v < 0) v = 0; }
    else if (act == ACT_LEAKY) { if (v < 0) v = (v * 13 + 64) >> 7; }
    return (int8_t)(v > 127 ? 127 : (v < -128 ? -128 : v));
}

/* lut[(w+128)*256 + (x+128)] = w*x; centred pointer: entry (w, x) at byte w*512 + 2x */
#define LUT_C ((const char *)BP(B_LUT) + 65792)
#define LUTP(T, x) (*(const int16_t *)((T) + (int32_t)(x) * 2))

/* zero-padded copy of a whole layer input (done once per layer in a real engine) */
static void pad_input(const layer_t *L, const int8_t *in, int8_t *inp)
{
    const int C = L->c_in, H = L->h_in, W = L->w_in, P = L->pad;
    const int Wp = W + 2 * P;
    int c, y, x;
    for (c = 0; c < C; c++) {
        for (x = 0; x < P * Wp; x++) *inp++ = 0;                 /* top border rows    */
        for (y = 0; y < H; y++) {
            for (x = 0; x < P; x++) *inp++ = 0;                  /* left border        */
            for (x = 0; x < W; x++) *inp++ = *in++;
            for (x = 0; x < P; x++) *inp++ = 0;                  /* right border       */
        }
        for (x = 0; x < P * Wp; x++) *inp++ = 0;                 /* bottom border rows */
    }
}

/* Output-stationary: 4 neighbouring outputs accumulate in registers over all C*K*K taps;
 * products come from the lookup table instead of the 17-cycle mul. Stride 1, K = 3 or 1,
 * input zero-padded by P. One output channel, all rows. */
static void conv_v4(const layer_t *L, const int8_t *inp, int8_t *out, const int8_t *w, const int32_t *bias)
{
    const int C = L->c_in, OH = L->h_out, OW = L->w_out, K = L->k, P = L->pad, sh = L->shift, act = L->act;
    const int Wp = L->w_in + 2 * P, HWp = (L->h_in + 2 * P) * Wp;
    const int32_t b = bias[0];
    int oy, ox, ic, ky;
    for (oy = 0; oy < OH; oy++) {
        const int8_t *rb = inp + oy * Wp;
        int8_t *o = out + oy * OW;
        ox = 0;
        if (K == 3) {
            for (; ox + 4 <= OW; ox += 4) {
                int32_t a0 = b, a1 = b, a2 = b, a3 = b;
                const int8_t *wp = w, *xc = rb + ox;
                for (ic = 0; ic < C; ic++, xc += HWp) {
                    const int8_t *x = xc;
                    for (ky = 0; ky < 3; ky++, x += Wp, wp += 3) {
                        const char *T0 = LUT_C + wp[0] * 512, *T1 = LUT_C + wp[1] * 512, *T2 = LUT_C + wp[2] * 512;
                        const int32_t x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3], x4 = x[4], x5 = x[5];
                        a0 += LUTP(T0, x0) + LUTP(T1, x1) + LUTP(T2, x2);
                        a1 += LUTP(T0, x1) + LUTP(T1, x2) + LUTP(T2, x3);
                        a2 += LUTP(T0, x2) + LUTP(T1, x3) + LUTP(T2, x4);
                        a3 += LUTP(T0, x3) + LUTP(T1, x4) + LUTP(T2, x5);
                    }
                }
                o[ox] = requant(a0, sh, act); o[ox + 1] = requant(a1, sh, act);
                o[ox + 2] = requant(a2, sh, act); o[ox + 3] = requant(a3, sh, act);
            }
            for (; ox < OW; ox++) {
                int32_t a = b;
                const int8_t *wp = w, *xc = rb + ox;
                for (ic = 0; ic < C; ic++, xc += HWp) {
                    const int8_t *x = xc;
                    for (ky = 0; ky < 3; ky++, x += Wp, wp += 3)
                        a += LUTP(LUT_C + wp[0] * 512, x[0]) + LUTP(LUT_C + wp[1] * 512, x[1])
                           + LUTP(LUT_C + wp[2] * 512, x[2]);
                }
                o[ox] = requant(a, sh, act);
            }
        } else {                                  /* K == 1 */
            for (; ox + 4 <= OW; ox += 4) {
                int32_t a0 = b, a1 = b, a2 = b, a3 = b;
                const int8_t *xc = rb + ox;
                for (ic = 0; ic < C; ic++, xc += HWp) {
                    const char *T = LUT_C + w[ic] * 512;
                    a0 += LUTP(T, xc[0]); a1 += LUTP(T, xc[1]); a2 += LUTP(T, xc[2]); a3 += LUTP(T, xc[3]);
                }
                o[ox] = requant(a0, sh, act); o[ox + 1] = requant(a1, sh, act);
                o[ox + 2] = requant(a2, sh, act); o[ox + 3] = requant(a3, sh, act);
            }
            for (; ox < OW; ox++) {
                int32_t a = b;
                const int8_t *xc = rb + ox;
                for (ic = 0; ic < C; ic++, xc += HWp) a += LUTP(LUT_C + w[ic] * 512, xc[0]);
                o[ox] = requant(a, sh, act);
            }
        }
    }
}

/* maxpool with pointer arithmetic: 2x2 stride-2 fast path, generic code otherwise */
static void maxpool_fast(const layer_t *L, const int8_t *in, int8_t *out)
{
    const int C = L->c_in, H = L->h_in, W = L->w_in, OH = L->h_out, OW = L->w_out;
    int c, oy, ox;
    if (L->k == 2 && L->stride == 2 && L->pad / 2 == 0 && 2 * (OW - 1) + 1 < W && 2 * (OH - 1) + 1 < H) {
        const int8_t *src = in;
        int8_t *dst = out;
        for (c = 0; c < C; c++, src += H * W) {
            const int8_t *r0 = src;
            for (oy = 0; oy < OH; oy++, r0 += 2 * W) {
                const int8_t *p = r0, *q = r0 + W;
                for (ox = 0; ox < OW; ox++, p += 2, q += 2) {
                    int m = p[0];
                    if (p[1] > m) m = p[1];
                    if (q[0] > m) m = q[0];
                    if (q[1] > m) m = q[1];
                    *dst++ = (int8_t)m;
                }
            }
        }
    } else {
        maxpool_layer(L, in, out);
    }
}

/* ---------------------------------------------------------------- main */
static void finish(uint32_t bad, uint64_t cyc, uint64_t ins, uint32_t work)
{
    mailbox_t *mb = MAILBOX;
    mb->layer = LAYER;
    mb->mismatches = bad;
    mb->ndets = work;
    mb->cycles_lo = (uint32_t)cyc;  mb->cycles_hi = (uint32_t)(cyc >> 32);
    mb->instret_lo = (uint32_t)ins; mb->instret_hi = (uint32_t)(ins >> 32);
    mb->status = bad ? STATUS_FAIL : STATUS_PASS;
    while (1) ;
}

static uint32_t compare(const int8_t *a, const int8_t *b, uint32_t n)
{
    uint32_t i, bad = 0;
    for (i = 0; i < n; i++) bad += (a[i] != b[i]);
    return bad;
}

int main(void)
{
    const layer_t *L = &LAYERS[LAYER];
    const int8_t *in = (const int8_t *)BP(B_IN);
    int8_t *out = (int8_t *)BP(B_OUT);
    const int8_t *gold = (const int8_t *)BP(B_GOLD);
    uint64_t c0, c1, i0, i1;

#if TEST == TEST_CONV_V0 || TEST == TEST_CONV_V4
    const size_t ckk = (size_t)L->c_in * L->k * L->k;
    const int8_t *w = (const int8_t *)BP(WEIGHTS_OFF) + L->w_off + (size_t)OC * ckk;
    const int32_t *b = (const int32_t *)BP(BIAS_OFF) + L->b_off + OC;
    const uint32_t n = (uint32_t)L->h_out * L->w_out;
    s_lcopy = *L;
    s_lcopy.c_out = 1;                          /* one output channel (selected by w and b) */
#if TEST == TEST_CONV_V4
    int8_t *inp = (int8_t *)BP(B_IN2);
    if (L->pad) pad_input(L, in, inp);          /* untimed here; TEST_PAD times it */
    else inp = (int8_t *)in;
#endif
    c0 = rd_cycle(); i0 = rd_instret();
#if TEST == TEST_CONV_V0
    conv_layer(&s_lcopy, in, out, w, b);
#else
    conv_v4(L, inp, out, w, b);
#endif
    c1 = rd_cycle(); i1 = rd_instret();
    finish(compare(out, gold, n), c1 - c0, i1 - i0, n * (uint32_t)ckk);

#elif TEST == TEST_PAD
    int8_t *inp = (int8_t *)BP(B_IN2);
    const uint32_t np = (uint32_t)L->c_in * (L->h_in + 2 * L->pad) * (L->w_in + 2 * L->pad);
    c0 = rd_cycle(); i0 = rd_instret();
    pad_input(L, in, inp);
    c1 = rd_cycle(); i1 = rd_instret();
    finish(compare(inp, gold, np), c1 - c0, i1 - i0, np);

#elif TEST == TEST_POOL_V0 || TEST == TEST_POOL_V1
    const uint32_t n = (uint32_t)L->h_out * L->w_out;
    s_lcopy = *L;
    s_lcopy.c_in = 1;                           /* one channel: the generator put channel OC at B_IN */
    c0 = rd_cycle(); i0 = rd_instret();
#if TEST == TEST_POOL_V0
    maxpool_layer(&s_lcopy, in, out);
#else
    maxpool_fast(&s_lcopy, in, out);
#endif
    c1 = rd_cycle(); i1 = rd_instret();
    finish(compare(out, gold, n), c1 - c0, i1 - i0, n);

#elif TEST == TEST_UPSAMPLE
    const uint32_t n = (uint32_t)L->c_out * L->h_out * L->w_out;
    c0 = rd_cycle(); i0 = rd_instret();
    upsample_layer(L, in, out);
    c1 = rd_cycle(); i1 = rd_instret();
    finish(compare(out, gold, n), c1 - c0, i1 - i0, n);

#elif TEST == TEST_ROUTE
    /* same work as yolo_forward's L_ROUTE case: two block copies */
    const size_t n0 = out_elems(&LAYERS[L->src0]), n1 = out_elems(&LAYERS[L->src1]);
    const int8_t *in2 = (const int8_t *)BP(B_IN2);
    c0 = rd_cycle(); i0 = rd_instret();
    memcpy(out, in, n0);
    memcpy(out + n0, in2, n1);
    c1 = rd_cycle(); i1 = rd_instret();
    finish(compare(out, gold, (uint32_t)(n0 + n1)), c1 - c0, i1 - i0, (uint32_t)(n0 + n1));

#elif TEST == TEST_DECODE
    /* golden raw outputs of layers 15 and 22 -> arena, then decode + NMS as in main.c */
    static yolo_det_t dets[64];
    const uint32_t *exp = (const uint32_t *)BP(B_GOLD);        /* [0] = count, then 6 words each */
    int dropped = 0, nd, d, f;
    uint32_t bad = 0;
    size_t peak;
    if (yolo_init(&peak)) finish(1, 0, 0, 0);
    memcpy((void *)yolo_layer_output(15), BP(B_STAGE), out_elems(&LAYERS[15]));
    memcpy((void *)yolo_layer_output(22), (const int8_t *)BP(B_STAGE) + 0x10000, out_elems(&LAYERS[22]));
    c0 = rd_cycle(); i0 = rd_instret();
    nd = yolo_decode(16384u /* 0.25 in Q16 */, 45u, dets, 64, &dropped);
    c1 = rd_cycle(); i1 = rd_instret();
    if ((uint32_t)nd != exp[0] || dropped) bad++;
    for (d = 0; d < nd && (uint32_t)d < exp[0]; d++) {
        const uint32_t *e = exp + 1 + 6 * d;
        const uint32_t got[6] = { dets[d].cls, dets[d].prob, dets[d].cx, dets[d].cy, dets[d].w, dets[d].h };
        for (f = 0; f < 6; f++) bad += (got[f] != e[f]);
    }
    finish(bad, c1 - c0, i1 - i0, (uint32_t)nd);
#else
#error unknown TEST
#endif
    return 0;
}
