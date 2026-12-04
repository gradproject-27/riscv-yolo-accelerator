/* Golden int8 YOLOv3-tiny engine -- E203 port.
 * Copy of software/c_inference/include/yolo_int8.h.  Same API and the same integer math;
 * the differences (marked "E203 PORT") only decide WHERE the big buffers live:
 *   - the feature-map arena and the input image are at fixed DTCM addresses (memmap.h),
 *     so the testbench can preload the input and nothing has to be copied or zeroed;
 *   - YOLO_RUN_LAYERS / YOLO_LIMIT_OC / YOLO_LIMIT_ROWS can shorten the run for RTL
 *     simulation (smoke test).  Left at 0 (default) the full network runs.
 * Plain C99, no malloc, no libm, no OS.  The model description comes from the generated
 * layers.h (put its folder on -I). */
#ifndef YOLO_INT8_H
#define YOLO_INT8_H
#include <stdint.h>
#include <stddef.h>
#include "memmap.h"                              /* E203 PORT: buffer addresses */

/* E203 PORT: the arena is the ARENA_OFF window of the DTCM (memmap.h) */
#define YOLO_ARENA_BYTES ARENA_SIZE

/* E203 PORT: simulation limits (0 = no limit = the real network) */
#ifndef YOLO_RUN_LAYERS
#define YOLO_RUN_LAYERS 0     /* run only layers [0, YOLO_RUN_LAYERS) */
#endif
#ifndef YOLO_LIMIT_OC
#define YOLO_LIMIT_OC   0     /* conv: compute only the first N output channels */
#endif
#ifndef YOLO_LIMIT_ROWS
#define YOLO_LIMIT_ROWS 0     /* conv: compute only the first N output rows of each channel */
#endif

/* called after every non-yolo layer with its int8 CHW output (debug / compare hook, may be NULL) */
typedef void (*yolo_layer_cb)(int idx, const int8_t *out, size_t n, void *user);

/* Plan buffer placement by layer lifetime.  Returns 0 on success, -1 if the arena is too
 * small or the model uses something unsupported.  *peak_bytes = arena bytes really needed. */
int yolo_init(size_t *peak_bytes);

/* input image tensor, INPUT_C*INPUT_H*INPUT_W int8, CHW, scale 2^-INPUT_FA
 * (E203 PORT: this is the INPUT_OFF window of the DTCM, preloaded by the testbench) */
int8_t *yolo_input(void);
void    yolo_quantize_f32(const float *chw, int8_t *q, size_t n);   /* round(x * 2^INPUT_FA), clamp */

/* weights: weights_q.bin (int8, OIHW, layer order); bias: bias_i32.bin */
int yolo_forward(const int8_t *weights, const int32_t *bias, yolo_layer_cb cb, void *user);

/* output of layer idx after yolo_forward (valid until the next call; yolo layers alias their input) */
const int8_t *yolo_layer_output(int idx);

#endif
