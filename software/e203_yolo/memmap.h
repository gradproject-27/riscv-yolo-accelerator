/* Memory map of the YOLOv3-tiny INT8 engine on the E203 with a 16 MiB DTCM.
 *
 * One place for every address.  The same numbers are used by:
 *   - e203_yolo_ilm.ld          (RAM_SIZE: where .data/.bss/heap/stack may go)
 *   - tools/make_dtcm_image.py  (where weights/bias/input are put in the DTCM image)
 *   - verification/e203_yolo_sim/tb_yolo.v (MAILBOX)
 * Change them together (README.md, "Memory map").
 *
 *   ITCM 0x8000_0000 .. 0x8000_FFFF  64 KiB   code + read-only data (stock size, enough)
 *
 *   DTCM 0x9000_0000 .. 0x90FF_FFFF  16 MiB
 *   off 0x00_0000  512 KiB    program RAM: .data .bss .noinit, heap, stack (linker)
 *   off 0x08_0000  3.5 MiB    feature-map arena          (written by the program)
 *   off 0x40_0000  512 KiB    input image, INT8 CHW      (preloaded by the testbench)
 *   off 0x48_0000  64 KiB     bias, INT32                (preloaded)
 *   off 0x49_0000  8.4375 MiB weights, INT8 OIHW         (preloaded)
 *   off 0xD0_0000  256 B      model info header          (preloaded, checked at start)
 *   off 0xD0_0100  ~3 MiB     free
 *   off 0xFF_FF00  256 B      mailbox to the testbench   (written by the program)
 */
#ifndef YOLO_MEMMAP_H
#define YOLO_MEMMAP_H
#include <stdint.h>

#ifdef YOLO_HOST
/* host build (make host): a 16 MiB array stands in for the DTCM */
extern uint8_t yolo_host_dtcm[];
#define DTCM_BASE ((uintptr_t)yolo_host_dtcm)
#else
#define DTCM_BASE 0x90000000u
#endif
#define DTCM_SIZE 0x01000000u                     /* 16 MiB = 2^24, E203_CFG_DTCM_ADDR_WIDTH 24 */
#define DTCM_PTR(off) ((void *)(DTCM_BASE + (uintptr_t)(off)))

#define RAM_OFF       0x00000000u
#define RAM_SIZE      0x00080000u                 /* keep equal to LENGTH(ram) in e203_yolo_ilm.ld */
#define ARENA_OFF     0x00080000u
#define ARENA_SIZE    0x00380000u                 /* 3.5 MiB >= 3,461,120 B planned peak */
#define INPUT_OFF     0x00400000u
#define INPUT_SIZE    0x00080000u                 /* 519,168 B used (3*416*416) */
#define BIAS_OFF      0x00480000u
#define BIAS_SIZE     0x00010000u                 /* 14,776 B used */
#define WEIGHTS_OFF   0x00490000u
#define WEIGHTS_SIZE  0x00870000u                 /* 8,845,488 B used */
#define INFO_OFF      0x00D00000u
#define INFO_SIZE     0x00000100u
#define MAILBOX_OFF   0x00FFFF00u

/* the preloaded DTCM image covers [IMAGE_OFF, IMAGE_END) = input .. info header */
#define DTCM_IMAGE_OFF INPUT_OFF
#define DTCM_IMAGE_END (INFO_OFF + INFO_SIZE)

/* model info header written by make_dtcm_image.py (little-endian uint32 words) */
#define INFO_MAGIC    0x4F4C4F59u                 /* "YOLO" */
typedef struct {
    uint32_t magic;
    uint32_t weights_bytes, bias_bytes, input_bytes;
    uint32_t weights_crc, bias_crc, input_crc;    /* CRC-32 (zlib) of each blob */
} model_info_t;

/* mailbox: the testbench watches STATUS and prints the rest when it becomes PASS/FAIL */
typedef struct {
    volatile uint32_t status;                     /* 0 = running */
    volatile uint32_t layer;                      /* last finished layer + 1 (progress) */
    volatile uint32_t mismatches;
    volatile uint32_t cycles_lo, cycles_hi;       /* mcycle   of the measured part */
    volatile uint32_t instret_lo, instret_hi;     /* minstret of the measured part */
    volatile uint32_t ndets;                      /* number of detections */
} mailbox_t;
#define MAILBOX       ((mailbox_t *)DTCM_PTR(MAILBOX_OFF))
#define STATUS_PASS   0xC0DE0001u
#define STATUS_FAIL   0xC0DE0002u

#endif
