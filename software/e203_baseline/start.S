/* Minimal startup for layerbench.c: stack at the top of the 512 KiB program RAM (memmap.h),
 * zero .bss, call main. No SDK boot, no UART: results go to the tb_yolo.v mailbox. */
    .section .text.init
    .globl _start
_start:
    li   sp, 0x90080000
    la   t0, __bss_start
    la   t1, __bss_end
1:  bgeu t0, t1, 2f
    sw   zero, 0(t0)
    addi t0, t0, 4
    j    1b
2:  call main
3:  j    3b
