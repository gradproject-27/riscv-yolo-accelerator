/* layerbench.c: code + read-only data (LAYERS[], decode tables) in the 64 KiB ITCM, like the
 * engine; .bss / .noinit / stack in the 512 KiB program RAM at the start of the DTCM. */
OUTPUT_ARCH("riscv")
ENTRY(_start)
MEMORY
{
  ITCM (rx) : ORIGIN = 0x80000000, LENGTH = 64K
  RAM  (rw) : ORIGIN = 0x90000000, LENGTH = 512K
}
SECTIONS
{
  .text : { *(.text.init) *(.text*) *(.rodata*) *(.srodata*) *(.sdata2*) } > ITCM
  .itcm_bss (NOLOAD) : { . = ALIGN(8); *(.itcm_bss) } > ITCM
  .data : { *(.data*) *(.sdata*) } > RAM
  .bss (NOLOAD) : { . = ALIGN(4); __bss_start = .; *(.sbss*) *(.bss*) *(COMMON) . = ALIGN(4); __bss_end = .; } > RAM
  .noinit (NOLOAD) : { . = ALIGN(4); *(.noinit*) } > RAM
}
ASSERT(SIZEOF(.data) == 0, "no initialised data: the testbench only loads the ITCM image")
