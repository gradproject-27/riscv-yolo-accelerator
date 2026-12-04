// Testbench for YOLOv3-tiny INT8 on the E203 with a 16 MiB DTCM
// (hardware/e203_yolo, E203_CFG_DTCM_ADDR_WIDTH 24).
//
// Written for this project; the clock/reset/SoC wiring follows the stock e203_hbirdv2
// tb/tb_top.v, the rest is new:
//   - loads the program (.verilog from objcopy, rebased to @00000000) into the ITCM
//   - preloads the DTCM image (dtcm_model.hex from tools/make_dtcm_image.py: input, bias,
//     weights, info header) straight into the DTCM RAM at time 0, like a debugger/DMA
//     would on the board
//   - prints the program's printf output (UART0)
//   - prints a heartbeat every HEARTBEAT cycles: cycle, PC, layer reached
//   - stops when the program writes PASS/FAIL to the mailbox, or after MAX_CYCLES
//   - 64-bit cycle counter (the stock testbench uses 32 bits and a 10M-cycle timeout)
//
// Plusargs:
//   +ITCM=<file.verilog>   program image                     (required)
//   +DTCM=<file.hex>       DTCM image                        (required)
//   +MAX_CYCLES=<n>        timeout, default 50,000,000
//   +HEARTBEAT=<n>         progress line period, default 1,000,000 (0 = off)
//   +DUMPWAVE=1            write tb_yolo.vcd (LXT2 when run with vvp -lxt2; not with Verilator)
//
// Simulators: Icarus Verilog (run.sh), QuestaSim (run_questa.sh) and Verilator
// (run_verilator.sh).  Verilator 4.x cannot run "#" delays, so under `VERILATOR the clock
// and reset are ports driven by sim_main.cpp; everything else is shared.
//
// Memory map and mailbox layout: software/e203_yolo/memmap.h (keep in sync).

// No `timescale on purpose: the E203 RTL has none and its flip-flops use "<= #1", so the
// testbench must use the same default time unit (as the stock tb_top.v does).
`include "e203_defines.v"

module tb_yolo
`ifdef VERILATOR
  (input clk, input lfextclk, input rst_n)          // driven by sim_main.cpp
`endif
  ;

  // ---------------------------------------------------------------- hierarchy
  `define CPU_TOP  u_e203_soc_top.u_e203_subsys_top.u_e203_subsys_main.u_e203_cpu_top
  `define EXU      `CPU_TOP.u_e203_cpu.u_e203_core.u_e203_exu
  `define ITCM_MEM `CPU_TOP.u_e203_srams.u_e203_itcm_ram.u_e203_itcm_gnrl_ram.u_sirv_sim_ram.mem_r
  `define DTCM_MEM `CPU_TOP.u_e203_srams.u_e203_dtcm_ram.u_e203_dtcm_gnrl_ram.u_sirv_sim_ram.mem_r
  `define UART0    u_e203_soc_top.u_e203_subsys_top.u_e203_subsys_main.u_e203_subsys_perips.u_perips_apb_uart0

  // memmap.h: DTCM is 16 MiB at 0x9000_0000, mailbox at offset 0xFF_FF00
  localparam DTCM_BYTES   = (1 << `E203_DTCM_ADDR_WIDTH);
  localparam [31:0] DTCM_LAST = 32'h9000_0000 + DTCM_BYTES - 1;
  localparam MBOX_IDX     = 32'h00FF_FF00 >> 2;      // DTCM word index of the mailbox
  localparam STATUS_PASS  = 32'hC0DE_0001;
  localparam STATUS_FAIL  = 32'hC0DE_0002;

  // ---------------------------------------------------------------- clock / reset
`ifndef VERILATOR
  reg clk, lfextclk, rst_n;
  initial begin clk = 1'b0; lfextclk = 1'b0; rst_n = 1'b0; #120 rst_n = 1'b1; end
  always #2  clk      = ~clk;        // 4 time units per CPU cycle (as in tb_top.v)
  always #33 lfextclk = ~lfextclk;
`endif
  wire hfclk = clk;

  reg [63:0] cycle;
  always @(posedge clk or negedge rst_n)
    if (!rst_n) cycle <= 64'd0; else cycle <= cycle + 64'd1;

  wire [`E203_PC_SIZE-1:0] pc     = `EXU.u_e203_exu_commit.alu_cmt_i_pc;
  wire                     pc_vld = `EXU.u_e203_exu_commit.alu_cmt_i_valid;
  wire [`E203_XLEN-1:0]    x3     = `EXU.u_e203_exu_regfile.rf_r[3];

  // ---------------------------------------------------------------- settings
  reg [8*512-1:0] itcm_file, dtcm_file;
  reg [63:0] max_cycles, heartbeat;
  reg [63:0] hb_left;                               // cycles to the next heartbeat line
  integer dumpwave;
  reg [7:0] itcm_bytes [0:(`E203_ITCM_RAM_DP*8)-1];   // program image, bytes
  integer i;

  initial begin
    if (!$value$plusargs("ITCM=%s", itcm_file)) begin $display("[tb] ERROR: +ITCM=<program.verilog> missing"); $finish; end
    if (!$value$plusargs("DTCM=%s", dtcm_file)) begin $display("[tb] ERROR: +DTCM=<dtcm_model.hex> missing");  $finish; end
    if (!$value$plusargs("MAX_CYCLES=%d", max_cycles)) max_cycles = 64'd50_000_000;
    if (!$value$plusargs("HEARTBEAT=%d",  heartbeat))  heartbeat  = 64'd1_000_000;
    if (!$value$plusargs("DUMPWAVE=%d",   dumpwave))   dumpwave   = 0;
    hb_left = heartbeat;                            // first heartbeat after HEARTBEAT cycles
    $display("[tb] E203 + %0d MiB DTCM (0x90000000..0x%08h), %0d KiB ITCM",
             DTCM_BYTES >> 20, DTCM_LAST, (1 << `E203_ITCM_ADDR_WIDTH) >> 10);
    $display("[tb] program   : %0s", itcm_file);
    $display("[tb] DTCM image: %0s", dtcm_file);
    $display("[tb] timeout %0d cycles, heartbeat every %0d cycles", max_cycles, heartbeat);
`ifndef VERILATOR
    if (dumpwave != 0) begin
      $dumpfile("tb_yolo.vcd");
      $dumpvars(0, tb_yolo);
      $display("[tb] waveform: tb_yolo.vcd");
    end
`endif

    // ------------------------------------------------------------ memory preload (time 0)
    // ITCM is 64 bits wide: pack the byte image into double-words
    for (i = 0; i < `E203_ITCM_RAM_DP*8; i = i + 1) itcm_bytes[i] = 8'h00;
    $readmemh(itcm_file, itcm_bytes);
    for (i = 0; i < `E203_ITCM_RAM_DP; i = i + 1)
      `ITCM_MEM[i] = {itcm_bytes[i*8+7], itcm_bytes[i*8+6], itcm_bytes[i*8+5], itcm_bytes[i*8+4],
                      itcm_bytes[i*8+3], itcm_bytes[i*8+2], itcm_bytes[i*8+1], itcm_bytes[i*8+0]};
    // DTCM: the hex file holds 32-bit words with "@<word index>" lines
    `DTCM_MEM[MBOX_IDX] = 32'h0;                    // mailbox status = running
    $readmemh(dtcm_file, `DTCM_MEM);
    $display("[tb] ITCM[0] = %h, DTCM model info @0x90D00000 = %h (expect 4f4c4f59 'YOLO')",
             `ITCM_MEM[0], `DTCM_MEM[32'h00D0_0000 >> 2]);
  end

  // ---------------------------------------------------------------- UART0 (printf)
  always @(posedge `UART0.CLK)
    if (`UART0.fifo_tx_valid && `UART0.fifo_tx_data != 8'h0d)
      $write("%c", `UART0.fifo_tx_data);

  // ---------------------------------------------------------------- mailbox / heartbeat / timeout
  wire [31:0] mb_status  = `DTCM_MEM[MBOX_IDX + 0];
  wire [31:0] mb_layer   = `DTCM_MEM[MBOX_IDX + 1];
  wire [31:0] mb_bad     = `DTCM_MEM[MBOX_IDX + 2];
  wire [63:0] mb_cycles  = {`DTCM_MEM[MBOX_IDX + 4], `DTCM_MEM[MBOX_IDX + 3]};
  wire [63:0] mb_instret = {`DTCM_MEM[MBOX_IDX + 6], `DTCM_MEM[MBOX_IDX + 5]};
  wire [31:0] mb_ndets   = `DTCM_MEM[MBOX_IDX + 7];

  always @(posedge clk) begin
    if (rst_n && (mb_status == STATUS_PASS || mb_status == STATUS_FAIL)) begin
      $display("");
      $display("==========================================================");
      $display("  E203 YOLO RUN: %s", (mb_status == STATUS_PASS) ? "PASS" : "FAIL");
      $display("  layers finished         : %0d", mb_layer);
      $display("  mismatches              : %0d", mb_bad);
      $display("  detections              : %0d", mb_ndets);
      $display("  measured cycles (mcycle): %0d", mb_cycles);
      $display("  measured instr (minstret): %0d", mb_instret);
      $display("  testbench cycles total  : %0d", cycle);
      $display("==========================================================");
      $finish;
    end
    if (rst_n && heartbeat != 0) begin
      if (hb_left <= 64'd1) begin
        $display("[tb] cycle %0d  pc %08h  layer %0d", cycle, pc, mb_layer);
        hb_left <= heartbeat;
      end else
        hb_left <= hb_left - 64'd1;
    end
    if (cycle >= max_cycles) begin
      $display("");
      $display("[tb] TIMEOUT after %0d cycles (pc %08h, layer %0d). Raise MAX_CYCLES?", cycle, pc, mb_layer);
      $finish;
    end
  end

  // ---------------------------------------------------------------- SoC (as in tb_top.v)
  e203_soc_top u_e203_soc_top(
    .hfextclk(hfclk), .hfxoscen(),
    .lfextclk(lfextclk), .lfxoscen(),
    .io_pads_jtag_TCK_i_ival(1'b0), .io_pads_jtag_TMS_i_ival(1'b0), .io_pads_jtag_TDI_i_ival(1'b0),
    .io_pads_jtag_TDO_o_oval(), .io_pads_jtag_TDO_o_oe(),
    .io_pads_gpioA_i_ival(32'b0), .io_pads_gpioA_o_oval(), .io_pads_gpioA_o_oe(),
    .io_pads_gpioB_i_ival(32'b0), .io_pads_gpioB_o_oval(), .io_pads_gpioB_o_oe(),
    .io_pads_qspi0_sck_o_oval(), .io_pads_qspi0_cs_0_o_oval(),
    .io_pads_qspi0_dq_0_i_ival(1'b1), .io_pads_qspi0_dq_0_o_oval(), .io_pads_qspi0_dq_0_o_oe(),
    .io_pads_qspi0_dq_1_i_ival(1'b1), .io_pads_qspi0_dq_1_o_oval(), .io_pads_qspi0_dq_1_o_oe(),
    .io_pads_qspi0_dq_2_i_ival(1'b1), .io_pads_qspi0_dq_2_o_oval(), .io_pads_qspi0_dq_2_o_oe(),
    .io_pads_qspi0_dq_3_i_ival(1'b1), .io_pads_qspi0_dq_3_o_oval(), .io_pads_qspi0_dq_3_o_oe(),
    .io_pads_aon_erst_n_i_ival(rst_n),          // the real reset, active low
    .io_pads_aon_pmu_dwakeup_n_i_ival(1'b1),
    .io_pads_aon_pmu_vddpaden_o_oval(), .io_pads_aon_pmu_padrst_o_oval(),
    .io_pads_bootrom_n_i_ival(1'b0),            // boot from ROM -> jumps to ITCM 0x8000_0000
    .io_pads_dbgmode0_n_i_ival(1'b1), .io_pads_dbgmode1_n_i_ival(1'b1), .io_pads_dbgmode2_n_i_ival(1'b1)
  );

endmodule
