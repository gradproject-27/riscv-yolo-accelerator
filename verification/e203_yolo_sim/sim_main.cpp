// Verilator driver for tb_yolo.v (E203 with a 16 MiB DTCM).
// Generates the same clocks and reset as the Icarus/QuestaSim testbench:
//   clk      : period 4 time units (one E203 cycle)
//   lfextclk : period 66 time units (low-frequency always-on clock)
//   rst_n    : low for the first 120 time units
// Everything else (preload, UART print, heartbeat, mailbox, timeout) is in tb_yolo.v.
// Plusargs are passed through: ./Vtb_yolo +ITCM=... +DTCM=... +MAX_CYCLES=... +HEARTBEAT=...
#include <cstdint>
#include <cstdio>
#include "Vtb_yolo.h"
#include "verilated.h"

int main(int argc, char **argv)
{
    Verilated::commandArgs(argc, argv);
    Vtb_yolo *top = new Vtb_yolo;

    uint64_t t = 0;                       // time units, same scale as tb_yolo.v under Icarus
    top->clk = 0;
    top->lfextclk = 0;
    top->rst_n = 0;
    top->eval();                          // runs the initial blocks (plusargs, preload)

    while (!Verilated::gotFinish()) {
        t += 2;                           // next clk edge
        top->clk = !top->clk;
        if (t / 33 != (t - 2) / 33)       // lfextclk toggles every 33 time units
            top->lfextclk = !top->lfextclk;
        top->rst_n = (t >= 120);
        top->eval();
    }
    top->final();
    fflush(stdout);
    delete top;
    return 0;
}
