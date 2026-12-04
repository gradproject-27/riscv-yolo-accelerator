# YOLOv3-tiny INT8 engine on the Hummingbird E203 with a 16 MiB DTCM.
# Built with the Hummingbird SDK, run on the copied E203 RTL (hardware/e203_yolo) by
# verification/e203_yolo_sim/run_verilator.sh (or run_questa.sh / run.sh).  Full guide: README.md here.
#
#   make                 build e203_yolo.elf/.verilog/.dump + the DTCM image (MODE=smoke)
#   make sim             build and run on the E203 RTL (SIM=verilator by default)
#   make host            build and run the same program on the PC (fast functional check)
#   make MODE=full ...   the whole network instead of the smoke slice
#   make MODE=profile .. estimate the full-network cycle count (every layer, scaled slices)
#   make distclean       remove every build output (make clean = SDK objects only)
#
# Variables (all optional):
#   MODE=smoke|profile|full  smoke = layer 0, SMOKE_OC channels x SMOKE_ROWS rows (default)
#   SIM=verilator|questa|icarus  RTL simulator for make sim (same testbench, same results)
#   SMOKE_OC=1 SMOKE_ROWS=2  PROF_OC=1 PROF_ROWS=4
#   RUN=python_int8_dog  which folder of software/reference/results/ holds the model + golden data
#   HBIRD_SDK_ROOT=~/hbird-sdk, and riscv-nuclei-elf-gcc (Nuclei 2020.08) must be on PATH

TARGET = e203_yolo

REPO           := $(abspath $(CURDIR)/../..)
HBIRD_SDK_ROOT ?= $(HOME)/hbird-sdk
RUN            ?= python_int8_dog
MODEL          ?= $(REPO)/software/reference/results/$(RUN)/model
GOLDEN         ?= $(REPO)/software/reference/results/$(RUN)/int8
MODE           ?= smoke
SMOKE_OC       ?= 1
SMOKE_ROWS     ?= 2
PROF_OC        ?= 1
PROF_ROWS      ?= 4
SIM            ?= verilator
BUILD          := $(CURDIR)/build
SIM_DIR        := $(REPO)/verification/e203_yolo_sim

ifeq ($(MODE),smoke)
MODE_FLAGS := -DYOLO_RUN_LAYERS=1 -DYOLO_LIMIT_OC=$(SMOKE_OC) -DYOLO_LIMIT_ROWS=$(SMOKE_ROWS)
else ifeq ($(MODE),profile)
MODE_FLAGS := -DYOLO_PROFILE -DYOLO_LIMIT_OC=$(PROF_OC) -DYOLO_LIMIT_ROWS=$(PROF_ROWS)
else ifeq ($(MODE),full)
MODE_FLAGS :=
else
$(error MODE must be smoke, profile or full)
endif

ifeq ($(SIM),verilator)
SIM_SCRIPT := $(SIM_DIR)/run_verilator.sh
else ifeq ($(SIM),questa)
SIM_SCRIPT := $(SIM_DIR)/run_questa.sh
else ifeq ($(SIM),icarus)
SIM_SCRIPT := $(SIM_DIR)/run.sh
else
$(error SIM must be verilator, questa or icarus)
endif

# ---- Hummingbird SDK settings (same as software/e203_baremetal/conv2d_sim)
SRCDIRS  = . engine
INCDIRS  = . engine $(MODEL) $(BUILD)
SOC      = hbirdv2
BOARD    = ddr200t
DOWNLOAD = ilm
SIMU     = rtl
LINKER_SCRIPT := $(CURDIR)/e203_yolo_ilm.ld
COMMON_FLAGS  := -O2 $(MODE_FLAGS)

# generated headers + a stamp that forces a rebuild when MODE/SMOKE_* change
MODE_STAMP := $(BUILD)/mode_$(MODE)_$(SMOKE_OC)_$(SMOKE_ROWS)_$(PROF_OC)_$(PROF_ROWS).stamp
GEN        := $(BUILD)/decode_tables.h $(BUILD)/expected.h $(MODE_STAMP)
LINK_PREREQS := $(GEN)

.DEFAULT_GOAL := image

include $(HBIRD_SDK_ROOT)/Build/Makefile.base

$(MODE_STAMP):
	mkdir -p $(BUILD)
	rm -f $(BUILD)/mode_*.stamp
	touch $@

$(BUILD)/decode_tables.h: $(MODEL)/layers.json $(REPO)/software/c_inference/tools/gen_decode_tables.py
	mkdir -p $(BUILD)
	python3 $(REPO)/software/c_inference/tools/gen_decode_tables.py $(MODEL)/layers.json $@

$(BUILD)/expected.h $(BUILD)/dtcm_model.hex $(BUILD)/dtcm_model.bin &: tools/make_dtcm_image.py memmap.h \
		$(MODEL)/weights_q.bin $(MODEL)/bias_i32.bin $(GOLDEN)/input.bin $(MODE_STAMP)
	python3 tools/make_dtcm_image.py --model $(MODEL) --int8 $(GOLDEN) --out $(BUILD) \
		--smoke-oc $(SMOKE_OC) --smoke-rows $(SMOKE_ROWS)

# program image for the ITCM (.verilog) + DTCM image (.hex), then sizes
image: dasm $(BUILD)/dtcm_model.hex
	@$(SIZE) $(TARGET).elf

sim: image
	$(SIM_SCRIPT) $(CURDIR)/$(TARGET).verilog $(BUILD)/dtcm_model.hex

# the same main.c + engine on the PC; the 16 MiB DTCM is a static array
host: $(GEN) $(BUILD)/dtcm_model.bin
	gcc -O2 -std=c99 -Wall -Wextra -DYOLO_HOST $(MODE_FLAGS) -I. -Iengine -I$(MODEL) -I$(BUILD) \
		main.c engine/yolo_int8.c engine/yolo_decode.c -o $(BUILD)/host_$(TARGET)
	$(BUILD)/host_$(TARGET) $(BUILD)/dtcm_model.bin | tee $(BUILD)/host_$(MODE).log

distclean: clean
	rm -rf $(BUILD) $(TARGET).elf $(TARGET).verilog $(TARGET).dump $(TARGET).dasm \
		$(TARGET).hex $(TARGET).map

.PHONY: image sim host distclean
