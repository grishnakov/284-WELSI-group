# pcie/sim : Verilator model of the WELSI PCIe device (pcie/rtl/welsi_dev_top.v).
#
#   make -C pcie/sim lib       libwelsidev.so (psum_bw 24), libwelsidev.a, libwelsidev16.so
#   make -C pcie/sim all       lib + welsi-play + the device test program
#   make -C pcie/sim regress   every regression / example / compiled-model program on the
#                              device, through registers and DMA, + Icarus cross-check
#   make -C pcie/sim test      device behaviour tests (jobs, errors, interrupts, reset)
#   make -C pcie/sim lint      verilator --lint-only -Wall and iverilog -g2001 on pcie/rtl
#   make -C pcie/sim clean
#
# Outputs go to pcie/build/sim/. Without `verilator` on PATH the build targets run
# themselves inside the welsi-pcie-sim image (pcie/docker/sim.Dockerfile, built on first
# use) as the calling user, with the worktree mounted at the same path. Inside a container
# that has verilator, they run directly. regress and test run on the host (they need
# Python with numpy and torch for the program generators, and iverilog), after building.

SIM   := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
ROOT  := $(abspath $(SIM)/../..)
HWRTL := $(ROOT)/hardware/rtl
RTL   := $(ROOT)/pcie/rtl
INC   := $(ROOT)/pcie/include
B     := $(ROOT)/pcie/build/sim
IMAGE ?= welsi-pcie-sim
VERILATOR ?= verilator
CXX   ?= g++

# Python with numpy (gen_video.py) and torch (compile_model.py), used as an interpreter only.
VENV_PY := $(abspath $(ROOT)/../284-WELSI/software/.venv/bin/python)
PY    ?= $(if $(wildcard $(VENV_PY)),$(VENV_PY),python3)
DATA  ?= $(abspath $(ROOT)/../284-WELSI/software/data)
JOBS  ?= $(shell nproc 2>/dev/null || echo 4)

RTL_TOP := $(RTL)/welsi_dev_top.v $(RTL)/welsi_icg.v $(RTL)/welsi_fifo.v
RTL_HW  := $(HWRTL)/corelet.v $(HWRTL)/mode_ctrl.v \
           $(wildcard $(HWRTL)/array/*.v $(HWRTL)/buffers/*.v $(HWRTL)/sfu/*.v $(HWRTL)/memory/*.v)
RTL_SRC := $(RTL_TOP) $(RTL_HW)
RTL_DEP := $(RTL_SRC) $(RTL)/welsi_regs.vh $(HWRTL)/core_defs.vh $(RTL)/lint.vlt
HDRS    := $(wildcard $(INC)/*.h)

HAVE_VERILATOR := $(shell command -v $(VERILATOR) 2>/dev/null)
BUILD_TARGETS  := lib all play testbin lint-verilator

.PHONY: lib all play testbin lint lint-verilator lint-iverilog regress test image clean

ifeq ($(HAVE_VERILATOR),)
# ------------------------------------------------------------------ host: via docker
$(BUILD_TARGETS): image
	docker run --rm --user $$(id -u):$$(id -g) -v $(ROOT):$(ROOT) -w $(ROOT) $(IMAGE) \
	  make --no-print-directory -C pcie/sim $@

image:
	@docker image inspect $(IMAGE) >/dev/null 2>&1 || \
	  docker build -t $(IMAGE) -f $(ROOT)/pcie/docker/sim.Dockerfile $(ROOT)/pcie/docker

else
# ------------------------------------------------------------------ verilator on PATH
VROOT    := $(shell $(VERILATOR) --getenv VERILATOR_ROOT)
VDEFS    := -DVM_COVERAGE=0 -DVM_SC=0 -DVM_TRACE=0 -DVM_TRACE_FST=0 -DVM_TRACE_VCD=0
CXXFLAGS := -std=c++17 -O2 -fPIC -Wall -I$(INC) -I$(SIM) -I$(VROOT)/include -I$(VROOT)/include/vltstd $(VDEFS)
LDLIBS   := -pthread
O        := $(B)/obj

lib: $(B)/libwelsidev.so $(B)/libwelsidev.a $(B)/libwelsidev16.so
play: $(B)/welsi-play
testbin: $(B)/test_dev $(B)/welsi-dlcheck
all: lib play testbin

# verilate + compile one build of the top: $(B)/v<bw>/Vwelsi<bw>__ALL.a, libverilated.a
define VMODEL
$(B)/v$(1)/Vwelsi$(1)__ALL.a: $(RTL_DEP)
	rm -rf $(B)/v$(1)
	$(VERILATOR) --cc --build -j 0 --prefix Vwelsi$(1) -Mdir $(B)/v$(1) \
	  --top-module welsi_dev_top -Gpsum_bw=$(1) -I$(HWRTL) -I$(RTL) -O3 --x-assign fast \
	  -CFLAGS "-fPIC" -MAKEFLAGS "OPT_FAST=-O2 OPT_SLOW=-O1 OPT_GLOBAL=-O2" \
	  $(RTL)/lint.vlt $(RTL_SRC)
$(B)/v$(1)/libverilated.a: $(B)/v$(1)/Vwelsi$(1)__ALL.a
$(O)/model$(1).o: $(SIM)/model.cpp $(SIM)/dev_model.h $(SIM)/link_model.h $(HDRS) $(B)/v$(1)/Vwelsi$(1)__ALL.a | $(O)
	$(CXX) $(CXXFLAGS) -I$(B)/v$(1) -DWELSI_VTOP=Vwelsi$(1) '-DWELSI_VTOP_H="Vwelsi$(1).h"' \
	  -DWELSI_MAKE=welsi_make_dev$(1) -DWELSI_BW=$(1) -c $$< -o $$@
endef
$(eval $(call VMODEL,24))
$(eval $(call VMODEL,16))

VLIB := $(B)/v24/libverilated.a

$(O):
	mkdir -p $@

$(O)/api24.o: $(SIM)/welsi_dev.cpp $(SIM)/dev_model.h $(SIM)/link_model.h $(HDRS) | $(O)
	$(CXX) $(CXXFLAGS) -DWELSI_HAVE_24 -DWELSI_DEFAULT_BW=24 -c $< -o $@
$(O)/api16.o: $(SIM)/welsi_dev.cpp $(SIM)/dev_model.h $(SIM)/link_model.h $(HDRS) | $(O)
	$(CXX) $(CXXFLAGS) -DWELSI_HAVE_16 -DWELSI_DEFAULT_BW=16 -c $< -o $@
$(O)/api_all.o: $(SIM)/welsi_dev.cpp $(SIM)/dev_model.h $(SIM)/link_model.h $(HDRS) | $(O)
	$(CXX) $(CXXFLAGS) -DWELSI_HAVE_24 -DWELSI_HAVE_16 -DWELSI_DEFAULT_BW=24 -c $< -o $@
$(O)/%.o: $(SIM)/%.cpp $(SIM)/dev_model.h $(SIM)/link_model.h $(HDRS) | $(O)
	$(CXX) $(CXXFLAGS) -c $< -o $@

SOFLAGS := -shared -Wl,--version-script=$(SIM)/exports.map -Wl,--no-undefined -Wl,--as-needed -static-libgcc

$(B)/libwelsidev.so: $(O)/api24.o $(O)/model24.o $(B)/v24/Vwelsi24__ALL.a $(VLIB) $(SIM)/exports.map
	$(CXX) $(SOFLAGS) -o $@ $(O)/api24.o $(O)/model24.o $(B)/v24/Vwelsi24__ALL.a $(VLIB) $(LDLIBS)
$(B)/libwelsidev16.so: $(O)/api16.o $(O)/model16.o $(B)/v16/Vwelsi16__ALL.a $(VLIB) $(SIM)/exports.map
	$(CXX) $(SOFLAGS) -o $@ $(O)/api16.o $(O)/model16.o $(B)/v16/Vwelsi16__ALL.a $(VLIB) $(LDLIBS)

# static: the same objects as libwelsidev.so (psum_bw 24), all -fPIC, one archive.
# Link with -lstdc++ -pthread (or with g++).
$(B)/libwelsidev.a: $(O)/api24.o $(O)/model24.o $(B)/v24/Vwelsi24__ALL.a $(VLIB)
	rm -f $@
	printf 'create %s\naddmod %s\naddmod %s\naddlib %s\naddlib %s\nsave\nend\n' \
	  $@ $(O)/api24.o $(O)/model24.o $(B)/v24/Vwelsi24__ALL.a $(VLIB) | ar -M
	ranlib $@

ALL_MODELS := $(O)/api_all.o $(O)/model24.o $(O)/model16.o \
              $(B)/v24/Vwelsi24__ALL.a $(B)/v16/Vwelsi16__ALL.a $(VLIB)

$(B)/welsi-play: $(O)/welsi_play.o $(ALL_MODELS)
	$(CXX) -o $@ $(O)/welsi_play.o $(ALL_MODELS) $(LDLIBS)
$(B)/test_dev: $(O)/test_dev.o $(ALL_MODELS)
	$(CXX) -o $@ $(O)/test_dev.o $(ALL_MODELS) $(LDLIBS)
$(B)/welsi-dlcheck: $(SIM)/dlcheck.c $(HDRS) | $(O)
	$(CC) -O2 -Wall -I$(INC) -o $@ $< -ldl

lint-verilator:
	$(VERILATOR) --lint-only -Wall -I$(HWRTL) -I$(RTL) --top-module welsi_dev_top \
	  $(RTL)/lint.vlt $(RTL_SRC)
	$(VERILATOR) --lint-only -Wall -I$(HWRTL) -I$(RTL) --top-module welsi_dev_top -Gpsum_bw=16 \
	  $(RTL)/lint.vlt $(RTL_SRC)
	@echo "lint-verilator: clean (psum_bw 24 and 16)"
endif

# ------------------------------------------------------------------ anywhere
lint: lint-verilator lint-iverilog

lint-iverilog:
	@mkdir -p $(B)
	iverilog -g2001 -Wall -Wno-timescale -I$(HWRTL) -I$(RTL) -s welsi_dev_top \
	  -o $(B)/welsi_dev_top.vvp $(RTL_SRC)
	iverilog -g2001 -Wall -Wno-timescale -I$(HWRTL) -I$(RTL) -s welsi_dev_top \
	  -Pwelsi_dev_top.psum_bw=16 -o $(B)/welsi_dev_top16.vvp $(RTL_SRC)
	@echo "lint-iverilog: welsi_dev_top compiles with iverilog -g2001 (psum_bw 24 and 16)"

regress: all
	PY="$(PY)" DATA="$(DATA)" JOBS="$(JOBS)" bash $(SIM)/regress.sh

test: all
	PY="$(PY)" bash $(SIM)/test.sh

clean:
	rm -rf $(B)
