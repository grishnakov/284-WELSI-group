# WELSI hardware: Icarus Verilog targets. Run from hardware/.
#
#   make compile        elaborate every top (course testbench, players, all unit tbs)
#   make units          run every unit testbench and print a PASS/FAIL/TODO table
#   make unit T=sfu_tb  run one unit testbench (waveform in build/sfu_tb/)
#   make core           run the course testbench against the files in vectors/ (VECTORS=dir to override)
#   make core-tiled     run the channel-tiled testbench (16 in / 16 out as 2 x 2 tiles, psum_bw 16)
#                       against vectors_c16/ (VECTORS_T=dir to override)
#   make prog DIR=path  run the single-core program player in DIR
#   make mprog DIR=path run the two-core program player in DIR
#   make nprog DIR=path NCORE=n  run the N-core shared-control player (ncore_top, tb/ncore_prog_tb.v)
#                       in DIR (program.txt / expect.txt from tools/ncore_merge.py; docs/multicore.md)
#   make ncore-regress  merge, play and digest-compare a small 2- and 4-core program (no trained model)
#   make nprog-fast DIR=path NCORE=n NPSUM=24  the same N-core program on a Verilator build
#                       (tb/ncore_vtop.v + tb/ncore_vplay.cpp; inside the welsi-pcie-sim image when
#                       verilator is not on PATH; build in $(BUILD)/vnprog_*; OFIFO_RAM, INFIFO_RAM,
#                       INFIFO_RAM_HEAD and PE_FUSED pass through)
#   make vectors        regenerate vectors/ with tools/gen_vectors.py (needs numpy, PY=...)
#   make regress        assemble and play every program in regress/ (real RTL, STUBS=none, by default)
#   make regress-static the same programs assembled with --static (no WAIT bits) and played
#                       with +static, which fails any program too short (build/regress_static/)
#   make regress-static REARM=1  also the opt-in `rearm` lines: programs assembled with --rearm
#                       for a weight re-arm core, played on a -DWEIGHT_REARM=1 build
#   make limits         the tight static placement moved one cycle tighter at each limit:
#                       every such run must fail on the RTL, every normal run pass (build/limits/)
#   make course-units   run l0_tb and sram_tb from tb/unit/course_data/ (both are also in make units)
#   make sram-widths    run sram_tb at each width in SRAM_WIDTHS (default 32 128 192; part of make units)
#   make pending        list every PENDING(<owner>) marker, fail on a malformed one, and write the
#                       table to docs/partC_pending.md (a local file, not committed)
#   make clean
#
# Extra iverilog flags, e.g. a wider psum:  make prog DIR=... DEFS="-DPSUM_BW=24"
#
# Experiment (not the graded configuration): OFIFO_RAM=1 builds every target with the
# OFIFO storage in block RAM (`define WELSI_OFIFO_RAM, see fpga/README.md), e.g.
#   make regress OFIFO_RAM=1
# INFIFO_RAM=1 does the same for the L0 and IFIFO storage (`define WELSI_INFIFO_RAM);
# the two are independent, e.g. make core OFIFO_RAM=1 INFIFO_RAM=1 for all three FIFOs.
# Both are passed on to the sub-makes of regress, regress-static and limits.
# INFIFO_RAM_HEAD=1 (with INFIFO_RAM=1) keeps a registered head in front of that RAM
# (`define WELSI_INFIFO_RAM_HEAD).
# PE_FUSED=1 or 2 builds every PE with the fused WS/OS datapath (`define WELSI_PE_FUSED=<1|2>,
# mac_tile.v, interfaces.md 5); 0 (default) is the split datapath. Ports and cycles are the
# same; tb/unit/pe_fused_eq_tb.v (make units) compares all three. Passed on like OFIFO_RAM.
#
# Simulation stand-ins (sim/stubs/) replace unfinished modules without touching
# corelet.v. STUBS is a comma list, `all` or `none` (default):
#   make core STUBS=all
#   make core STUBS=l0,ofifo,sfu
# With any stub in the build, testbenches print "RESULT VALID AGAINST STUBS: <list>".

IVERILOG ?= iverilog
VVP      ?= vvp
PY       ?= python3
BUILD    ?= build
DEFS     ?=
OFIFO_RAM ?= 0
INFIFO_RAM ?= 0
INFIFO_RAM_HEAD ?= 0
PE_FUSED ?= 0
PLUSARGS ?=
STUBS    ?= none
VECTORS  ?= vectors
VECTORS_T ?= vectors_c16
VVP_ARGS ?=
FULL_VIDEO ?= 0
REARM ?= 0

comma := ,
empty :=
space := $(empty) $(empty)

# Stub name -> the rtl/ file it replaces.
STUB_NAMES     := l0 ofifo ififo sfu sram_w2048
stub_rtl_l0         := rtl/buffers/l0.v
stub_rtl_ofifo      := rtl/buffers/ofifo.v
stub_rtl_ififo      := rtl/buffers/ififo.v
stub_rtl_sfu        := rtl/sfu/sfu.v
stub_rtl_sram_w2048 := rtl/memory/sram_w2048.v

STUBS_SEL := $(filter-out none,$(subst $(comma),$(space),$(STUBS)))
ifneq ($(filter all,$(STUBS_SEL)),)
  STUBS_SEL := $(STUB_NAMES)
endif
STUBS_BAD := $(filter-out $(STUB_NAMES),$(STUBS_SEL))
ifneq ($(STUBS_BAD),)
  $(error unknown STUBS entry: $(STUBS_BAD). Valid: $(STUB_NAMES) all none)
endif

STUB_REPLACED := $(foreach s,$(STUBS_SEL),$(stub_rtl_$(s)))
STUB_SRC      := $(foreach s,$(STUBS_SEL),sim/stubs/$(s).v)
ifneq ($(strip $(STUBS_SEL)),)
  STUB_DEF := -DSTUBS_LIST=\"$(subst $(space),$(comma),$(strip $(STUBS_SEL)))\"
endif

ifeq ($(filter 0 1 2,$(PE_FUSED)),)
  $(error PE_FUSED must be 0, 1 or 2 (got '$(PE_FUSED)'))
endif
# Verilog-2001 only: the same subset Quartus Prime 19.1 accepts for corelet.v.
RAM_DEF  := $(if $(filter 1,$(OFIFO_RAM)),-DWELSI_OFIFO_RAM) $(if $(filter 1,$(INFIFO_RAM)),-DWELSI_INFIFO_RAM) $(if $(filter 1,$(INFIFO_RAM_HEAD)),-DWELSI_INFIFO_RAM_HEAD)
PE_DEF   := $(if $(filter 1 2,$(PE_FUSED)),-DWELSI_PE_FUSED=$(PE_FUSED))
IVFLAGS  := -g2001 -Wall -Wno-timescale -I rtl -I tb $(STUB_DEF) $(RAM_DEF) $(PE_DEF) $(DEFS)

RTL := $(filter-out $(STUB_REPLACED),$(wildcard rtl/*.v) $(wildcard rtl/*/*.v)) $(STUB_SRC)

# Unit testbenches that are self-checking. The two course testbenches
# l0_tb and sram_tb are Part D's self-checking testbenches (not the course originals);
# `make course-units` runs just those two, and make units runs sram_tb at SRAM_WIDTHS.
UNIT_TBS := mac_tile_tb mac_array_tb sfu_tb sfu_requant_tb \
            ififo_tb ofifo_tb fifo_ramhead_eq_tb pe_fused_eq_tb mode_ctrl_tb corelet_tb \
            l0_tb sram_tb
SYS_TBS  := core_tb core_tiled_tb core_prog_tb multicore_tb ncore_prog_tb

# Widths swept by sram_tb: 32 = xmem, 128/192 = psum variants.
SRAM_WIDTHS ?= 32 128 192

BUILD_ABS := $(abspath $(BUILD))

.PHONY: compile units unit sram-widths core core-tiled prog mprog nprog nprog-fast nprog-fast-in ncore-regress vectors regress regress-static limits course-units pending clean

$(BUILD_ABS):
	@mkdir -p $@

compile: | $(BUILD_ABS)
	@for t in $(SYS_TBS); do \
	  echo "== $$t"; \
	  $(IVERILOG) $(IVFLAGS) -s $$t -o $(BUILD_ABS)/$$t.vvp tb/$$t.v $(RTL) || exit 1; \
	done
	@for t in $(UNIT_TBS); do \
	  echo "== $$t"; \
	  $(IVERILOG) $(IVFLAGS) -s $$t -o $(BUILD_ABS)/$$t.vvp tb/unit/$$t.v $(RTL) || exit 1; \
	done
	@echo "compile: all tops elaborate"

unit: | $(BUILD_ABS)
	@test -n "$(T)" || (echo "usage: make unit T=<testbench name>"; exit 1)
	@mkdir -p $(BUILD_ABS)/$(T)
	$(IVERILOG) $(IVFLAGS) -s $(T) -o $(BUILD_ABS)/$(T)/$(T).vvp tb/unit/$(T).v $(RTL)
	cd $(BUILD_ABS)/$(T) && $(VVP) $(T).vvp

units: | $(BUILD_ABS)
	@for t in $(filter-out sram_tb,$(UNIT_TBS)); do \
	  mkdir -p $(BUILD_ABS)/$$t; \
	  $(IVERILOG) $(IVFLAGS) -s $$t -o $(BUILD_ABS)/$$t/$$t.vvp tb/unit/$$t.v $(RTL) || exit 1; \
	  (cd $(BUILD_ABS)/$$t && $(VVP) $$t.vvp > run.log 2>&1); \
	  r=`grep -o -m1 'TB_PASS\|TB_FAIL\|TB_TODO' $(BUILD_ABS)/$$t/run.log`; \
	  printf '%-18s %s\n' $$t "$${r:-NO_RESULT}"; \
	done
	@$(MAKE) --no-print-directory sram-widths

sram-widths: | $(BUILD_ABS)
	@for w in $(SRAM_WIDTHS); do \
	  d=$(BUILD_ABS)/sram_tb_w$$w; \
	  mkdir -p $$d; \
	  $(IVERILOG) $(IVFLAGS) -DSRAM_WIDTH=$$w -s sram_tb \
	    -o $$d/sram_tb.vvp tb/unit/sram_tb.v $(RTL) || exit 1; \
	  (cd $$d && $(VVP) sram_tb.vvp > run.log 2>&1); \
	  r=`grep -o -m1 'TB_PASS\|TB_FAIL\|TB_TODO' $$d/run.log`; \
	  printf '%-18s %s\n' "sram_tb(w=$$w)" "$${r:-NO_RESULT}"; \
	done

core: | $(BUILD_ABS)
	$(IVERILOG) $(IVFLAGS) -s core_tb -o $(BUILD_ABS)/core_tb.vvp tb/core_tb.v $(RTL)
	cd $(VECTORS) && $(VVP) $(BUILD_ABS)/core_tb.vvp

# Channel tiling alpha: the 16 -> 16 layer as 4 tiles on the unchanged core (WS).
# The vector lanes and pmem are 16-bit psums, so PSUM_BW is pinned to 16.
core-tiled: | $(BUILD_ABS)
	$(IVERILOG) $(IVFLAGS) -DPSUM_BW=16 -s core_tiled_tb -o $(BUILD_ABS)/core_tiled_tb.vvp tb/core_tiled_tb.v $(RTL)
	cd $(VECTORS_T) && $(VVP) $(BUILD_ABS)/core_tiled_tb.vvp $(VVP_ARGS) $(PLUSARGS)

prog: | $(BUILD_ABS)
	@test -n "$(DIR)" || (echo "usage: make prog DIR=<dir with program.txt and expect.txt>"; exit 1)
	$(IVERILOG) $(IVFLAGS) -s core_prog_tb -o $(BUILD_ABS)/core_prog_tb.vvp tb/core_prog_tb.v $(RTL)
	cd $(DIR) && $(VVP) $(BUILD_ABS)/core_prog_tb.vvp $(VVP_ARGS) $(PLUSARGS)

mprog: | $(BUILD_ABS)
	@test -n "$(DIR)" || (echo "usage: make mprog DIR=<dir with program.txt and expect.txt>"; exit 1)
	$(IVERILOG) $(IVFLAGS) -s multicore_tb -o $(BUILD_ABS)/multicore_tb.vvp tb/multicore_tb.v $(RTL)
	cd $(DIR) && $(VVP) $(BUILD_ABS)/multicore_tb.vvp $(VVP_ARGS)

# N cores, one shared control word, one data word per core (rtl/system/ncore_top.v).
NCORE ?= 2
# ncore-regress plays with NSIM: icarus, fast (Verilator) or both (cross-check)
NSIM  ?= icarus
nprog: | $(BUILD_ABS)
	@test -n "$(DIR)" || (echo "usage: make nprog DIR=<dir with program.txt and expect.txt> NCORE=<n>"; exit 1)
	$(IVERILOG) $(IVFLAGS) -DNCORE=$(NCORE) -s ncore_prog_tb -o $(BUILD_ABS)/ncore_prog_tb_n$(NCORE).vvp tb/ncore_prog_tb.v $(RTL)
	cd $(DIR) && $(VVP) $(BUILD_ABS)/ncore_prog_tb_n$(NCORE).vvp $(VVP_ARGS) $(PLUSARGS)

# Verilator twin of nprog (docs/multicore.md "Fast simulation"). NPSUM = psum_bw of the build.
NPSUM     ?= 24
VERILATOR ?= verilator
VIMAGE    ?= welsi-pcie-sim
# parallel g++ jobs of a Verilator build (-j 0 = 20 crashed cc1plus under load)
VJOBS     ?= 6
HAVE_VERILATOR := $(shell command -v $(VERILATOR) 2>/dev/null)
VNAME := vnprog_n$(NCORE)_p$(NPSUM)$(if $(filter 1,$(OFIFO_RAM)),_oram)$(if $(filter 1,$(INFIFO_RAM)),_iram)$(if $(filter 1,$(INFIFO_RAM_HEAD)),_head)$(if $(filter 1 2,$(PE_FUSED)),_pf$(PE_FUSED))
VDIR  := $(BUILD_ABS)/$(VNAME)
VRTL  := $(filter-out $(STUB_REPLACED),$(wildcard rtl/*.v) $(wildcard rtl/*/*.v))
nprog-fast:
	@test -n "$(DIR)" || (echo "usage: make nprog-fast DIR=<dir with program.txt and expect.txt> NCORE=<n> NPSUM=<psum_bw>"; exit 1)
ifeq ($(HAVE_VERILATOR),)
	@mkdir -p $(BUILD_ABS)
	@mkdir -p $(VDIR)
	flock $(VDIR).lock docker run --rm --user $$(id -u):$$(id -g) -v $(CURDIR)/..:$(CURDIR)/.. -v $(BUILD_ABS):$(BUILD_ABS) \
	  -v $(abspath $(DIR)):$(abspath $(DIR)) -w $(CURDIR) $(VIMAGE) \
	  make --no-print-directory nprog-fast-in DIR=$(abspath $(DIR)) NCORE=$(NCORE) NPSUM=$(NPSUM) BUILD=$(BUILD_ABS) \
	  OFIFO_RAM=$(OFIFO_RAM) INFIFO_RAM=$(INFIFO_RAM) INFIFO_RAM_HEAD=$(INFIFO_RAM_HEAD) PE_FUSED=$(PE_FUSED) PLUSARGS="$(PLUSARGS)"
else
	@mkdir -p $(VDIR)
	flock $(VDIR).lock $(MAKE) --no-print-directory nprog-fast-in DIR=$(abspath $(DIR))
endif

nprog-fast-in: $(VDIR)/vplay
	cd $(DIR) && $(VDIR)/vplay $(PLUSARGS)

$(VDIR)/vplay: tb/ncore_vtop.v tb/ncore_vplay.cpp $(VRTL)
	@mkdir -p $(VDIR)
	@$(VERILATOR) --cc --exe --build -O3 -j $(VJOBS) --top-module ncore_vtop -Wno-fatal -Wno-lint -Wno-style \
	  -Gncore=$(NCORE) -Gpsum_bw=$(NPSUM) -I$(CURDIR)/rtl -I$(CURDIR)/tb $(RAM_DEF) $(PE_DEF) \
	  -CFLAGS "-O2 -DNCORE=$(NCORE) -DPSUM_BW=$(NPSUM)" --Mdir $(VDIR) -o vplay \
	  tb/ncore_vtop.v $(CURDIR)/tb/ncore_vplay.cpp $(VRTL) > $(VDIR)/build.log 2>&1 || (tail -30 $(VDIR)/build.log; exit 1)

ncore-regress:
	@$(PY) ../tools/ncore_layer.py --regress --build $(BUILD_ABS)/ncore_regress --sim $(NSIM)

# Random squeezed-layer vectors (seeded). For the real model:
#   make vectors VEC_ARGS="--export model_export"
VEC_ARGS ?= --random
vectors:
	$(PY) ../tools/gen_vectors.py $(VEC_ARGS) --out $(VECTORS)

# Regression programs use real RTL by default; pass STUBS=all to select stand-ins.
regress:
	@bash regress/run.sh "$(STUBS)" "$(PY)" "" "$(FULL_VIDEO)"

regress-static:
	@bash regress/run.sh "$(STUBS)" "$(PY)" static "$(FULL_VIDEO)" "$(REARM)"

limits:
	@bash regress/limits.sh "$(STUBS)" "$(PY)"

course-units: | $(BUILD_ABS)
	@mkdir -p $(BUILD_ABS)/course_units
	$(IVERILOG) $(IVFLAGS) -s l0_tb -o $(BUILD_ABS)/course_units/l0_tb.vvp tb/unit/l0_tb.v $(RTL)
	@# tb/unit/sram_tb.v is Part D's self-checking sram_w2048 test.
	$(IVERILOG) $(IVFLAGS) -s sram_tb -o $(BUILD_ABS)/course_units/sram_tb.vvp tb/unit/sram_tb.v $(RTL)
	cd tb/unit/course_data && $(VVP) $(BUILD_ABS)/course_units/l0_tb.vvp
	cd tb/unit/course_data && $(VVP) $(BUILD_ABS)/course_units/sram_tb.vvp

pending:
	@$(PY) ../tools/check_pending.py --write ../docs/partC_pending.md

clean:
	rm -rf $(BUILD_ABS)
