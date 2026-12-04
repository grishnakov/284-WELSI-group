# pcie/server: welsi-vfu, the vfio-user server around the device model.
# Runs inside the welsi-pcie-qemu image (libvfio-user is in /usr/local); from the host use
# `make -C pcie server`.
#
# Two builds of the same server:
#   pcie/build/server/welsi-vfu-stub  linked with stub_dev.c (behavioural stand-in)
#   pcie/build/server/welsi-vfu-real  linked with pcie/build/sim/libwelsidev.so (or .a)
# and pcie/build/server/welsi-vfu -> the default, WELSI_DEV=real|stub (real when the
# library exists).
ROOT    := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/..)
SRC     := $(ROOT)/server
BUILD   := $(ROOT)/build/server
SIM     := $(ROOT)/build/sim
VFU     ?= /usr/local
CC      ?= gcc
CFLAGS  ?= -O2 -g
CFLAGS  += -Wall -Wextra -I$(ROOT)/include -I$(VFU)/include/vfio-user
LDVFU   := -L$(VFU)/lib -Wl,-rpath,$(VFU)/lib -lvfio-user
HDRS    := $(wildcard $(ROOT)/include/*.h)

REAL_SO := $(wildcard $(SIM)/libwelsidev.so)
REAL_A  := $(wildcard $(SIM)/libwelsidev.a)
HAVE_REAL := $(if $(REAL_SO)$(REAL_A),1,)
WELSI_DEV ?= $(if $(HAVE_REAL),real,stub)

TARGETS := $(BUILD)/welsi-vfu-stub $(if $(HAVE_REAL),$(BUILD)/welsi-vfu-real)

all: $(TARGETS) $(BUILD)/welsi-vfu

$(BUILD)/welsi-vfu.o: $(SRC)/welsi-vfu.c $(HDRS)
	mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -c -o $@ $<

$(BUILD)/stub_dev.o: $(SRC)/stub_dev.c $(HDRS)
	mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -c -o $@ $<

$(BUILD)/welsi-vfu-stub: $(BUILD)/welsi-vfu.o $(BUILD)/stub_dev.o
	$(CC) -o $@ $^ $(LDVFU)

ifneq ($(REAL_SO),)
# shared library: found next to the binary's build tree at run time
$(BUILD)/welsi-vfu-real: $(BUILD)/welsi-vfu.o $(REAL_SO)
	$(CC) -o $@ $(BUILD)/welsi-vfu.o -L$(SIM) -Wl,-rpath,'$$ORIGIN/../sim' -lwelsidev $(LDVFU)
else ifneq ($(REAL_A),)
$(BUILD)/welsi-vfu-real: $(BUILD)/welsi-vfu.o $(REAL_A)
	g++ -o $@ $(BUILD)/welsi-vfu.o $(REAL_A) $(LDVFU) -lpthread
endif

# the default binary follows WELSI_DEV; re-evaluated on every make
$(BUILD)/welsi-vfu: $(BUILD)/welsi-vfu-$(WELSI_DEV) FORCE
	ln -sfn welsi-vfu-$(WELSI_DEV) $@

clean:
	rm -rf $(BUILD)

FORCE:
.PHONY: all clean FORCE
