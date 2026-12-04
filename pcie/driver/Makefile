# pcie/driver: the welsi.ko module and the welsi-run tool, built against the guest kernel.
# Runs inside the welsi-pcie-qemu image (it has the guest kernel's headers, see
# /etc/welsi-kver); from the host use `make -C pcie driver`.
# Outputs: pcie/build/driver/{welsi.ko,welsi-run}
ROOT  := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/..)
SRC   := $(ROOT)/driver
BUILD := $(ROOT)/build/driver
KVER  ?= $(shell cat /etc/welsi-kver 2>/dev/null)
KDIR  ?= /lib/modules/$(KVER)/build
CC    ?= gcc
HDRS  := $(wildcard $(ROOT)/include/*.h)

all: module tools

module: $(BUILD)/welsi.ko
tools: $(BUILD)/welsi-run

$(BUILD)/welsi.ko: $(SRC)/welsi.c $(SRC)/Kbuild $(HDRS)
	@test -n "$(KVER)" -a -d "$(KDIR)" || { echo "no kernel headers ($(KDIR)); build inside welsi-pcie-qemu" >&2; exit 1; }
	mkdir -p $(BUILD)/kmod
	cp $(SRC)/welsi.c $(SRC)/Kbuild $(BUILD)/kmod/
	$(MAKE) -C $(KDIR) M=$(BUILD)/kmod WELSI_INC=$(ROOT)/include W=1 modules
	cp $(BUILD)/kmod/welsi.ko $@

$(BUILD)/welsi-run: $(SRC)/tools/welsi-run.c $(HDRS)
	mkdir -p $(BUILD)
	$(CC) -O2 -g -Wall -Wextra -I$(ROOT)/include -o $@ $<

clean:
	rm -rf $(BUILD)

.PHONY: all module tools clean
