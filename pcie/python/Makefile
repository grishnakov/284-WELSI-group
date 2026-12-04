# pcie/python: the welsi wheel. Every output goes to pcie/build/python/.
#
#   make venv         build/test venv (uv, Python 3.12, torch + numpy + pytest; no torchvision, like the guest)
#   make wheel        dist/welsi-<ver>-py3-none-any.whl (pure Python, compiler + checkpoints vendored)
#   make wheel-sim    dist-sim/welsi-<ver>-py3-none-linux_<arch>.whl (also bundles ../build/sim/libwelsidev.so)
#   make test         pytest (SimTransport tests need make -C pcie/sim lib; CIFAR from $W284_CIFAR_ROOT)
#   make test-wheel   install the pure wheel into a fresh venv with pip --no-deps and run it there
#   make test-rtl     the encoded program on the real RTL with Icarus (minutes)
#   make guest        tests/guest_demo.sh: the wheel and the demo inside the QEMU guest
#   make link-table   tools/link_table.py: modelled ms / image per model and PCIe link (README table)
#   make clean
HERE   := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
REPO   := $(abspath $(HERE)/../..)
B      := $(REPO)/pcie/build/python
DIST   := $(B)/dist
VENV   := $(B)/venv
UV     ?= $(shell command -v uv 2>/dev/null || echo $(HOME)/.local/bin/uv)
PYTHON ?= $(if $(wildcard $(VENV)/bin/python),$(VENV)/bin/python,python3)
SIMLIB ?= $(REPO)/pcie/build/sim/libwelsidev.so
PYTEST_ARGS ?=

.PHONY: all venv wheel wheel-sim test test-wheel test-rtl guest link-table clean

all: wheel

venv: $(VENV)/bin/python
$(VENV)/bin/python:
	$(UV) venv -q --python 3.12 $(VENV)
	VIRTUAL_ENV=$(VENV) $(UV) pip install -q torch numpy pytest

wheel:
	python3 $(HERE)/build_wheel.py --out $(DIST)

wheel-sim:
	python3 $(HERE)/build_wheel.py --out $(B)/dist-sim --lib $(SIMLIB)

test:
	cd $(HERE) && $(PYTHON) -m pytest -q --basetemp=$(B)/pytest-tmp $(PYTEST_ARGS) tests

test-wheel: wheel
	rm -rf $(B)/wheel-venv
	$(UV) venv -q --seed --python 3.12 $(B)/wheel-venv
	$(VENV)/bin/python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])" \
	  > $$($(B)/wheel-venv/bin/python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")/torch-numpy.pth
	$(B)/wheel-venv/bin/python -m pip install -q --no-deps $(DIST)/welsi-*-py3-none-any.whl
	cd $(B) && WELSI_DEV_LIB=$(SIMLIB) $(B)/wheel-venv/bin/python -m welsi.info
	cd $(B) && WELSI_TEST_INSTALLED=1 WELSI_DEV_LIB=$(SIMLIB) $(B)/wheel-venv/bin/python -m pytest -q \
	  --basetemp=$(B)/pytest-tmp-wheel -p no:cacheprovider $(HERE)/tests $(PYTEST_ARGS)

test-rtl:
	cd $(HERE) && W284_RTL=1 $(PYTHON) -m pytest -q --basetemp=$(B)/pytest-tmp-rtl tests/test_icarus.py

guest: wheel
	$(HERE)/tests/guest_demo.sh

LINK_CHECK ?= none
link-table:
	WELSI_DEV_LIB=$(SIMLIB) $(PYTHON) $(HERE)/tools/link_table.py --check $(LINK_CHECK) \
	  $(if $(W284_CIFAR_ROOT),--data $(W284_CIFAR_ROOT)) --out $(B)/link_table_$(LINK_CHECK).md

clean:
	rm -rf $(DIST) $(B)/dist-sim $(B)/pytest-tmp* $(B)/wheel-venv $(B)/plat-venv
