#!/bin/bash
# smoke.sh : in-guest part of `make -C pcie smoke` (run by pcie/scripts/smoke through
# guest-run, cwd /work).
#
#   bash pcie/guest/smoke.sh [--quick] DIR
#
# DIR/manifest has one welsi-run argument list per line (paths relative to DIR); every
# line must exit 0. --quick skips lspci/dmesg/timing/torch (used for the interrupt-mode
# variants).
set -u
QUICK=0
[ "${1:-}" = --quick ] && { QUICK=1; shift; }
DIR=$1
FAIL=0

if [ $QUICK = 0 ]; then
	echo "== lspci -nn -vv -d 1234:0284"
	lspci -nn -vv -d 1234:0284
	echo "== dmesg | grep welsi"
	dmesg | grep -i welsi
fi
echo "== irq mode: $(dmesg | grep -o 'irq mode [A-Za-z-]*' | tail -1), $(dmesg | grep -o 'link [^;]*' | tail -1)"

cd "$DIR" || exit 1
mkdir -p out
while read -r -a ARGS; do
	[ ${#ARGS[@]} -eq 0 ] && continue
	[[ "${ARGS[0]}" == \#* ]] && continue
	echo "== welsi-run ${ARGS[*]}"
	if ! welsi-run "${ARGS[@]}"; then
		echo "FAIL: welsi-run ${ARGS[*]}"
		FAIL=1
	fi
done < manifest

if [ $QUICK = 0 ]; then
	read -r -a FIRST < <(grep -v '^#' manifest | head -1)
	BDF=$(basename "$(readlink /sys/bus/pci/drivers/welsi/0000:*)")
	echo "== function level reset of $BDF through sysfs, then welsi-run ${FIRST[*]}"
	if echo 1 > "/sys/bus/pci/devices/$BDF/reset"; then
		welsi-run -q "${FIRST[@]}" || { echo "FAIL: run after FLR"; FAIL=1; }
	else
		echo "FAIL: FLR"; FAIL=1
	fi
	echo "== round trip of a 1-command job (ioctl -> MMIO -> job -> DMA -> MSI -> wake)"
	welsi-run -q -n 5000 tiny.bin || FAIL=1
	echo "== python3 -c 'import torch, numpy; print(torch.__version__)'"
	python3 -c "import torch, numpy; print(torch.__version__)" || FAIL=1
fi
echo "== smoke $([ $FAIL = 0 ] && echo PASSED || echo FAILED) in $DIR"
exit $FAIL
