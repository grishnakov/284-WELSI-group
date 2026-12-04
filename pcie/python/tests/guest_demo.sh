#!/bin/bash
# guest_demo.sh : the project's final gate (pcie/docs/device.md 9.3). From the host:
#
#   pcie/python/tests/guest_demo.sh [--data DIR] [--images 0:4] [-- extra guest-run options]
#
# Boots the QEMU guest with the WELSI device (pcie/scripts/guest-run), installs the pure wheel
# pcie/build/python/dist/welsi-*-py3-none-any.whl with pip --no-deps, and runs, through
# /dev/welsi0: welsi.info, the lenet16 and mlp demos on CIFAR-10 test images with check=layer
# (every captured value against compiler.reference.run, logits bit-identical to
# reference.logits), and welsi.play on a compiled program directory. The device is the default
# modelled link (Gen4 x4, 74 MHz; pass e.g. -- --link gen1x1 to change it): the demos print
# the modelled hardware time per image next to the simulation's wall time. Exit status: the guest's.
# Build the wheel first: make -C pcie/python wheel.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
DATA=${W284_CIFAR_ROOT:-$ROOT/software/data}
[ -d "$DATA/cifar-10-batches-py" ] || DATA=$ROOT/../284-WELSI/software/data
IMAGES=0:4
EXTRA=()
while [ $# -gt 0 ]; do
	case "$1" in
	--data) DATA=$2; shift 2 ;;
	--images) IMAGES=$2; shift 2 ;;
	--) shift; EXTRA=("$@"); break ;;
	*) echo "guest_demo.sh: unknown option $1" >&2; exit 2 ;;
	esac
done
[ -d "$DATA/cifar-10-batches-py" ] || { echo "guest_demo.sh: no cifar-10-batches-py in $DATA (--data DIR)" >&2; exit 2; }
WHEEL=$(cd "$ROOT" && ls pcie/build/python/dist/welsi-*-py3-none-any.whl 2>/dev/null | tail -1)
[ -n "$WHEEL" ] || { echo "guest_demo.sh: no wheel; run make -C pcie/python wheel" >&2; exit 2; }
PLAYDIR=pcie/build/sim/regress/model_lenet16_layer

exec "$ROOT/pcie/scripts/guest-run" --data "$DATA" --time "${EXTRA[@]}" -- bash -c "
set -e
cd /tmp
echo '== pip install --no-deps /work/$WHEEL'
python3 -m pip install -q --no-deps --break-system-packages /work/$WHEEL 2>&1 | grep -v 'Running pip as' || true
python3 -c 'import welsi, sys; print(\"welsi from\", welsi.__file__)'
echo '== lspci -vv -d 1234:0284: LnkCap, LnkSta'
lspci -vv -d 1234:0284 | grep -E 'LnkCap:|LnkSta:'
echo '== python3 -m welsi.info'
python3 -m welsi.info
echo '== python3 -m welsi.demo --model lenet16 --images $IMAGES --check layer'
python3 -m welsi.demo --model lenet16 --images $IMAGES --check layer --data /data
echo '== python3 -m welsi.demo --model mlp --images $IMAGES --check layer'
python3 -m welsi.demo --model mlp --images $IMAGES --check layer --data /data
echo '== python3 -m welsi.demo --model bottleneck --images 0:2 --check final'
python3 -m welsi.demo --model bottleneck --images 0:2 --check final --data /data
if [ -f /work/$PLAYDIR/program.txt ]; then
  echo '== python3 -m welsi.play $PLAYDIR'
  python3 -m welsi.play /work/$PLAYDIR
fi
echo '== guest_demo: all passed'
"
