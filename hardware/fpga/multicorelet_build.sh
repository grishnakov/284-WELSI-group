#!/usr/bin/env bash
# Generate and build a multicorelet project in the background.
#   multicorelet_build.sh N OUTDIR [--define WELSI_OFIFO_RAM=1] [--param inst_per_core=1] [--period 12.500]
# Runs: quartus_sh --flow compile multicorelet && quartus_pow multicorelet under nohup.
# Log: OUTDIR/build.log; wall time: OUTDIR/build.time; done marker: OUTDIR/build.done
# (contains the exit status). Set MAP_ONLY=1 to run synthesis (quartus_map) only.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
N="$1"; OUT="$2"; shift 2
QBIN="${QUARTUS_BIN:-$HOME/intelFPGA_lite/19.1/quartus/bin}"
python3 "$HERE/multicorelet_gen.py" "$N" "$OUT" "$@"
cd "$OUT"
rm -f build.done
if [ "${MAP_ONLY:-0}" = 1 ]; then
  STEPS="quartus_map multicorelet"
else
  STEPS="quartus_sh --flow compile multicorelet && quartus_pow multicorelet"
fi
nohup bash -c "export PATH=\"$QBIN:\$PATH\"; s=\$(date +%s); ($STEPS); rc=\$?; \
  echo \$(( \$(date +%s) - s )) > build.time; echo \$rc > build.done" > build.log 2>&1 &
echo "started in $OUT (pid $!), log $OUT/build.log"
