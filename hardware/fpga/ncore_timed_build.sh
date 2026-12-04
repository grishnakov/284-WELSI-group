#!/usr/bin/env bash
# Generate and build a ncore_timed project in the background.
#   ncore_timed_build.sh N OUTDIR [--define WELSI_OFIFO_RAM=1] [--param inst_per_core=1] [--period 12.500] [--sfu-store-mcp] [--seed N]
# Runs: quartus_sh --flow compile ncore_timed && quartus_pow ncore_timed under nohup.
# Log: OUTDIR/build.log; wall time: OUTDIR/build.time; done marker: OUTDIR/build.done
# (contains the exit status). Set MAP_ONLY=1 to run synthesis (quartus_map) only.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
N="$1"; OUT="$2"; shift 2
QBIN="${QUARTUS_BIN:-$HOME/intelFPGA_lite/19.1/quartus/bin}"
python3 "$HERE/ncore_timed_gen.py" "$N" "$OUT" "$@"
cd "$OUT"
rm -f build.done
if [ "${MAP_ONLY:-0}" = 1 ]; then
  STEPS="quartus_map ncore_timed"
else
  STEPS="quartus_sh --flow compile ncore_timed && quartus_pow ncore_timed"
fi
nohup bash -c "export PATH=\"$QBIN:\$PATH\"; s=\$(date +%s); ($STEPS); rc=\$?; \
  echo \$(( \$(date +%s) - s )) > build.time; echo \$rc > build.done" > build.log 2>&1 &
echo "started in $OUT (pid $!), log $OUT/build.log"
