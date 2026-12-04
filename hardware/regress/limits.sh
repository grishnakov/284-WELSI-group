#!/usr/bin/env bash
# limits.sh : `make limits` runner.                                    OWNER: Part C
#   bash regress/limits.sh <STUBS> <python>     (run from hardware/)
# Proof that the tight static placement (tools/static_sched.py) is exactly as tight as the RTL
# allows: each program is assembled with --static and played with +static (must PASS), then
# assembled again with one placement limit moved one cycle tighter (assemble_prog.py --slack
# NAME=-1) and played again (must FAIL: a data mismatch, a physical monitor, or mode_err).
# Exits 1 if any normal run fails or any tightened run passes.
set -u
STUBS=${1:-none}
PY=${2:-python3}
cd "$(dirname "$0")/.." || exit 2
B=build/limits
rm -rf "$B"; mkdir -p "$B"
#      limit        program                                 psum_bw  what the one-cycle-early version breaks
CASES="ofrd        compiled/examples/m1_ws.cmd           16  ofifo_rd one cycle before the vector's last column is captured
fill        regress/ws_squeezed.cmd               16  WS load/execute in the cycle before its L0 entry is written
fill        regress/os_drain_probe.cmd            16  OS execute in the cycle before its L0/IFIFO entries are written
reset       regress/video_passes.cmd              24  reset one cycle before the last store write
drain       regress/os_drain_probe.cmd            16  os_drain at last execute + 15 (PE (7,7) not final)
after_drain regress/os_drain_probe.cmd            16  next OS tile's first execute before the last drain word
sfu_reset   compiled/examples/m1_ws.cmd           16  SFU window reset in the previous window's last acc
os_reapply  regress/os_drain_probe.cmd            16  SFU acc in the word after an OS-mode reset (mode_err)
sign_exec   regress/video_passes.cmd              24  first execute under a new act_signed one cycle early
param_hold  compiled/examples/conv_pool.cmd       24  last SFU constant word at W-2 of a requant result, W = the consuming cycle (interfaces.md 7); a timing rule: the data is unchanged, so this limit is enforced by the player's monitor only"
play() {   # play <dir> <psum_bw> -> 0 if TB_PASS
  make -s prog DIR="$1" STUBS="$STUBS" BUILD="$1/bin" VVP_ARGS=+NO_VCD DEFS="-DPSUM_BW=$2" PLUSARGS=+static > "$1/run.log" 2>&1
  grep -q "TB_PASS core_prog_tb" "$1/run.log"
}
bad=0
declare -A normal_done
while read -r limit prog bw why; do
  [ -z "$limit" ] && continue
  name=$(basename "$prog" .cmd)
  if [ -z "${normal_done[$name]:-}" ]; then
    d=$B/$name; mkdir -p "$d"
    "$PY" ../tools/assemble_prog.py "$prog" --out "$d" --psum-bw "$bw" --static > "$d/assemble.log" 2>&1 || { echo "FAIL (assembler) $name"; bad=1; continue; }
    if play "$d" "$bw"; then r="PASS (as expected)"; else r="FAIL  <- the normal schedule must pass"; bad=1; fi
    printf '%-12s %-26s %s  %s\n' "-" "$name" "$r" "$(grep -o '^cycles [0-9]*' "$d/run.log")"
    normal_done[$name]=1
  fi
  d=$B/${name}__${limit}; mkdir -p "$d"
  "$PY" ../tools/assemble_prog.py "$prog" --out "$d" --psum-bw "$bw" --static --slack "$limit=-1" > "$d/assemble.log" 2>&1 \
    || { echo "FAIL (assembler) $name $limit"; bad=1; continue; }
  if play "$d" "$bw"; then
    r="PASS  <- one cycle tighter must fail"; bad=1; first=""
  else
    r="FAIL (as expected)"
    first=$(grep -m1 -E "MISMATCH|ERROR" "$d/run.log" | sed 's/ at cycle.*//')
    if [ "$limit" = param_hold ]; then    # must be the monitor, with every data check still passing
      if grep -q "MISMATCH phys: SFU constants unstable" "$d/run.log" && \
         [ "$(grep -c MISMATCH "$d/run.log")" = "$(grep -c 'MISMATCH phys: SFU constants unstable' "$d/run.log")" ]; then
        first="$first (monitor only, every data check passes)"
      else
        r="FAIL  <- expected only the SFU constants monitor to fail"; bad=1
      fi
    fi
  fi
  printf '%-12s %-26s %s  %s\n' "$limit=-1" "$name" "$r" "${first:-}"
  printf '             %s\n' "$why"
done <<< "$CASES"
# Weight re-arm (optional core configuration): a program assembled with --rearm (the RESETs
# that only reload weights dropped) must pass on a -DWEIGHT_REARM=1 core and must fail on a
# default core, where the PEs keep their first weights (+ignore_rearm: past the player's refusal).
for prog in compiled/examples/m1_ws.cmd; do
  name=$(basename "$prog" .cmd)
  d=$B/${name}__rearm; mkdir -p "$d"
  "$PY" ../tools/assemble_prog.py "$prog" --out "$d" --psum-bw 16 --static --rearm > "$d/assemble.log" 2>&1 \
    || { echo "FAIL (assembler) $name --rearm"; bad=1; continue; }
  make -s prog DIR="$d" STUBS="$STUBS" BUILD="$d/bin1" VVP_ARGS=+NO_VCD DEFS="-DPSUM_BW=16 -DWEIGHT_REARM=1" \
       PLUSARGS=+static > "$d/run_rearm.log" 2>&1
  if grep -q "TB_PASS core_prog_tb" "$d/run_rearm.log"; then r="PASS (as expected)"; else r="FAIL  <- must pass on a re-arm core"; bad=1; fi
  printf '%-12s %-26s %s  %s\n' "rearm core" "$name --rearm" "$r" "$(grep -o '^cycles [0-9]*' "$d/run_rearm.log")"
  make -s prog DIR="$d" STUBS="$STUBS" BUILD="$d/bin0" VVP_ARGS=+NO_VCD DEFS="-DPSUM_BW=16" \
       PLUSARGS="+static +ignore_rearm" > "$d/run_default.log" 2>&1
  if grep -q "TB_PASS core_prog_tb" "$d/run_default.log"; then
    r="PASS  <- a re-arm program must fail on a default core"; bad=1; first=""
  else
    r="FAIL (as expected)"; first=$(grep -m1 -E "MISMATCH|ERROR" "$d/run_default.log" | sed 's/ at cycle.*//')
  fi
  printf '%-12s %-26s %s  %s (%s)\n' "default core" "$name --rearm" "$r" "$first" \
         "$(grep -o 'mismatches [0-9]*' "$d/run_default.log" | head -1)"
  printf '             %s\n' "weights reloaded without a reset: needs weight_rearm = 1"
done
echo "----"
if [ $bad = 0 ]; then echo "limits: every normal schedule passes, every one-cycle-tighter schedule fails"; else echo "limits: FAILED"; fi
[ $bad = 0 ]
