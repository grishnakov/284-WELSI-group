#!/usr/bin/env bash
# run.sh : `make regress` runner.                                      OWNER: Part C
#   bash regress/run.sh <STUBS> <python> [static|""] [FULL_VIDEO] [REARM]     (run from hardware/)
# Generates the Part 2 video programs, then assembles every `run` line of
# regress/tests.txt into build/regress/<test>/, plays it with core_prog_tb through
# `make prog`, and prints a PASS / FAIL / SKIPPED table. FULL_VIDEO=1 also runs the
# full-frame video_diff / video_conventional programs (skipped otherwise).
# Exits 1 if any test fails.
# static (make regress-static): assemble with --static (no WAIT bits, exact idle words)
# into build/regress_static/<test>/ and play with +static, which fails a program that is
# too short; the cycle count must then equal the program lines + 2 (tb trailing idles).
set -u
STUBS=${1:-none}
PY=${2:-python3}
MODE=${3:-}
FULL_VIDEO=${4:-0}
REARM=${5:-0}     # 1: also the `rearm` lines (weight re-arm core, -DWEIGHT_REARM=1, assemble --rearm)
if [ "$FULL_VIDEO" != 0 ] && [ "$FULL_VIDEO" != 1 ]; then
  echo "regress: FULL_VIDEO must be 0 or 1 (got '$FULL_VIDEO')" >&2
  exit 2
fi
if command -v make >/dev/null 2>&1; then
  MAKE_CMD=make
elif command -v mingw32-make >/dev/null 2>&1; then
  MAKE_CMD=mingw32-make
else
  echo "regress: GNU Make was not found on PATH" >&2
  exit 127
fi
cd "$(dirname "$0")/.." || exit 2
ASMOPT=""; PLUS=""; BDIR=build/regress
if [ "$MODE" = static ]; then ASMOPT="--static"; PLUS="+static"; BDIR=build/regress_static; fi

run_python() {
  local py_cmd="$PY"
  if ! command -v "$py_cmd" >/dev/null 2>&1; then
    if command -v cmd.exe >/dev/null 2>&1 && command -v cygpath >/dev/null 2>&1; then
      local win_path
      win_path=$(cmd.exe //c where "$py_cmd" 2>/dev/null | tr -d '\r' | head -n 1)
      if [ -n "$win_path" ]; then
        py_cmd=$(cygpath -u "$win_path")
      fi
    fi
  fi
  if ! command -v "$py_cmd" >/dev/null 2>&1; then
    echo "regress: Python command '$PY' was not found" >&2
    return 127
  fi
  "$py_cmd" "$@"
}

echo "Generating Part 2 video vectors and regression programs..."
full_regress_args=()
if [ "$FULL_VIDEO" = 1 ]; then
  full_regress_args=(--full-regress regress --gather --alt-sign)
fi
if ! run_python ../tools/gen_video.py --frames video --export model_export --out build/video_gen \
    --regress regress "${full_regress_args[@]}"; then
  echo "regress: failed to generate Part 2 video programs" >&2
  exit 1
fi

pass=0; fail=0; skip=0
summary=""
while read -r kind name a b c d rest; do
  case "$kind" in
    rearm|run)
      cmd=$a; bw=$b; bub=$c; seed=$d
      xasm=""; xdefs=""
      if [ "$kind" = rearm ]; then        # opt-in only: not shown or counted unless REARM=1
        [ "$REARM" = 1 ] || continue
        if [ "$MODE" != static ]; then
          line=$(printf '%-20s SKIPPED (weight re-arm programs are static only: make regress-static REARM=1)' "$name")
          echo "$line"; skip=$((skip+1)); continue
        fi
        xasm="--rearm"; xdefs=" -DWEIGHT_REARM=1"
      fi
      if [ "$FULL_VIDEO" = 0 ] && case "$name" in video_diff*|video_conv*) true;; *) false;; esac; then
        line=$(printf '%-20s SKIPPED (enable with FULL_VIDEO=1)' "$name")
        echo "$line"; skip=$((skip+1))
        continue
      fi
      case "$cmd" in */*) src=$cmd ;; *) src=regress/$cmd ;; esac   # a path is relative to hardware/
      dir=$BDIR/$name
      rm -rf "$dir"; mkdir -p "$dir"
      if ! run_python ../tools/assemble_prog.py "$src" --out "$dir" --bubbles "$bub" --seed "$seed" --psum-bw "$bw" $ASMOPT $xasm > "$dir/assemble.log" 2>&1; then
        res="FAIL (assembler)"; fail=$((fail+1))
      else
        "$MAKE_CMD" -s prog DIR="$dir" STUBS="$STUBS" BUILD="$dir/bin" VVP_ARGS=+NO_VCD \
             DEFS="-DPSUM_BW=$bw$xdefs" PLUSARGS="$PLUS" > "$dir/run.log" 2>&1
        ok=0; grep -q "TB_PASS core_prog_tb" "$dir/run.log" && ok=1
        if [ -n "$PLUS" ] && [ $ok = 1 ]; then      # static: cycles = program lines + 2, no waits
          nl=$(sed -n 's/^program lines \([0-9]*\);.*/\1/p' "$dir/run.log")
          nc=$(sed -n 's/^cycles \([0-9]*\) (wait cycles 0).*/\1/p' "$dir/run.log")
          [ -n "$nl" ] && [ -n "$nc" ] && [ "$nc" -eq $((nl + 2)) ] || ok=0
        fi
        if [ $ok = 1 ]; then
          res="PASS"; pass=$((pass+1))
        else
          res="FAIL"; fail=$((fail+1))
        fi
      fi
      cyc=$(grep -o "^cycles [0-9]* (wait cycles [0-9]*)  checks [0-9]*" "$dir/run.log" 2>/dev/null | head -1)
      line=$(printf '%-20s %-18s psum_bw=%-2s bubbles=%-4s %s' "$name" "$res" "$bw" "$bub" "$cyc")
      echo "$line"
      [ "${res%% *}" = FAIL ] && grep -E "MISMATCH|TIMEOUT|ERROR|FATAL" "$dir/run.log" | head -5 | sed 's/^/    /'
      summary="$summary$line\n"
      ;;
    skip)
      line=$(printf '%-20s SKIPPED PENDING(%s): %s %s %s' "$name" "$a" "$b" "$c" "$d $rest")
      echo "$line"; skip=$((skip+1))
      ;;
  esac
done < <(grep -v '^\s*#' regress/tests.txt | grep -v '^\s*$')

banner=$(grep -h "RESULT VALID AGAINST STUBS" $BDIR/*/run.log 2>/dev/null | head -1)
echo "----"
[ -n "$banner" ] && echo "$banner"
echo "regress${MODE:+ ($MODE)}: $pass passed, $fail failed, $skip skipped (STUBS=$STUBS)"
[ "$fail" -eq 0 ]
