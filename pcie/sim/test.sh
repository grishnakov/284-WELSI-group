#!/usr/bin/env bash
# test.sh : `make -C pcie/sim test`. Tests of the device itself (not of the core):
#   1. welsi-play: the same program as one job, as jobs of 1 / 37 entries and as random
#      splits gives byte-identical res.bin; refusals (WAIT bits, CHECK_XSRC on a non-write);
#      the check resolution of device.md 4: a read the next acc would consume moves to a safe
#      cycle, a read on the check line is left where it is safe, ws_signed passes with moved
#      reads while reads on the check lines (--naive-reads) corrupt three SFU sums, ws_os_ws
#      reports its 4 unverifiable checks by name (and fails with --strict)
#   2. test_dev on three programs (XD/XQ/STAT at psum_bw 24, SFP/PQ/STAT at 24 and 16):
#      registers, PROG_LEN 0, RES_OVERFLOW, BAD_CMD, DMA read / write errors, IRQ_EN,
#      IRQ_STATUS W1C and irq edges, SOFT_RESET mid-job, MMIO while busy, CYCLES /
#      CMD_DONE / RES_COUNT, back-to-back jobs, run_local
#   3. the shared libraries: dependencies, exported symbols, dlopen on the host, from
#      Python ctypes, and in a bare ubuntu:24.04 container
#   4. v1.1 link and time model (device.md 7): welsi-play under --link none / gen1x1 /
#      gen1x4 / gen3x1 / gen4x4 / gen5x16 and odd --clk-hz values gives byte-identical
#      res.bin; JOB_CLOCKS is checked against the analytic link time in test_dev (2.)
set -u
unset WELSI_LINK WELSI_CLK_HZ        # the defaults (Gen4 x4, 74 MHz); test_dev sets them itself
SIM=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$SIM/../.." && pwd)
B=$ROOT/pcie/build/sim
T=$B/test
PLAY=$B/welsi-play
PY=${PY:-python3}
export PYTHONDONTWRITEBYTECODE=1
rm -rf "$T"; mkdir -p "$T"
fail=0
ok()  { printf '%-60s PASS\n' "$1"; }
bad() { printf '%-60s FAIL\n' "$1"; fail=$((fail+1)); }

# ------------------------------------------------------------------ 1. splits, refusals
progs=("cc_conv_pool|hardware/compiled/examples/conv_pool.cmd|24"
       "ws_squeezed_psum24|hardware/regress/ws_squeezed_psum24.cmd|24"
       "ws_squeezed|hardware/regress/ws_squeezed.cmd|16")
for spec in "${progs[@]}"; do
  IFS='|' read -r name cmd bw <<< "$spec"
  d=$T/$name
  "$PY" "$ROOT/tools/assemble_prog.py" "$ROOT/$cmd" --out "$d" --psum-bw "$bw" --static > "$d.asm.log" 2>&1 \
    || { bad "$name: assemble"; continue; }
  if "$PLAY" "$d" --psum-bw "$bw" --dump-bin "$d/prog.bin" --dump-res "$d/res.bin" > "$d/one.log" 2>&1; then
    ok "$name: one job PASS ($(sed -n 's/.* cycles \([0-9]*\) cps.*/\1/p' "$d/one.log") cycles)"
  else
    bad "$name: one job"; continue
  fi
  i=0
  for opt in "--chunk 1" "--chunk 37" "--split-seed 1 --split-max 3" "--split-seed 7 --split-max 64" \
             "--split-seed 1234 --split-max 2000"; do
    i=$((i+1))
    # shellcheck disable=SC2086
    if "$PLAY" "$d" --psum-bw "$bw" $opt --dump-res "$d/res_$i.bin" > "$d/split_$i.log" 2>&1 \
       && cmp -s "$d/res.bin" "$d/res_$i.bin"; then
      ok "$name: $opt ($(sed -n 's/.*, \([0-9]*\) jobs*).*/\1/p' "$d/split_$i.log") jobs) res.bin identical"
    else
      bad "$name: $opt res.bin identical"
    fi
  done
done

# a WAIT-bit program is refused
d=$T/refuse_wait
"$PY" "$ROOT/tools/assemble_prog.py" "$ROOT/hardware/regress/ws_squeezed.cmd" --out "$d" --psum-bw 16 > /dev/null 2>&1
"$PLAY" "$d" --psum-bw 16 > "$d/play.log" 2>&1
[ $? -eq 2 ] && grep -q "WAIT bit" "$d/play.log" && ok "refused: WAIT bits" || bad "refused: WAIT bits"
# a CHECK_PMEM whose read on its own line the next entry would consume (acc) gets the read in
# the acc entry instead (nothing consumes pmem_q after it); on an idle word it is read there
idle=001800c0000; accw=003800c0000
d=$T/moved_pmem; mkdir -p "$d"
printf '01 %s 00000000\n20 %s 00000000\n00 %s 00000000\n' $idle $idle $accw > "$d/program.txt"
echo 0 > "$d/expect.txt"
"$PLAY" "$d" --psum-bw 24 --dump-bin "$d/prog.bin" --dump-checks "$d/checks.txt" > "$d/play.log" 2>&1 \
  && [ "$(od -An -tx8 -j16 -N8 "$d/prog.bin" | tr -d ' ')" = 00000001800c0000 ] \
  && [ "$(od -An -tx8 -j32 -N8 "$d/prog.bin" | tr -d ' ')" = 00100002800c0000 ] \
  && grep -qx "CHECK_PMEM 1 0x000 later 2" "$d/checks.txt" \
  && ok "moved: CHECK_PMEM read the next acc would consume goes into the acc entry" \
  || bad "moved: CHECK_PMEM read the next acc would consume goes into the acc entry"
d=$T/accept_pmem; mkdir -p "$d"
printf '01 %s 00000000\n20 %s 00000000\n00 %s 00000000\n' $idle $idle $idle > "$d/program.txt"
echo 0 > "$d/expect.txt"
"$PLAY" "$d" --psum-bw 24 --dump-bin "$d/prog.bin" > "$d/play.log" 2>&1 \
  && [ "$(od -An -tx8 -j16 -N8 "$d/prog.bin" | tr -d ' ')" = 00100000800c0000 ] \
  && ok "exact: CHECK_PMEM on an idle word becomes read + CAP_PQ on that word" || bad "exact: CHECK_PMEM on an idle word becomes read + CAP_PQ on that word"
# ws_signed: the reads on the check lines would feed the SFU accs; moved, every check passes
d=$T/ws_signed
"$PY" "$ROOT/tools/assemble_prog.py" "$ROOT/hardware/regress/ws_signed.cmd" --out "$d" --psum-bw 16 --static > "$d.asm.log" 2>&1
if "$PLAY" "$d" --psum-bw 16 > "$d/play.log" 2>&1 && grep -q "pmem 36 (exact 10, later 23, earlier 3, source 0, unverifiable 0)" "$d/play.log"; then
  ok "ws_signed: 26 moved CHECK_PMEM reads, all 41 checks PASS"
else
  bad "ws_signed: moved CHECK_PMEM reads"; grep -E "memory|MISMATCH|REFUSED" "$d/play.log" | head -5
fi
"$PLAY" "$d" --psum-bw 16 --naive-reads > "$d/naive.log" 2>&1
[ $? -eq 1 ] && [ "$(grep -c '^MISMATCH sfp_out' "$d/naive.log")" = 3 ] \
  && ok "ws_signed --naive-reads (reads on the check lines): 3 SFU sums corrupted, FAIL" \
  || bad "ws_signed --naive-reads: 3 SFU sums corrupted"
# ws_os_ws: 4 psum stores from the OFIFO with no free pmem cycle: reported by name, --strict fails
d=$T/ws_os_ws
"$PY" "$ROOT/tools/assemble_prog.py" "$ROOT/hardware/regress/ws_os_ws.cmd" --out "$d" --psum-bw 16 --static > "$d.asm.log" 2>&1
"$PLAY" "$d" --psum-bw 16 -q > "$d/play.log" 2>&1; rc=$?
"$PLAY" "$d" --psum-bw 16 -q --strict > "$d/strict.log" 2>&1; rc2=$?
[ $rc -eq 0 ] && [ "$(grep -c '^UNVERIFIABLE CHECK_PMEM' "$d/play.log")" = 4 ] && [ $rc2 -eq 1 ] \
  && ok "ws_os_ws: PASS, 4 unverifiable checks named even with -q; --strict FAIL" \
  || bad "ws_os_ws: unverifiable checks reported"
d=$T/refuse_xsrc; mkdir -p "$d"
printf '80 %s 00000000\n' $idle > "$d/program.txt"; : > "$d/expect.txt"
"$PLAY" "$d" --psum-bw 24 > "$d/play.log" 2>&1
[ $? -eq 2 ] && ok "refused: CHECK_XSRC on a word that is not an x_src write" || bad "refused: CHECK_XSRC on a word that is not an x_src write"

# ------------------------------------------------------------------ 2. test_dev
for spec in "${progs[@]}"; do
  IFS='|' read -r name cmd bw <<< "$spec"
  d=$T/$name
  [ -f "$d/prog.bin" ] || continue
  if "$B/test_dev" "$bw" "$d/prog.bin" "$d/res.bin" > "$d/test_dev.log" 2>&1; then
    ok "test_dev on $name: $(tail -1 "$d/test_dev.log" | sed 's/test_dev: //')"
  else
    bad "test_dev on $name"; grep -E "FAIL" "$d/test_dev.log" | head -20 | sed 's/^/    /'
  fi
done
sed -n '1,20p' "$T/cc_conv_pool/test_dev.log"
sed -n '/^  gen[0-9]x[0-9]* /p; /^  idle x/p; /^  5 captures x/p' "$T/cc_conv_pool/test_dev.log"

# ------------------------------------------------------------------ 4. link and clock: same results
for spec in "${progs[@]}"; do
  IFS='|' read -r name cmd bw <<< "$spec"
  d=$T/$name
  [ -f "$d/res.bin" ] || continue
  for opt in "--link none" "--link gen1x1" "--link gen1x4" "--link gen3x1" "--link gen4x4" \
             "--link gen5x16" "--link gen1x1 --clk-hz 250000000" "--link gen2x2 --clk-hz 12345678" \
             "--link gen3x1 --clk-hz 1e9 --chunk 37"; do
    # shellcheck disable=SC2086
    if "$PLAY" "$d" --psum-bw "$bw" $opt --dump-res "$d/res_link.bin" > "$d/link.log" 2>&1 \
       && cmp -s "$d/res.bin" "$d/res_link.bin"; then
      ok "$name: $opt: res.bin identical, $(sed -n 's/^modelled hw: job clocks \([0-9]*\) = \([0-9.]*\) ms.*/\1 job clocks, \2 ms/p' "$d/link.log")"
    else
      bad "$name: $opt: res.bin identical"
    fi
  done
done
"$PLAY" "$T/cc_conv_pool" --link gen1x1 2>&1 | grep -E '^(modelled|PASS|FAIL)'

# ------------------------------------------------------------------ 3. libraries
for lib in libwelsidev.so libwelsidev16.so; do
  deps=$(readelf -d "$B/$lib" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p' | tr '\n' ' ')
  extra=$(echo "$deps" | tr ' ' '\n' | grep -v -E '^(libstdc\+\+\.so\.6|libc\.so\.6|libm\.so\.6|ld-linux-aarch64\.so\.1|)$')
  [ -z "$extra" ] && ok "$lib NEEDED: $deps" || bad "$lib NEEDED: $deps"
  syms=$(nm -D --defined-only "$B/$lib" | awk '{print $3}' | grep -v '^welsi_dev_' | grep -v '^$')
  [ -z "$syms" ] && ok "$lib exports only welsi_dev_* ($(nm -D --defined-only "$B/$lib" | grep -c welsi_dev_) symbols)" \
                 || bad "$lib exports other symbols: $(echo $syms | head -c 200)"
done
"$B/welsi-dlcheck" "$B/libwelsidev.so" 24 > "$T/dl.log" 2>&1 && ok "dlopen on the host: libwelsidev.so (psum_bw 24)" || bad "dlopen libwelsidev.so"
"$B/welsi-dlcheck" "$B/libwelsidev16.so" 16 >> "$T/dl.log" 2>&1 && ok "dlopen on the host: libwelsidev16.so (psum_bw 16)" || bad "dlopen libwelsidev16.so"
if python3 - "$B/libwelsidev.so" > "$T/ctypes.log" 2>&1 <<'EOF'
import ctypes, sys
lib = ctypes.CDLL(sys.argv[1])
lib.welsi_dev_create.restype = ctypes.c_void_p
lib.welsi_dev_create.argtypes = [ctypes.c_void_p]
lib.welsi_dev_mmio_read.restype = ctypes.c_uint32
lib.welsi_dev_mmio_read.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
lib.welsi_dev_destroy.argtypes = [ctypes.c_void_p]
d = lib.welsi_dev_create(None)
assert lib.welsi_dev_mmio_read(d, 0) == 0x57454C53
assert (lib.welsi_dev_mmio_read(d, 8) >> 16) & 0xff == 24
lib.welsi_dev_destroy(d)
print("ctypes OK")
EOF
then ok "Python ctypes on the host: libwelsidev.so"; else bad "Python ctypes on the host"; fi
if command -v docker > /dev/null 2>&1; then
  if docker run --rm --user "$(id -u):$(id -g)" -v "$B:/w:ro" ubuntu:24.04 \
       sh -c '/w/welsi-dlcheck /w/libwelsidev.so 24 && /w/welsi-dlcheck /w/libwelsidev16.so 16' > "$T/dl_docker.log" 2>&1; then
    ok "dlopen in a bare ubuntu:24.04 container: both libraries"
  else
    bad "dlopen in a bare ubuntu:24.04 container"; sed 's/^/    /' "$T/dl_docker.log"
  fi
fi
echo "----"
echo "test: $( [ $fail -eq 0 ] && echo "all passed" || echo "$fail FAILED")"
[ $fail -eq 0 ]
