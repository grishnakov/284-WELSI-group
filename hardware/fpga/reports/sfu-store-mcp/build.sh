#!/bin/bash
# build.sh NAME PERIOD MCP(0/1) [extra generator args...]
NAME=$1; PER=$2; MCP=$3; shift 3
W=~/Documents/dev/tmp/welsi-sfumcp; R=$W/repo/hardware/fpga; O=$W/runs/$NAME
rm -rf $O; python3 $R/ncore_timed_gen.py 1 $O --period $PER --param psum_bw=24 "$@" || exit 1
[ "$MCP" = 1 ] && cat $W/mcp.sdc.inc >> $O/ncore_timed.sdc
export PATH=$HOME/intelFPGA_lite/19.1/quartus/bin:$PATH
cd $O; s=$(date +%s)
quartus_sh --flow compile ncore_timed > flow.log 2>&1; rc=$?
[ $rc -eq 0 ] && { quartus_pow ncore_timed > pow.log 2>&1; rc=$?; }
[ $rc -eq 0 ] && quartus_sta -t $W/groups.tcl ncore_timed $O/groups.txt > groups.log 2>&1
echo "DONE $NAME period=$PER mcp=$MCP rc=$rc secs=$(( $(date +%s)-s ))" >> $W/status.txt
