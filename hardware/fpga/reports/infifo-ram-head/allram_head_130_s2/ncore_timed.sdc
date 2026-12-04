create_clock -name clk -period 13.000 [get_ports clk]
derive_clock_uncertainty
# sfu_store_mcp.sdc : 2-cycle multicycle path from the SFU requant constants.   OWNER: Part D
#
# Rule (hardware/docs/interfaces.md 7): no sfu_param_wr in cycle W-2 or W-1 before any cycle W
# that consumes a REQUANT / REQUANT_MAXPOOL code (a word with that sfu_op and an x_src xmem
# write, a pmem write of sfp_out, or a check of sfp_out). The constants in sfu_params `store`
# are then stable for two edges before every capture that uses them: rq_v_q at the edge ending
# W-1 and the code at the edge ending W. So the paths from `store` to every other register
# may take two cycles.
#
# Enforced by:  core_prog_tb +static (+phys for WAIT-bit programs) monitor
#               "phys: SFU constants unstable"; make limits (param_hold: the last constant word
#               at W-2 must fail that monitor); tools/check_sfu_params.py <program.txt | run dir>
#               (offline, also as check_arrays() for programs placed as arrays). The schedules
#               keep W - P >= 4 (tight) / >= 5 (sequential, WAIT-bit).
#
# Do NOT widen this to setup 3: the rule above only guarantees two edges. `store*` (not
# `store[*]`): the fitter duplicates store registers, and the bracketed pattern would leave the
# duplicates outside the set and relax real store -> store paths. store -> store stays
# single-cycle (the constants shift in one word per cycle). Not referenced from corelet.sdc:
# the graded plain build stays free of timing exceptions. corelet_timed.qsf reads it as a
# second SDC_FILE.
set sfu_store [get_registers {*sfu_params:sfu_params_instance|store*}]
set sfu_other [remove_from_collection [all_registers] $sfu_store]
set_multicycle_path -setup -end 2 -from $sfu_store -to $sfu_other
set_multicycle_path -hold  -end 1 -from $sfu_store -to $sfu_other
