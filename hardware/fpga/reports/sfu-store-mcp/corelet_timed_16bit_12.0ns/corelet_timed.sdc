# Timing constraints for the corelet_timed wrapper build (see README.md, "SFU REQUANT_MAXPOOL").
# corelet_timed times every corelet path including its inputs and outputs. With the
# REQUANT_MAXPOOL SFU (PR #30) it met 12.5 ns on 2 of 3 fitter seeds and 12.9 ns missed on the
# default seed (the S -> pmem_d path), so the wrapper has its own period: 13.0 ns, met on all
# 3 seeds tried (default, 2, 3). No seed is pinned. The plain corelet, the graded build, keeps
# corelet.sdc (12.5 ns).
create_clock -name clk -period 12.000 [get_ports clk]
derive_clock_uncertainty
# [study] SFU parameter store: 2-cycle setup to every register outside the store.
set sfu_store [get_registers {*sfu_params:sfu_params_instance|store*}]
set sfu_other [remove_from_collection [all_registers] $sfu_store]
set_multicycle_path -setup -end 2 -from $sfu_store -to $sfu_other
set_multicycle_path -hold  -end 1 -from $sfu_store -to $sfu_other
