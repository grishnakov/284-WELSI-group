create_clock -name clk -period 12.500 [get_ports clk]
derive_clock_uncertainty
# SFU parameter store: written only by sfu_param_wr; the static scheduler places the
# window reset >= last param write + 1 and the first acc one cycle later, so every
# consumer of the store outside the store itself has >= 2 cycles (see notes).
set sfu_store [get_registers {*sfu_params:sfu_params_instance|store[*]}]
set sfu_other [remove_from_collection [all_registers] $sfu_store]
set_multicycle_path -setup -end 2 -from $sfu_store -to $sfu_other
set_multicycle_path -hold  -end 1 -from $sfu_store -to $sfu_other
set_multicycle_path -setup -end 1 -from $sfu_store -to $sfu_store
set_multicycle_path -hold  -end 0 -from $sfu_store -to $sfu_store
