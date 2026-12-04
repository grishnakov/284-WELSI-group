create_clock -name clk -period 14.030 [get_ports clk]
derive_clock_uncertainty
set sfu_store [get_registers {*sfu_params:sfu_params_instance|store*}]
set sfu_other [remove_from_collection [all_registers] $sfu_store]
set_multicycle_path -setup -end 2 -from $sfu_store -to $sfu_other
set_multicycle_path -hold  -end 1 -from $sfu_store -to $sfu_other
