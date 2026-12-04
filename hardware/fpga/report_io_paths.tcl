# report_io_paths.tcl : worst setup slack per path group of the corelet_timed build (T24).
# Run after `quartus_sh --flow compile corelet_timed`, from this directory:
#   quartus_sta -t report_io_paths.tcl [output file]
# Writes reports/t24/corelet_timed.io_paths.txt unless an output file is given.
# The groups show that the paths into and out of the corelet (through the wrapper registers) are timed, and how much
# margin the SFU REQUANT output path has next to the IFIFO -> PE critical path.

project_open corelet_timed -revision corelet_timed
set outfile reports/t24/corelet_timed.io_paths.txt
if {[llength $quartus(args)] > 0} { set outfile [lindex $quartus(args) 0] }
set out [open $outfile w]
puts $out "corelet_timed: worst setup path per group (clk period from the project SDC, printed per corner)"
puts $out "Columns: corner, group, worst slack (ns), data delay (ns), from -> to\n"
set groups {
  all          {}
  to_pmem_d    {-to [get_registers {pmem_d*}]}
  to_xmem_d    {-to [get_registers {xmem_d*}]}
  to_sfp_out   {-to [get_registers {sfp_out*}]}
  to_ofifo_valid_mode_err {-to [get_registers {ofifo_valid* mode_err*}]}
  from_inputs  {-from [get_registers {reset_r inst_r* D_xmem_r* xmem_q_r* pmem_q_r*}]}
  sfu_from_rq_v_q   {-from [get_registers {*rq_v_q*}]}
  sfu_from_params   {-from [get_registers {*sfu_params_instance|store*}]}
  sfu_into_rq_v_q   {-to [get_registers {*rq_v_q*}]}
  to_pe_psum_q      {-to [get_registers {*psum_q*}]}
  from_fifo_rd_ptr  {-from [get_registers {*rd_ptr*}]}
}
foreach temp {100 -40} {
  create_timing_netlist -model slow -temperature $temp -voltage 1200
  read_sdc
  update_timing_netlist
  puts $out [format "Slow 1200mV %4sC  clk period %.3f ns" $temp [get_clock_info -period [get_clocks clk]]]
  foreach {name args} $groups {
    set paths [eval get_timing_paths -setup -npaths 1 $args]
    foreach_in_collection p $paths {
      set from [get_node_info -name [get_path_info -from $p]]
      set to   [get_node_info -name [get_path_info -to $p]]
      regsub -all {corelet:corelet_instance\|} $from {} from
      regsub -all {corelet:corelet_instance\|} $to {} to
      puts $out [format "Slow 1200mV %4sC  %-26s %8.3f %8.3f  %s -> %s" $temp $name \
                   [get_path_info -slack $p] [get_path_info -data_delay $p] $from $to]
    }
  }
  puts $out ""
  delete_timing_netlist
}
close $out
project_close
