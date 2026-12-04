# quartus_sta -t groups.tcl <project> <outfile> : worst setup path per endpoint, grouped by
# start/end block, plus the top 15 paths, at Slow 100C and -40C.
set proj [lindex $quartus(args) 0]; set outf [lindex $quartus(args) 1]
project_open $proj -revision $proj
set out [open $outf w]
proc blk {n} {
  regsub -all {[a-z0-9_]+:} $n {} n
  regsub {^core_num\[0\]\.core_instance\|} $n {} n
  regsub {^per_core\.core_num\[0\]\.} $n {} n
  regsub {^core_instance\|} $n {} n
  regsub {^corelet_instance\|} $n {} n
  if {[regexp {^(l0|ififo|ofifo)_instance\|.*\|([A-Za-z_]+)} $n -> a b]} { return "[string toupper $a].$b" }
  if {[regexp {^mac_array_instance\|mesh_row\[(\d)\][^|]*\|column\[\d\][^|]*\|([A-Za-z_]+)} $n -> r b]} { return "PE.row$r.$b" }
  if {[regexp {^sfu_instance\|sfu_params_instance\|store} $n]} { return "SFU.store" }
  if {[regexp {^sfu_instance\|lane\[\d\]\.([A-Za-z_]+)} $n -> b]} { return "SFU.$b" }
  if {[regexp {^(xmem|pmem)_instance} $n -> m]} { return "[string toupper $m].ram" }
  if {[regexp {^mode_ctrl} $n]} { return "MODE" }
  set t [lindex [split $n |] end]; regsub {\[.*} $t {} t; return "TOP.$t"
}
foreach temp {100 -40} {
  create_timing_netlist -model slow -temperature $temp -voltage 1200
  read_sdc
  update_timing_netlist
  set per [get_clock_info -period [get_clocks clk]]
  set ws 0; foreach_in_collection p [get_timing_paths -setup -npaths 1] { set ws [get_path_info -slack $p] }
  puts $out [format "## Slow 1200mV %sC period %.3f worst_slack %.3f" $temp $per $ws]
  puts $out "# top 15: slack data_delay from -> to"
  foreach_in_collection p [get_timing_paths -setup -npaths 15 -nworst 15] {
    puts $out [format "TOP %8.3f %8.3f %s -> %s" [get_path_info -slack $p] [get_path_info -data_delay $p] [get_node_info -name [get_path_info -from $p]] [get_node_info -name [get_path_info -to $p]]]
  }
  array unset g; set order {}
  foreach_in_collection p [get_timing_paths -setup -npaths 20000 -nworst 1] {
    set k "[blk [get_node_info -name [get_path_info -from $p]]] -> [blk [get_node_info -name [get_path_info -to $p]]]"
    if {![info exists g($k)]} { set g($k) [list [get_path_info -slack $p] 0]; lappend order $k }
    lset g($k) 1 [expr {[lindex $g($k) 1] + 1}]
  }
  puts $out "# groups (worst slack, endpoints in 20000 worst, from -> to)"
  foreach k [lrange $order 0 29] { puts $out [format "GRP %8.3f %6d  %s" [lindex $g($k) 0] [lindex $g($k) 1] $k] }
  foreach_in_collection p [get_timing_paths -hold -npaths 1] { puts $out [format "HOLD worst %.3f" [get_path_info -slack $p]] }
  delete_timing_netlist
}
close $out
project_close
