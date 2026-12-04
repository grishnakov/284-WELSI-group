# quartus_sta -t mcpcheck.tcl <project> <outfile> : check the sfu_params store* multicycle.
# Adapted from sfu-store-mcp-study cover.tcl, using store* like the exception itself.
set proj [lindex $quartus(args) 0]; set outf [lindex $quartus(args) 1]
project_open $proj -revision $proj
set out [open $outf w]
create_timing_netlist -model slow -temperature 100 -voltage 1200
read_sdc
update_timing_netlist
set store [get_registers {*sfu_params:sfu_params_instance|store*}]
set other [remove_from_collection [all_registers] $store]
puts $out "Slow 1200mV 100C model"
puts $out "store* registers: [get_collection_size $store]   all registers: [get_collection_size [all_registers]]"
proc show {out tag args} {
  foreach kind {setup hold} {
    set ps [eval get_timing_paths -$kind -npaths 1 $args]
    if {[get_collection_size $ps] == 0} { puts $out [format "%-22s %-5s no path" $tag $kind]; continue }
    foreach_in_collection p $ps {
      puts $out [format "%-22s %-5s slack %7.3f  relationship %7.3f ns  %s -> %s" $tag $kind \
        [get_path_info -slack $p] \
        [expr {[get_path_info -latch_time $p] - [get_path_info -launch_time $p]}] \
        [get_node_info -name [get_path_info -from $p]] [get_node_info -name [get_path_info -to $p]]]
    }
  }
}
show $out "store -> store"     -from $store -to $store
show $out "store -> any other" -from $store -to $other
show $out "not from store"     -from $other
show $out "whole design"
report_exceptions -setup -hold -file [file rootname $outf].exceptions.txt
close $out
project_close
