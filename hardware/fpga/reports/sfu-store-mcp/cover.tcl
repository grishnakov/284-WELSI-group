# quartus_sta -t cover.tcl <project> <outfile> : check what the store multicycle covers.
set proj [lindex $quartus(args) 0]; set outf [lindex $quartus(args) 1]
project_open $proj -revision $proj
set out [open $outf w]
create_timing_netlist -model slow -temperature 100 -voltage 1200
read_sdc
update_timing_netlist
set store [get_registers {*sfu_params:sfu_params_instance|store[*]}]
set other [remove_from_collection [all_registers] $store]
puts $out "store registers: [get_collection_size $store]"
puts $out "all registers:   [get_collection_size [all_registers]]"
puts $out "other registers: [get_collection_size $other]"
foreach {name pat} {
  pmem_datain {*pmem_instance*porta_datain_reg*}
  xmem_datain {*xmem_instance*porta_datain_reg*}
  rq_v_q      {*rq_v_q*}
  sfp_out_reg {sfp_out*}
} {
  set c [get_registers -nowarn $pat]
  set inother [get_collection_size [remove_from_collection $c $store]]
  puts $out [format "%-12s matched %5d registers, %5d of them outside the store (covered as -to)" $name [get_collection_size $c] $inother]
}
proc show {out tag args} {
  foreach kind {setup hold} {
    set ps [eval get_timing_paths -$kind -npaths 1 $args]
    if {[get_collection_size $ps] == 0} { puts $out [format "%-34s %-5s no path" $tag $kind]; continue }
    foreach_in_collection p $ps {
      puts $out [format "%-34s %-5s slack %7.3f  launch %7.3f  latch %7.3f  (relationship %6.3f ns)  %s -> %s" $tag $kind \
        [get_path_info -slack $p] [get_path_info -launch_time $p] [get_path_info -latch_time $p] \
        [expr {[get_path_info -latch_time $p] - [get_path_info -launch_time $p]}] \
        [get_node_info -name [get_path_info -from $p]] [get_node_info -name [get_path_info -to $p]]]
    }
  }
}
show $out "store -> store"        -from $store -to $store
show $out "store -> pmem datain"  -from $store -to [get_registers -nowarn {*pmem_instance*porta_datain_reg*}]
show $out "store -> xmem datain"  -from $store -to [get_registers -nowarn {*xmem_instance*porta_datain_reg*}]
show $out "store -> rq_v_q"       -from $store -to [get_registers -nowarn {*rq_v_q*}]
show $out "store -> any other"    -from $store -to $other
show $out "rq_v_q -> any"         -from [get_registers -nowarn {*rq_v_q*}]
show $out "whole design"
report_exceptions -setup -hold -file [file rootname $outf].exceptions.txt -detail full_path
close $out
project_close
