project_open ncore_timed -revision ncore_timed
create_timing_netlist -model slow -temperature 100 -voltage 1200
read_sdc
update_timing_netlist
foreach {tag args} {
  to_pe_psum_q   {-to [get_registers {*mac_tile*psum_q*}]}
  to_pe_operands {-to [get_registers {*mac_tile*a_q* *mac_tile*weight_q*}]}
  from_fifo_ram  {-from [get_registers {*ififo*ram_block* *l0*ram_block*}]}
  to_sfu_rq_v_q  {-to [get_registers {*rq_v_q*}]}
  not_sfu        {-to [remove_from_collection [all_registers] [get_registers {*sfu_instance*}]]}
} {
  set ps [eval get_timing_paths -setup -npaths 1 $args]
  foreach_in_collection p $ps { puts [format "GROUP %-15s slack %7.3f  %s -> %s" $tag [get_path_info -slack $p] [get_node_info -name [get_path_info -from $p]] [get_node_info -name [get_path_info -to $p]]] }
}
