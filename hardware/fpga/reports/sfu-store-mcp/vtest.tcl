project_open ncore_timed -revision ncore_timed
foreach v {vO vA vB vC} {
  create_timing_netlist -model slow -temperature 100 -voltage 1200
  read_sdc ../../$v.sdc
  update_timing_netlist
  set alls [get_registers {*sfu_params_instance|store*}]
  set maxrel 0; set minrel 1e9; set n 0
  foreach_in_collection p [get_timing_paths -setup -npaths 100000 -nworst 1 -from $alls -to $alls] {
    incr n; set rel [expr {[get_path_info -latch_time $p]-[get_path_info -launch_time $p]}]
    if {$rel > $maxrel} {set maxrel $rel}; if {$rel < $minrel} {set minrel $rel}
  }
  set pm 0; set pn 0
  foreach_in_collection p [get_timing_paths -setup -npaths 100000 -nworst 1 -from $alls -to [get_registers {*pmem_instance*porta_datain_reg* *xmem_instance*porta_datain_reg* *rq_v_q*}]] {
    incr pn; set rel [expr {[get_path_info -latch_time $p]-[get_path_info -launch_time $p]}]; if {$rel < 20} {incr pm}
  }
  set ws 0; foreach_in_collection p [get_timing_paths -setup -npaths 1] { set ws [get_path_info -slack $p] }
  set hs 0; foreach_in_collection p [get_timing_paths -hold -npaths 1] { set hs [get_path_info -slack $p] }
  puts [format "VARIANT %s: store->store endpoints %d, relationship min %.1f max %.1f | store->pmem/xmem datain+rq_v_q endpoints %d, not relaxed %d | worst setup %.3f hold %.3f" $v $n $minrel $maxrel $pn $pm $ws $hs]
  delete_timing_netlist
}
project_close
