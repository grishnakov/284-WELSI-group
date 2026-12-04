# Timing constraints for corelet (see README.md).
# The assignment is not a frequency competition: the period is one the design meets
# at the slow 100C corner; report the slow-corner Fmax from the timing analyzer.
# 12.5 ns (80 MHz) since the registered L0/IFIFO heads (README.md, "Registered FIFO
# heads"): corelet_timed meets it with +0.013 ns. It was 13.5 ns (74.07 MHz) before.
create_clock -name clk -period 12.500 [get_ports clk]
derive_clock_uncertainty
