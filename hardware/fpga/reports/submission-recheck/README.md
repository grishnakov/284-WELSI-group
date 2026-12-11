# Submission recheck of the plain corelet fit (2026-12-10)

A fresh Quartus Prime 19.1 Lite build of the submission RTL, made to confirm that the archived fit quoted in the final and FPGA reports maps the exact submission RTL and settings.

- Source: `release` @ `bc82971`. The RTL and FPGA project files are unchanged on the submission branch, and `Part1_Vanilla/hardware/verilog/` is byte-identical to `hardware/rtl/`.
- Project: the committed `corelet.qsf` and `corelet.sdc` (12.5 ns), default fitter seed, no defines.
- Commands: `quartus_sh --flow compile corelet && quartus_pow corelet`. For the `*_74MHz.*` pair, the same fit was re-timed and power-analysed in a copy of the project with the period set to 13.5 ns (`quartus_sta corelet && quartus_pow corelet`).

All six summaries are identical to [`../pe-fused/fused0-default-corelet-seed1/`](../pe-fused/fused0-default-corelet-seed1/) apart from the date on the status lines. The fit uses 28,327 logic elements, 15,510 registers, 16 nine-bit multipliers and no memory bits. It meets 12.5 ns with 1.050 ns setup slack, and `corelet.sta.rpt` gives 87.34 MHz Fmax at Slow 1200mV 100C (98.65 MHz at Slow 1200mV −40C). Power at 80 MHz is 397.29 mW total and 266.99 mW core dynamic; at 74.07 MHz it is 377.45 mW and 247.21 mW.
