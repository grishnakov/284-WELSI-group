# Alpha 1 — Runtime WS/OS reconfiguration

Hardware. A shared mode bit reconfigures all 64 PEs when the array is idle.

Run these commands(../../README.md#running-the-hardware) from `hardware/sim/`. The packed squeezed-layer replay switches WS → OS → WS and checks the outputs and mode status.

[Mode controller](../../hardware/rtl/mode_ctrl.v), [array RTL](../../hardware/rtl/array/), and [mixed-mode commands](../../hardware/regress/ws_os_ws_export.cmd).
