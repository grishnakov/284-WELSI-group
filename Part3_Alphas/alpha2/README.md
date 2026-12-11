# Alpha 2 — Channel tiling

Hardware and software. The retrained 16→16 layer uses four 8×8 channel tiles.

Run these commands(../../README.md#running-the-hardware) from `hardware/sim/`. The tiled testbench checks 36 passes and 32 raw and 32 ReLU outputs. The notebook verifies the committed export and links to the full QAT experiment.

[Tiled testbench](../../hardware/tb/core_tiled_tb.v), [C16 model export](../../hardware/model_export_c16/), and [widening code](../../software/qvgg/widen.py).

Open the [notebook](software/demo.ipynb) or its [PDF export](software/demo.pdf).
