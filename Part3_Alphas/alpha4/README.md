# Alpha 4 — Compiler-driven dataflow selection

Hardware and software. The compiler lowers a quantized model to a static schedule and selects WS or OS per layer.

Run these commands(../../README.md#running-the-hardware) from `hardware/sim/`. The packaged Conv/Pool/Linear example exercises OS followed by WS and checks 43 values in 893 cycles. The notebook compiles an exported layer through the working backend.

[Compiler](../../software/compiler/), [command-line tool](../../tools/compile_model.py), and [example checkpoints](../../software/compiler/checkpoints/).

Open the [notebook](software/demo.ipynb) or its [PDF export](software/demo.pdf).
