# Alpha 5 — Full VGG16 on one core

Hardware and software. Host spill lets layers whose activations exceed on-core capacity execute in tiles on one core.

Run these commands(../../README.md#running-the-hardware) from `hardware/sim/`. The packaged two-layer synthetic graph forces the spill path and verifies intermediate writes and final values. The trained full model uses 11,282,504 cycles in the recorded single-core simulation. The notebook has the one-image rerun command and checkpoint requirement.

[Host-spill compiler](../../software/compiler/README.md#backend), [full-model results](../../docs/results.md#full-vgg16-sq), and [one-core compiler entry point](../../tools/compile_model.py).

Open the [notebook](software/demo.ipynb) or its [PDF export](software/demo.pdf).
