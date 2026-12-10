# Alpha 6 — Eight cores on one chip

Hardware and software. Cores share control words while retaining separate data lanes and memories.

Run these commands(../../README.md#running-the-hardware) from `hardware/sim/`. The standalone two-core demo broadcasts a schedule and checks both data lanes. The full-network eight-core run measured 7.82× fewer cycles than one core under the same flow.

[N-core top](../../hardware/rtl/system/ncore_top.v), [multicore compiler](../../software/compiler/multicore.py), and [network runner](../../tools/ncore_network.py).

Open the [notebook](software/demo.ipynb) or its [PDF export](software/demo.pdf).
