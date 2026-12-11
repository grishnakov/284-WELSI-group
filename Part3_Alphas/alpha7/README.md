# Alpha 7 — Virtual PCIe device

Hardware and software. The accelerator RTL is exposed through a simulated PCIe device and a Linux guest driver.

Run these commands(../../README.md#running-the-hardware) from `hardware/sim/`. The standalone RTL demo checks BAR0 identity, a DMA reset command, empty job completion and interrupt acknowledgement. For the Verilated DMA path and the QEMU guest build and demo, follow the working PCIe README. The notebook records the smoke output and points to the full run.

[PCIe build and QEMU instructions](../../pcie/README.md), [driver](../../pcie/driver/), and [Python runtime](../../pcie/python/).

Open the [notebook](software/demo.ipynb) or its [PDF export](software/demo.pdf).
