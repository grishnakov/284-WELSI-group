# Part 1 — 4-bit VGG16 and weight-stationary core

The training and verification notebook is in [software/](software/). Its verification cells use the committed squeezed-layer export and can rerun CIFAR-10 evaluation when the trained checkpoint is present.

The [hardware](hardware/) demo drives the combined WS/OS core in WS mode. Its corelet includes the OS IFIFO as an extension to the template hierarchy. The activation and psum SRAMs are in `core.v`, outside the FPGA-mapped `corelet.v`.
