# Alpha 3 — Extended SFU

Hardware and software. Integer requantization folds normalization into the SFU. Max-pool and xmem write-back support layer chaining.

Run these commands(../../README.md#running-the-hardware) from `hardware/sim/`. The packaged fused requantization and pool program checks 19 values including the write-back checks, and the player verifies the xmem write-back path. For the separate chaining regression, run `make -C hardware regress-static` at the repo root and look for `chain_xsrc`.

[SFU RTL](../../hardware/rtl/sfu/), [integer reference and sweep](../../software/qvgg/requant.py), and [fused program](../../hardware/compiled/examples/pool_fuse_conv_pool.cmd).

Open the [notebook](software/demo.ipynb) or its [PDF export](software/demo.pdf).
