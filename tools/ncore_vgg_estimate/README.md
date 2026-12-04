# Whole-VGG16 N-core estimate

```bash
WELSI_COMPILER_ROOT=<checkout with host spill> python est_layer.py <layer> 1,8,4,2,6 > est/<layer>.jsonl
python assemble.py  # reads est/*.jsonl and prints per-layer and whole-network estimates
```

`est_layer.py` compiles one VGG16-sq layer (image 0, 24-bit psums, automatic mode selection) as a one-op graph at full width and at one core's slice for each N. It prints static cycle estimates, which match the corresponding RTL schedules.

The recorded estimates used compiler snapshot `fcb3904`. `assemble.py` contains the single-core per-layer cycle counts from that snapshot's whole-network compile. The final measured N-core results are in `docs/results.md`.
