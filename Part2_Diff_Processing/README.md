# Part 2 — Differential video processing

Run these commands(../README.md#running-the-hardware) from `sim/`. The testbench runs both full-frame schedules against the same 24-bit RTL and verifies Y0 through Y3 without ReLU.

| Schedule | Array passes | Simulation cycles |
| --- | ---: | ---: |
| Differential | 720 | 46,069 |
| Conventional | 1,152 | 65,857 |

The host computes each delta as `clip(Xi - X0, -8, 7)`. The two X0 nibble passes use unsigned 4-bit activations. The three delta passes use signed 4-bit activations. A tile/tap's weights stay loaded across all its passes. For the supplied frames, the delta range is −7 to 7, saturation is 0%, and every reconstructed value matches direct 8-bit convolution.

The four original frames and course-named weight files are in `sim/`. The generator uses the same weights from `w_int.npy` and packs the planes, per-pass psums, and tile outputs in `gen/tile00.txt` through `gen/tile15.txt`. The assembled schedules consume these inputs as control and data words in `differential/program.txt` and `conventional/program.txt`, with goldens in the corresponding `expect.txt` files. Regenerate from `sim/` with NumPy installed.

```sh
python3 gen_video.py --frames . --export . --out gen --regress . --full-regress .
python3 assemble_prog.py video_diff.cmd --out differential --psum-bw 24 --static
python3 assemble_prog.py video_conventional.cmd --out conventional --psum-bw 24 --static
```

The full run is slow under Icarus. For a quicker local replay with Verilator, run from the same directory.

```sh
video_build=$(mktemp -d)
verilator --binary --timing -j 4 -Wno-fatal --top-module core_tb \
  --Mdir "$video_build" -f filelist
"$video_build/Vcore_tb"
```

See the [working RTL](../hardware/rtl/), [video generator](../tools/gen_video.py), and [accuracy and cycle measurements](../docs/results.md#differential-video).
