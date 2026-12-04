# Compiled models with OS and per-layer mode selection: results

The backend emits output-stationary (OS) code and chooses WS or OS per layer (`backend.compile_graph(mode=)`, `software/compiler/README.md` "OS and mode selection"). OS reads the graph input from host-packed im2col words, and every chained layer through the transposed L0 write (`l0_tr`).

Every run below is real RTL (`make prog`, `core_prog_tb`, STUBS=none) at psum_bw 24, statically scheduled (`assemble_prog.py --static`, played with `+static`): no WAIT bits, cycles = program lines + 2, and the player fails any program that is one idle word short. The models use the checkpoints in `software/compiler/checkpoints/` and CIFAR-10 test images. Raw data, per-layer stats included: [`results_os.json`](results_os.json). This file does not replace [`RESULTS.md`](RESULTS.md) (the WS-only results).

## Summary: WS only, `auto`, and OS everywhere

Measured 2026-12-01 with tight static placement (`hardware/docs/interfaces.md` §10.1), WS gather, and shared im2col words (`software/compiler/README.md`, "Plan search, WS gather, shared im2col words"). Image 0, real RTL. Speedup = WS-only cycles / `auto` cycles. `os` puts OS on every layer that has an OS plan (chained layers through `l0_tr`). Utilisation = useful MACs / (64 · cycles). All modes compute the same MACs and the same outputs; the last two columns are the tight placement without the gather and the shared im2col words, and the previous, sequential static schedule (2026-11-30).

| Model | WS-only cycles | auto cycles | Speedup | `os` (all OS) cycles | WS util. | auto util. | WS bus words | auto bus words | auto layer modes | `os` layer modes | tight alone: WS / auto / `os` | sequential: WS / auto / `os` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `lenet16` | 24,788 | 19,101 | 1.30× | 42,512 | 20.99% | 27.24% | 1,830 | 1,714 | OS/WS/WS/WS | OS/OS/OS/OS | 26,228 / 20,616 / 43,091 | 59,971 / 42,221 / 54,139 |
| `lenet32` | 126,780 | 104,086 | 1.22× | 170,577 | 27.32% | 33.28% | 5,172 | 4,786 | OS/WS/WS/WS | OS/WS/OS/OS | 131,676 / 110,602 / 175,077 | 307,921 / 240,551 / 277,867 |
| `mlp` | 28,436 | 20,791 | 1.37× | 22,666 | 2.83% | 3.87% | 6,716 | 7,388 | OS/WS/WS | OS/OS/OS | same programs | 55,270 / 30,326 / 31,382 |
| `bottleneck` | 23,954 | 18,267 | 1.31× | 35,186 | 15.58% | 20.43% | 2,331 | 2,215 | OS/WS/WS/WS/WS/WS | OS/OS/OS/OS/OS/OS | 24,998 / 19,347 / 35,726 | 55,719 / 37,943 / 46,159 |

Every run PASSes with `static ok` and cycles = the backend's estimate, and the hardware's prediction equals the 4-bit torch model's (the `auto` runs of `lenet16`, `lenet32` and `bottleneck` with every code word checked, `check="layer"`, which costs no extra cycle in the tight placement; the WS-only runs of `lenet16` and `bottleneck` also with `layer`, the other WS-only and `os` runs with `final`; raw data in [`results_plan.json`](results_plan.json); `mlp`'s programs are unchanged by the compiler change and keep the tight-placement runs). WS gather and shared im2col words take 3.7–5.5% off WS-only, 5.6–7.3% off `auto` and 1.3–2.6% off `os` on the three CNNs (`mlp` has no 3×3 layer: unchanged), and `auto` keeps the same layer modes. The tight placement makes the WS-only programs 1.9–2.3× shorter, the `auto` programs 1.5–2.2× (2.05× `lenet16`, 2.17× `lenet32`, 1.46× `mlp`, 1.96× `bottleneck`) and the `os` programs 1.3–1.6×. `auto` picks the same modes as before: OS for the first layer, WS for every chained layer. The per-layer mode selection now gains **1.22–1.37×** over WS-only (1.19–1.37× with the tight placement alone) (1.28–1.82× with the sequential schedule): WS gained more from the tight placement than OS, because its sequential schedule wasted more (2-cycle OFIFO reads on every stored pixel, a quiet wait after every weight load). `os` is now slower than WS-only on three of the four models (all but `mlp`), because OS through `l0_tr` is bound by the 9-cycle transposed L0 write, which no schedule shortens (next table).

**Cost of OS.** With one block of K im2col words per tile of 8 output positions, OS cost more bus words (+450 for `lenet16`, +424 `bottleneck`, +1,942 `lenet32`, +672 `mlp` with `auto`): for a 3-channel 3×3 layer that is 27 words per 8 positions against about 1 per padded pixel in WS. With the words shared between kernel rows the host loads Kw · Ci = 9 words per input row of 8 positions, about as many as WS's one word per padded pixel (`lenet16` first layer: 324 input words in both modes), and OS's first-layer weights are K = 27 words per output group against 72 for WS's 9 passes of 8 words. So `auto` now loads **fewer** bus words than WS-only on the three CNNs (−116 `lenet16`: 90 weight words and 2 `PARAMS` loads; −386 `lenet32`, whose WS first layer also reloads halo rows in 4-row bands; −116 `bottleneck`). `mlp`'s first layer is a Linear on the flattened input (one position, no kernel rows to share): still +672. The earlier trade-off—OS wins on cycles and WS on bus words—still holds for `mlp`, but not for the CNNs (`docs/results.md`). `l0_tr` layers load no activations; their weights take K words per output group, the same count as WS's 8 per pass.

## Per layer

Estimated cycles of each layer in each mode on its own (`stats["layers"]`, `est_cycles_ws` / `est_cycles_os`: `compiler/cycles.py` places the layer's commands with the assembler's tight static placement from an idle core; this is what the selector compares). With the tight placement neighbouring layers overlap, so these do not add up to the program; the exact program total is `stats["est_cycles"]` (= RTL cycles), and each layer's cost in place is `est_marginal`.

| Model | Layer | Kind | OS source | Mode (auto) | Est. WS | Est. OS | OS / WS | Sequential OS / WS | Tight alone: WS / OS | No OS plan because |
|---|---|---|---|---|---|---|---|---|---|---|
| `lenet16` | 0 | conv | host | OS | 12,456 | 6,765 | 0.54 | 0.41 | 12,960 / 7,344 | - |
| `lenet16` | 4 | conv | `l0_tr` | WS | 6,292 | 21,800 | 3.46 | 1.57 | 6,796 / 21,800 | - |
| `lenet16` | 8 | conv | `l0_tr` | WS | 4,912 | 11,360 | 2.31 | 1.17 | 5,344 / 11,360 | - |
| `lenet16` | 13 | linear | `l0_tr` | WS | 1,125 | 2,588 | 2.30 | 1.35 | 1,125 / 2,588 | - |
| `lenet32` | 0 | conv | host | OS | 49,576 | 26,878 | 0.54 | 0.43 | 50,440 / 29,362 | - |
| `lenet32` | 4 | conv | `l0_tr` | WS | 47,860 | - | - | - | 49,876 / - | no OS band plan fits xmem / pmem |
| `lenet32` | 8 | conv | `l0_tr` | WS | 24,856 | 85,568 | 3.44 | 1.54 | 26,872 / 85,568 | - |
| `lenet32` | 13 | linear | `l0_tr` | WS | 4,485 | 10,268 | 2.29 | 1.33 | 4,485 / 10,268 | - |
| `mlp` | 1 | linear | host | OS | 27,008 | 19,359 | 0.72 | 0.52 | 27,008 / 19,359 | - |
| `mlp` | 3 | linear | `l0_tr` | WS | 1,140 | 2,636 | 2.31 | 1.36 | 1,140 / 2,636 | - |
| `mlp` | 6 | linear | `l0_tr` | WS | 285 | 668 | 2.34 | 1.45 | 285 / 668 | - |
| `bottleneck` | 0 | conv | host | OS | 12,384 | 6,693 | 0.54 | 0.41 | 12,888 / 7,233 | - |
| `bottleneck` | 4 | conv | `l0_tr` | WS | 492 | 1,478 | 3.00 | 1.92 | 492 / 1,478 | - |
| `bottleneck` | 7 | conv | `l0_tr` | WS | 3,350 | 11,252 | 3.36 | 1.59 | 3,602 / 11,252 | - |
| `bottleneck` | 11 | conv | `l0_tr` | WS | 656 | 1,536 | 2.34 | 1.54 | 656 / 1,536 | - |
| `bottleneck` | 14 | conv | `l0_tr` | WS | 5,944 | 11,648 | 1.96 | 1.06 | 6,232 / 11,648 | - |
| `bottleneck` | 18 | linear | `l0_tr` | WS | 1,125 | 2,588 | 2.30 | 1.35 | 1,125 / 2,588 | - |

**Which layers could use OS, and why most do not.** The graph-input layer of every model (host im2col words): 1.4–1.9× faster than WS (2.0–2.4× with the sequential schedule), and chosen. Every chained layer except one can use OS through the transposed L0 write (`rtl/buffers/l0.v`, `tr`, control bit 42, tested by `l0_tb`). Those layers stay WS in `auto`, and the gap widened: OS through `l0_tr` is now **1.96–3.46×** slower than WS on them (1.87–3.21× with the tight placement before the WS gather, 1.06–1.92× with the sequential schedule). One pixel word fills one L0 row with 8 entries and takes a 9-cycle slot (xmem read, `wr` + `tr`, 8 busy cycles), so a tile with K reduction steps needs about 9K cycles to fill L0; the tight placement already overlaps the executes with that fill and loads the IFIFO weights in the busy cycles, so the 9-cycle slot is the bound. WS, by contrast, lost its 2-cycle OFIFO reads, its quiet waits and its fill-then-execute order. `lenet32` layer 4 (16→32 on 16×16) has no OS plan at all: its input (648 words) and output map (400 words) fit the 1,024-word activation region only by overlapping, and the OS planner does not overlap maps. OS through `l0_tr` would win only if L0 took a transposed word every cycle (one hold register per row instead of one shared; an RTL change that is not implemented).

## All runs

Tight static placement with WS gather and shared im2col words, real RTL, 2026-12-01 (current checkpoints of `software/compiler/checkpoints/`). Every run PASSes with `static ok`; cycles = the backend's estimate = program lines + 2. "Tight alone" omits WS gather and shared im2col words (`mlp`'s programs are unchanged); the last column is the sequential static schedule (`RESULTS.md` / the 2026-11-30 runs of this file; `-` where there was none).

| Model | Image | Check | Mode | Layer modes | Result | Cycles | Lines | Estimate | Checks | Bus words | Utilisation | Pred. RTL | Pred. torch | Label | Sim (min) | Tight alone | Sequential cycles |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `lenet16` | 0 | final | ws | WS/WS/WS/WS | PASS | 24,788 | 24,786 | 24,788 | 883 | 1,830 | 20.99% | cat | cat | cat | 4.9 | 26,228 | 59,971 |
| `lenet16` | 0 | final | os | OS/OS/OS/OS | PASS | 42,512 | 42,510 | 42,512 | 883 | 1,714 | 12.24% | cat | cat | cat | 0.9 | 43,091 | 54,139 |
| `lenet16` | 0 | final | auto | OS/WS/WS/WS | PASS | 19,101 | 19,099 | 19,101 | 883 | 1,714 | 27.24% | cat | cat | cat | 2.6 | 20,616 | 42,221 |
| `lenet16` | 1 | final | ws | WS/WS/WS/WS | PASS | 24,788 | 24,786 | 24,788 | 883 | 1,830 | 20.99% | ship | ship | ship | 5.4 | 26,228 | 59,971 |
| `lenet16` | 1 | final | auto | OS/WS/WS/WS | PASS | 19,101 | 19,099 | 19,101 | 883 | 1,714 | 27.24% | ship | ship | ship | 2.8 | 20,616 | 42,221 |
| `lenet16` | 2 | layer | ws | WS/WS/WS/WS | PASS | 24,788 | 24,786 | 24,788 | 1,763 | 1,830 | 20.99% | ship | ship | ship | 4.9 | 26,228 | 60,851 |
| `lenet16` | 2 | layer | auto | OS/WS/WS/WS | PASS | 19,101 | 19,099 | 19,101 | 1,763 | 1,714 | 27.24% | ship | ship | ship | 2.7 | 20,616 | 43,101 |
| `lenet32` | 0 | final | ws | WS/WS/WS/WS | PASS | 126,780 | 126,778 | 126,780 | 4,163 | 5,172 | 27.32% | cat | cat | cat | 27.0 | 131,676 | 307,921 |
| `lenet32` | 0 | final | os | OS/WS/OS/OS | PASS | 170,577 | 170,575 | 170,577 | 4,163 | 4,786 | 20.31% | cat | cat | cat | 15.0 | 175,077 | 277,867 |
| `lenet32` | 0 | final | auto | OS/WS/WS/WS | PASS | 104,086 | 104,084 | 104,086 | 4,163 | 4,786 | 33.28% | cat | cat | cat | 19.0 | 110,602 | 240,551 |
| `lenet32` | 1 | final | ws | WS/WS/WS/WS | PASS | 126,780 | 126,778 | 126,780 | 4,163 | 5,172 | 27.32% | ship | ship | ship | 28.7 | 131,676 | 307,921 |
| `lenet32` | 1 | final | auto | OS/WS/WS/WS | PASS | 104,086 | 104,084 | 104,086 | 4,163 | 4,786 | 33.28% | ship | ship | ship | 20.9 | 110,602 | - |
| `mlp` | 0 | final | ws | WS/WS/WS | PASS | 28,436 | 28,434 | 28,436 | 15 | 6,716 | 2.83% | cat | cat | cat | 0.3 | same program | 55,270 |
| `mlp` | 0 | final | os | OS/OS/OS | PASS | 22,666 | 22,664 | 22,666 | 15 | 7,388 | 3.55% | cat | cat | cat | 0.5 | same program | 31,382 |
| `mlp` | 0 | final | auto | OS/WS/WS | PASS | 20,791 | 20,789 | 20,791 | 15 | 7,388 | 3.87% | cat | cat | cat | 0.3 | same program | 30,326 |
| `mlp` | 1 | final | ws | WS/WS/WS | PASS | 28,436 | 28,434 | 28,436 | 15 | 6,716 | 2.83% | ship | ship | ship | 0.2 | same program | 55,270 |
| `mlp` | 1 | final | auto | OS/WS/WS | PASS | 20,791 | 20,789 | 20,791 | 15 | 7,388 | 3.87% | ship | ship | ship | 0.3 | same program | 30,326 |
| `bottleneck` | 0 | final | ws | WS/WS/WS/WS/WS/WS | PASS | 23,954 | 23,952 | 23,954 | 947 | 2,331 | 15.58% | dog | dog | cat | 4.2 | 24,998 | 55,719 |
| `bottleneck` | 0 | final | os | OS/OS/OS/OS/OS/OS | PASS | 35,186 | 35,184 | 35,186 | 947 | 2,215 | 10.61% | dog | dog | cat | 1.0 | 35,726 | 46,159 |
| `bottleneck` | 0 | final | auto | OS/WS/WS/WS/WS/WS | PASS | 18,267 | 18,265 | 18,267 | 947 | 2,215 | 20.43% | dog | dog | cat | 2.6 | 19,347 | 37,943 |
| `bottleneck` | 1 | final | ws | WS/WS/WS/WS/WS/WS | PASS | 23,954 | 23,952 | 23,954 | 947 | 2,331 | 15.58% | ship | ship | ship | 3.7 | 24,998 | 55,719 |
| `bottleneck` | 1 | final | auto | OS/WS/WS/WS/WS/WS | PASS | 18,267 | 18,265 | 18,267 | 947 | 2,215 | 20.43% | ship | ship | ship | 2.3 | 19,347 | 37,943 |
| `bottleneck` | 2 | layer | ws | WS/WS/WS/WS/WS/WS | PASS | 23,954 | 23,952 | 23,954 | 1,891 | 2,331 | 15.58% | ship | ship | ship | 4.6 | 24,998 | 56,663 |
| `bottleneck` | 2 | layer | auto | OS/WS/WS/WS/WS/WS | PASS | 18,267 | 18,265 | 18,267 | 1,891 | 2,215 | 20.43% | ship | ship | ship | 2.3 | 19,347 | 38,887 |

`final` checks the last op's raw sums on `sfp_out` plus every x_src code write-back (CHECK_XSRC). `layer` also checks every code word of every layer in xmem, OS layers included. With the tight placement a check word only needs an idle cycle of its port, so `layer` runs take exactly the cycles of `final` runs (the sequential schedule added one cycle per check). The schedule depends on neither the data nor the weights: every image of a model takes the same cycles. Sim wall time: Icarus 12, up to 12 simulations in parallel on 20 shared cores.

## M1 through the compiler

The squeezed VGG layer of M1 (`features[27]`: 8→8, 3×3, padding 1, 4×4 output) compiled from `hardware/model_export/x_int.npy` and `w_int.npy` as a Conv with no requant and `relu=True` (ACC_RELU). Before simulation, `run.compile_m1` checks that the program's 16 `sfp_out` expectations are the words of `hardware/vectors/out.txt` bit for bit (psum_bw 16, the 16-bit lanes of `out.txt`). Static schedule, real RTL:

| Mode | Layer modes | Result | Cycles | Lines | Checks | `sfp_out` checks = `out.txt` | Utilisation |
|---|---|---|---|---|---|---|---|
| `ws` | WS | PASS, static ok | 646 (tight alone 700, seq. 1,453) | 644 | 17 | 16 / 16 | 22.29% |
| `os` | OS | PASS, static ok | 564 (tight alone 588, seq. 850) | 562 | 17 | 16 / 16 | 25.53% |
| `auto` | OS | PASS, static ok | 564 (tight alone 588, seq. 850) | 562 | 17 | 16 / 16 | 25.53% |

`make regress` plays both programs (`cc_m1`, `cc_m1_os`, psum_bw 16), so the milestone M2 criterion "a compiled WS program reproduces M1" is a regression line.

## Backend unit cases

`software/tests/test_compiler_backend.py` cases, `check="layer"`, psum_bw 24, static, real RTL. All PASS in every mode listed; each count equals the backend's estimate (and the WAIT-bit run, for the programs that existed before `l0_tr`).

| Case | What | WS cycles | `os` cycles | Layer modes in `os` | `auto` picks | `auto` cycles | `auto` speedup over WS | Checks | Tight alone: WS / `os` / `auto` | Sequential: WS / `os` / `auto` picks |
|---|---|---|---|---|---|---|---|---|---|---|
| `conv3x3_c8` | 3×3 conv 8→8, 4×4 | 663 | 581 | OS | OS | 581 | 1.14× | 33 | 717 / 605 / 605 | 1,499 / 896 / OS |
| `conv_signed_c3_co16` | signed Ci=3 → Co=16, 5×5 | 1,655 | 845 | OS | OS | 845 | 1.96× | 101 | 1,799 / 845 / 845 | 4,016 / 1,505 / OS |
| `conv_ci16` | Ci=16 → 8, 4×4 | 1,284 | 1,061 | OS | OS | 1,061 | 1.21× | 33 | 1,392 / 1,109 / 1,109 | 2,894 / 1,582 / OS |
| `conv1x1` | 1×1 conv 8→8, 5×5 | 168 | 283 | OS | WS | 168 | 1.00× | 51 | 168 / 283 / 168 | 346 / 488 / WS |
| `conv_pool` | conv + requant + 2×2 pool | 1,145 | 1,387 | OS | **WS** | 1,145 | 1.00× | 91 | 1,235 / 1,387 / 1,235 | 2,744 / 2,142 / OS |
| `chain2` | two chained convs | 1,679 | 3,879 | OS/OS (`l0_tr`) | **WS/WS** | 1,679 | 1.00× | 101 | 1,823 / 3,879 / 1,823 | 4,032 / 5,027 / OS/WS |
| `linear_final` | conv + pool, Linear 32→10 raw | 971 | 1,268 | OS/OS (`l0_tr`) | OS/WS | 893 | 1.09× | 43 | 1,025 / 1,292 / 917 | 2,083 / 1,726 / OS/WS |
| `mixed` | signed conv 3→16, conv 16→8 + pool, Linear 128→24, Linear 24→10 | 8,368 | 16,926 | OS/OS/OS/OS (`l0_tr`) | OS/WS/WS/WS | 6,677 | 1.25× | 425 | 8,872 / 17,052 / 7,055 | 20,461 / 21,031 / OS/WS/WS/WS |
| `big_batched` | Ci=16, 10×10 | 4,692 | 6,247 | OS | **WS** | 4,692 | 1.00× | 201 | 5,316 / 6,247 / 5,316 | 12,391 / 9,324 / OS |
| `stream_overlap` | 160-word act region, 3 layers | 8,195 | 6,529 | OS/WS/WS (overlapping maps: no OS plan) | OS/WS/WS | 6,529 | 1.26× | 577 | 8,717 / 6,889 / 6,889 | 19,826 / 14,234 / OS/WS/WS |

Real RTL, 2026-12-01 (`python software/tests/test_compiler_backend.py --run --mode ws|os|auto <cases>`), every run PASS with cycles = estimate. With the tight placement the selector's choice changed on three cases (bold): `conv_pool` and `big_batched` (one conv on the graph input) and `chain2`'s first layer are now faster in WS, because the tight placement removed more from WS (2-cycle OFIFO reads, quiet waits) than from OS. The cases where OS keeps a large lead are those with few input channels (`conv_signed_c3_co16`: a WS pass carries 3 of 8 rows). With WS gather and shared im2col words (the previous column omits them) every case with a 3×3 kernel on a map of more than one row gets shorter in WS (5–12%), the graph-input OS layers with Wo dividing or a multiple of 8 get shorter in OS (`conv3x3_c8`, `conv_ci16`, `linear_final`, `mixed`, `stream_overlap`), and the selector makes the same choices.

## Regression and checks

Current verification results are collected in `docs/results.md`.

| Check | Result |
|---|---|
| `make regress` | 33 passed, 0 failed, 5 skipped |
| `make regress-static` | 33 passed, 0 failed, 5 skipped |
| `make compile` | all tops elaborate |
| `make units` | 12 TB_PASS (including `l0_tb`, transposed writes) |
| `software` pytest | 169 passed, 22 skipped (the RTL-gated cases; the CIFAR ones ran) |

Additional regression programs in `hardware/compiled/examples/`: `m1_ws.cmd`, `m1_os.cmd` (psum_bw 16); `os_conv_signed_c3_co16.cmd` (OS, signed input, two output groups, PARAMS + REQUANT); `auto_linear_final.cmd` (OS conv + pool, `CONFIG mode=WS` at the layer boundary, WS Linear with raw sums: a mode switch in one run); and `os_tr_chain2.cmd` (two chained OS convs, the second through the transposed L0 write: the first core-level `l0_tr` program).

**Assembler support** (`tools/assemble_prog.py`): `GEMM_TILE OS` accepts `tr=<K pixel-word addresses>` instead of `act=`. Each word takes a 9-cycle slot (xmem read; `l0_wr` + `l0_tr` with the word, plus an xmem read of the chunk's next weight; `ififo_wr` of that weight; 6 idle while L0 is busy), followed by the chunk's execute words as before. The static `Timing` model counts a transposed word as one L0 entry per row (it raised an error on `l0_tr` before). Existing commands and programs are unchanged. With the tight static placement (2026-12-01, `tools/static_sched.py`) a transposed word still takes its 9-cycle slot, but the tile's executes overlap the slots instead of waiting for the whole chunk (`cc_os_tr_chain2`: 3,879 cycles, 5,027 sequential).

## How to reproduce

From the repository root, CPU only (CIFAR-10 in `software/data/`, or `--data DIR` / `W284_CIFAR_ROOT`):

```sh
# the summary and all-runs tables (lenet32 is the long one, 20-30 min per mode)
software/.venv/bin/python tools/compile_model.py --all --image-index 0 --mode ws,os,auto --jobs 12
software/.venv/bin/python tools/compile_model.py --model lenet16,mlp,bottleneck --image-index 1 --jobs 3
software/.venv/bin/python tools/compile_model.py --model lenet16,bottleneck --image-index 2 --check layer --jobs 2
# M1 against hardware/vectors/out.txt
software/.venv/bin/python tools/compile_model.py --m1 --mode ws,os,auto --jobs 3
# backend unit cases in RTL, ws and os (from software/)
W284_RTL=1 .venv/bin/python -m pytest tests/test_compiler_backend.py -k rtl
```

Runs other than `--mode auto` go to `hardware/build/compiled/<model>_<mode>_img<i>/`; `--no-static` keeps the WAIT bits (same cycle counts).
