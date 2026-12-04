# welsi: PyTorch on the WELSI PCIe device

The `welsi` Python package (`pcie/python/`) runs the four trained example models of `software/compiler` on the WELSI device: through `/dev/welsi0` in the QEMU guest (`PciTransport`), or in-process through the Verilated device model `libwelsidev.so` (`SimTransport`). It is pure Python. It needs only `numpy` and `torch`, and it ships the compiler, the assembler and the checkpoints inside the wheel. The contract is `pcie/docs/device.md`: §4 and §5 cover the encoder, §7 the modelled link and hardware time (contract v1.1, wheel 0.2.0), and §9.3 is the final gate.

```python
import welsi
from welsi.data import load_model, cifar_test

model, shape, prep = load_model("lenet16")                # trained 4-bit model, (3, 16, 16), CIFAR preprocessing
cm = welsi.compile(model, shape, check="layer")           # compiles once: frontend, backend, assembler, encoder
xs, ys = cifar_test("/data")
logits = cm(prep(torch.from_numpy(xs[:8])))               # float64 [8, 10], one device run per image
cm.last_stats      # cycles, job_clocks, hw_time, entries, captures, checked, device_wall, python_overhead, mismatches, per_image
cm.graph           # the compiler's ir.Graph
```

## How it works

**Compile (once).** `frontend.from_torch` builds the graph. `backend.compile_graph` runs on a fixed pseudo-random input, under a trace (`welsi.trace`). `welsi.asm.assemble` then assembles the program in memory. It imports `tools/assemble_prog.py` and `tools/static_sched.py` and does what `assemble_prog.py --static` does: the tight placement (`static_sched.place`, the default of the assembler and of the compiler's own flow), or the sequential one where `static_sched.tight_capable` keeps it, so the output is byte-identical to the CLI's `program.txt` (`--placement seq` is available too). The traced command list is assembled once and the true words substituted: the placement does not depend on the data (tested against a plain compile). Finally `welsi.progbin.encode` turns the program into `struct welsi_cmd` entries plus a table of the captures the device will return and of the check each one verifies.

**The trace.** The program schedule does not depend on the data, so only the load-bus words that carry input codes change from one input to the next. To find exactly which words those are, and which tensor element every checked lane is, the backend runs with four of its module functions wrapped:

- `evaluate` returns its values with a tag in bits 32 and up. The low bits still hold the true value, so every masked 4-bit or 24-bit lane is unchanged.
- `vec` packs the true values and returns a placeholder token when any lane carried a tag.
- `_emit_pixel_out` and `_emit_pool` mark each REQUANT or POOL write-back with the tags of the code word it writes.

`trace.resolve` puts the true words back. Tests show that the command list is identical to an unwrapped compile.

The trace yields two maps:

- **Patch map:** the program lines that carry input words, and the input element on each of their 8 lanes.
- **Check map:** the reference tensor and element behind every captured lane. The tensor is the input, `<op>:prepool`, or an op output, as named by `reference.run(..., keep_acc=True)`.

The tight placement overlaps commands, so a command's words are not a range of lines. The maps find them another way: LOAD words and the code write-backs through the program's xmem writes, which the placement keeps in command order (`Program.xwrites`, checked against the assembler's sequential pass), and every expect value through its placeholder text in the traced assembly (`welsi.asm.expect_positions`). A capture's reference value is that of the check it verifies (device.md §4), wherever its entry is.

Each compile checks itself: the maps must reproduce the compiled input words and every expect value.

**Forward, per image:**

1. `frontend.input_codes` quantizes the input on the host.
2. The input words are patched into a copy of the cached command array, and the array is submitted.
3. The device must return exactly the captures that were asked for, with the right kinds, tags and order.
4. The final raw sums are decoded from the `CAP_SFP` results, and `reference.logits` turns them into float64 logits.
5. With `check != "none"`, every captured lane is compared with `reference.run` for that input. Any difference raises `welsi.CheckMismatch`, or with `on_mismatch="record"` it is only recorded.

**Host-spilled programs** (VGG16-sq; measured results in `../../docs/results.md`): when the compiler keeps a feature map in host RAM, some `LOAD` words carry codes the device itself wrote earlier (the trace gives them the tags of that layer's output). `CompiledModel.segments` cuts the stream into jobs, before the first such word whose producing `CAP_XD` capture is in the current job. `run_codes` plays the jobs in order; after each job the captured codes fill the host copy of the tensors (a layer without max-pool writes its outputs as REQUANT write-backs, whose tags are its pre-pool tensor's: `alias`), and the next job's words are patched from it. So every layer's input is what the core produced, not the reference; the comparison with `reference.run` comes afterwards, as for any program. The device keeps core and SRAM state between jobs (device.md 2). `check="none"` keeps the XD captures of such a program. `commands_for_codes` gives the whole stream with the reference codes in those words (what a correct device produces; the `core_prog_tb` view).

**Check modes:**

| Check | Captures |
|---|---|
| `final` | The final raw sums (`CAP_SFP`), every code write-back (`CAP_XD`, compared with the reference codes) and `mode_err` |
| `layer` | Also every code word every layer writes, read back from xmem (`CAP_XQ`: the backend's `XMEM_CHECK` peeks, turned into reads as device.md §4 says) |
| `none` | Only the `CAP_SFP` captures the logits need |

Models the frontend cannot lower raise its `NotImplementedError`.

**Encoder** (`welsi.progbin`, device.md §5). The flags map as follows:

| Flag | Encoding |
|---|---|
| RESET | `WELSI_CMD_RESET` |
| CHECK_SFP | `CAP_SFP` |
| CHECK_XSRC | `CAP_XD`, only on an `x_src` = 1 xmem write |
| CHECK_MODE_ERR | `CAP_STAT` |
| CHECK_XMEM / CHECK_PMEM | A real read plus `CAP_XQ` / `CAP_PQ`, placed by the check resolution of §4 (below) |
| WAIT bits | Refused |

`tag` is the 0-based index of the command entry, the same as `welsi-play`.

The device has no backdoor into the SRAMs, and under the tight placement a check line's port may sit between a read and the `acc` or FIFO write that consumes it, or the check may be on the write that replaces the word. The check resolution of device.md §4 (`welsi.progbin`, identical to `welsi-play`) therefore verifies each CHECK_XMEM / CHECK_PMEM:

- **exact**: the line reads the word already, or its idle port gets the read and nothing consumes the SRAM output before the next real read (or the last real read was of the same, unchanged word);
- **later / earlier**: else a read in another idle, safe cycle while the word stands (between the write before the check and the next write of the address), chosen by maximum bipartite matching over all checks of the port;
- **source**: else the capture of the write that produced the word (`CAP_XD` for xmem, `CAP_SFP` when the pmem write stores `sfp_out`);
- **unverifiable**: else (a psum store from the OFIFO with no free cycle): `Encoded.unverifiable()` names it, `welsi.play` prints it, the runtime warns at compile time.

`Encoded` has one row per capture (`cap_*`, result order) and one per expect value (`chk_line`, `chk_flag`, `chk_expect`, `chk_cap`, `chk_how`). `Encoded.verify` compares every check through the capture that verifies it, and every XD with the first later XQ of its address before the address is written again. `Encoded.checks_text()` is the check map `welsi-play --dump-checks` writes, and `Encoded.tb_program()` the stream as a `core_prog_tb` program (`welsi-play --dump-tb`).

## API

| | |
|---|---|
| `welsi.open(path=None, link=None, clk_hz=None)` | `/dev/welsi0` if present, else `$WELSI_DEV_LIB`, else the `libwelsidev.so` bundled in a platform wheel, else (source tree) `pcie/build/sim/libwelsidev.so`. `path` may be a device node, a `.so`, or `"sim"`. `link` / `clk_hz` go to the simulator (in the guest the link is `guest-run --link`'s) |
| `welsi.compile(model, input_shape, device=None, check="final", mode="auto", on_mismatch="raise")` | Returns a `CompiledModel` (`torch.nn.Module`). `device=None` opens one at the first forward |
| `CompiledModel` | `forward(x)`, `forward_codes(codes)`, `last_stats` (per image also `jobs`), `history`, `graph`, `summary()`, `commands_for(x)` / `commands_for_codes(codes)` (the patched `welsi_cmd` array), `run_codes(dev, codes)` (the stream job by job, host-spilled words from the device's captures), `segments`, `build` (commands, program, encoded). `CompiledModel(None, shape, graph=g, hw_config=HwConfig(...))` compiles an `ir.Graph` directly |
| `PciTransport(path, timeout_ms)` / `SimTransport(lib, link=None, clk_hz=None)` | `info()` (ids, caps, `irq_mode`, `clk_hz`, `link`, `link_gen`, `link_width`), `run(cmds) -> (results, RunStats(cycles, err, cmd_done, wall, res_count, cycles_total, job_clocks, clk_hz))` with properties `hw_time` (= `job_clocks / clk_hz`, seconds) and `duty` (= `cycles / job_clocks`), `reset()`. `SimTransport` adds `set_link`, `set_clk_hz`, `mmio_read/write`, `step`, `busy`, `cycles`, `job_clocks`, and `run_mmio(cmds)`, which drives BAR0, the DMA callbacks and the interrupt itself. Its link: `link=` (`"gen4x4"`, `(1, 1)`, `"none"`), else `$WELSI_LINK`, else Gen4 x4; its clock: `clk_hz=`, else `$WELSI_CLK_HZ`, else 74 MHz |
| `welsi.asm` | `assemble(commands, placement="tight", fast=None)`, `read_program(dir)`, `Program.write(dir)`, `Program.xwrites`, `expect_positions(program)`. The tight placement goes straight to arrays (`static_sched.Placer.program_arrays`, xmem writes from `Placer.xw`); `fast=False` / `asm.FAST = False` is the original path (sequential expansion, text parsed back) |
| `welsi.progbin` | `encode(program, fast=None)` (numpy; `encode_slow` is the original per-line encoder), `Encoded.verify(results)`, `.accounting()`, `.unverifiable()`, `.checks_text()`, `.tb_program()`, `result_lanes` |
| `welsi.hw` | `welsi_hw.h` and `welsi_ioctl.h` in Python: registers, dtypes, ctypes structs, ioctl numbers; `parse_link`, `link_bytes_per_s`, `link_describe` (device.md §7) |

**Two kinds of time.** `RunStats.wall` (`device_wall`, the demo's `sim ms`) is how long the device call took here: Verilator simulation, plus QEMU and vfio-user in the guest. `RunStats.hw_time` (the demo's `hw ms`) is the modelled hardware time: the bus clocks the device was busy (`JOB_CLOCKS`, summed over the driver's jobs) at `CLK_HZ`, with the DMA data limited by the modelled PCIe link. Only the second says anything about the device.

`PciTransport` uses `fcntl.ioctl` with ctypes structs and has no compiled extension. The `welsi_run` buffer is larger than 1024 bytes, so `fcntl` passes it in place and the driver's outputs survive an `-EIO`. `RunStats.cycles` is the change in the `CYCLES` register since the previous run. The first run on a fresh transport uses `cmd_done` instead; the two are equal, since the device plays one entry per core clock.

## CLIs

```sh
python -m welsi.info [--device PATH]
python -m welsi.play DIR [--device PATH] [--dump-bin prog.bin] [--dump-res res.bin] [-q]   # program.txt/expect.txt, exit 0/1/2
python -m welsi.demo --model lenet16|lenet32|mlp|bottleneck --images 0:8 [--check layer] [--data DIR] [--device PATH]
                     [--link gen4x4|gen1x1|...|none] [--clk-hz HZ]                                           # link / clock: simulator only
```

The wheel also installs `welsi-info`, `welsi-demo` and `welsi-pyplay`; the `welsi-play` name stays with the C++ tool. `--data` is the directory that holds `cifar-10-batches-py`, and defaults to `$W284_CIFAR_ROOT`. `welsi.demo` prints the following for each image:

- label
- device prediction
- 4-bit torch prediction
- `match` when the logits are bit-identical to `reference.logits` and every checked value equals `reference.run`
- checks
- cycles
- `hw ms`: modelled hardware time of the run (`job_clocks / clk_hz`), and `duty`: the share of those clocks the core clock ran
- `sim ms`: wall time of the device call (simulation, not hardware), and `py ms`: host Python

`welsi.info` and the demo's header print the clock and the link (`Gen4 x4 (16 GT/s, 7.20 GB/s)`; in the guest the negotiated link from the driver). The run ends with a summary line with the modelled ms/image and images/s and the link, and exits with status 1 on any mismatch:

```text
modelled hardware: clock 74.000 MHz, link Gen4 x4 (16 GT/s, 7.20 GB/s)
hw ms = modelled hardware time of the device run (job_clocks / clk_hz); sim ms = wall time of the simulated device call (not hardware time); py ms = host Python
image  label       device      torch4b     ref        checks    cycles     hw ms    duty    sim ms     py ms
    0  cat         cat         cat         match   1763/1763     19099     0.282     92%      81.9       3.3
summary: lenet16 layer on pci, 4 images: 4/4 integer-reference match, 4/4 device = 4-bit torch, 4/4 correct; cycles/image 19099; modelled hw 0.282 ms/image = 3548 images/s (Gen4 x4 (16 GT/s, 7.20 GB/s), 74 MHz); simulation 82.6 ms/image, python 1.5 ms/image; PASS
```

`make link-table` (`tools/link_table.py`) compiles each model once and runs one image per link on fresh simulated devices: modelled ms and images/s per model and link, results checked byte-identical across links. The table is in [`../README.md`](../README.md#modelled-hardware-time).

## Build and test

```sh
make -C pcie/python venv        # pcie/build/python/venv: Python 3.12, torch, numpy, pytest (no torchvision, like the guest)
make -C pcie/python wheel       # pcie/build/python/dist/welsi-0.2.0-py3-none-any.whl
make -C pcie/python wheel-sim   # pcie/build/python/dist-sim/welsi-0.2.0-py3-none-linux_aarch64.whl (+ libwelsidev.so)
W284_CIFAR_ROOT=.../software/data make -C pcie/python test         # needs make -C pcie/sim lib for the device tests
W284_CIFAR_ROOT=.../software/data make -C pcie/python test-wheel   # pip install --no-deps into a fresh venv, rerun the tests there
make -C pcie/python test-rtl    # the encoded programs on the real RTL (Icarus)
make -C pcie/python guest       # tests/guest_demo.sh: wheel + demos in the QEMU guest through /dev/welsi0
make -C pcie/python link-table  # tools/link_table.py: modelled ms / image per model and link (LINK_CHECK=none|final|layer)
```

The wheel is built by `build_wheel.py`, using the standard library only. It is reproducible: fixed timestamps and sorted entries. It vendors `software/compiler` (with `checkpoints/*.pt`), `software/qvgg`, `tools/assemble_prog.py` with every `tools/` module it or the compiler imports (found by scanning their imports, transitively: `tools/static_sched.py` today) and `hardware/rtl/core_defs.vh` unchanged under `welsi/_vendor/`, mirroring the repository layout. `welsi/_vendor/VENDORED.txt` lists the commit and a sha256 for each file.

`qvgg/data.py` imports torchvision and PIL at module level for training. When they are missing, `welsi` puts stub modules in place while qvgg loads, then removes them again. `$WELSI_ROOT` points the runtime at another tree with the same layout.

**Tests** (`tests/`, pytest):

| File | What it checks |
|---|---|
| `test_layout.py` | Every `welsi_hw.h` define, struct sizes (16 and 32 bytes; `welsi_info` 32, `welsi_run` 56 at v1.1), offsets and ioctl numbers, against a C program compiled against `pcie/include`; the v1.1 fields (`clk_hz`, `link_speed`, `link_width`, `rsvd`, `job_clocks`) and the field lists of both ioctl structs as written in the header; the link rates of device.md §7 |
| `test_asm.py` | In-memory assembly is byte-identical to `assemble_prog.py --static`, tight and `--placement seq`, on every `hardware/compiled/examples` and `hardware/regress` command file and on compiled models; xmem writes in command order |
| `test_progbin.py` | Encoder round trip, the check resolution case by case (exact, a read the next `l0_wr` / `ififo_wr` / `acc` would consume moved, same-word reads, a check on a write, source XD and SFP, an OFIFO store unverifiable, a matching that moves one check to free a slot for another), the `core_prog_tb` view of the stream, refusals, XD pairing, result decoding |
| `test_runtime.py` | The traced compile equals the plain compile (4 models × final/layer). Patch-map proof: for random inputs (codes, float inputs, extremes) the patched array is byte-identical to a fresh full compile, and the check map gives exactly the fresh compile's expect values (4 models × 3 check modes). Two fresh compiles differ only on the patch lines. `forward` runs on a reference stand-in device; mismatch handling; unsupported models |
| `test_sim.py` | Against the real `libwelsidev.so`: listed below |
| `test_spill.py` | Two host-spilled networks (activation region cut to 128 words; one with a 32-channel layer through the weight ring and channel-group batches) on the real `libwelsidev.so` with `layer`, `final`, `none`: logits bit-identical, every capture equal to the reference, one job per segment, cycles = estimate − 2; a flipped code capture in the first job changes what later jobs compute (the host loads what the device wrote) |
| `test_fast_path.py` | The fast paths equal the originals on every committed example and regression program, the traced `lenet16` / `bottleneck` (`final`, `layer`) and a spilled network: `static_sched` array storage vs dict storage (`program()`, trace, idle words), `asm.assemble` (arrays from the placement) vs `fast=False`, `progbin.encode` vs `encode_slow` (entries and every check table) |
| `test_icarus.py` | Opt-in. The encoded program as the device plays it (`Encoded.tb_program`: reads in place, each memory check on the entry that verifies it) passes `core_prog_tb +static`: mlp and lenet16 `layer`, and `ws_signed`, whose checks move |
| `guest_demo.sh` | The final gate in the guest |

`test_sim.py` covers:

- `mlp` on images 0–15 and `lenet16` on images 0–7, with `check="layer"`: every capture equals the reference, the logits are bit-identical to `reference.logits`, and the predictions equal the 4-bit torch model's
- `lenet16` with `final` and with `none`
- `bottleneck` and `lenet32` with `final`
- The raw MMIO and DMA plus interrupt path gives results identical to `run_local`
- `ERR_BAD_CMD` and `ERR_RES_OVERFLOW` are reported, and the device keeps working after a soft reset
- A program split into jobs gives identical results
- v1.1: `lenet16` under no limit, Gen1 x1, Gen1 x4, Gen3 x1, Gen4 x1, Gen4 x4: byte-identical results, `job_clocks` within 1% of the analytic link time, Gen4 x1 / x4 equal to no limit, `hw_time` and `duty`; an odd clock (123,456,789 Hz), changing the link between runs, `$WELSI_LINK` / `$WELSI_CLK_HZ`, a bad link refused; `last_stats` carries `job_clocks` and `hw_time`; `welsi.demo` prints the `hw ms` column and the modelled summary
- The encoder output and its check map are byte-identical to `welsi-play --dump-bin` / `--dump-checks` on every `pcie/build/sim/regress` program (16- and 24-bit)
- `ws_signed`: the resolved stream verifies every check; reads on the check lines instead change three SFU sums on the device
- `welsi.play` passes on all of them

## Measured (2026-12-01, on main's tight placement, WS gather and registered FIFO heads)

**Test runs:**

| Run | Result |
|---|---|
| `make test` | 216 passed, 3 skipped (the three Icarus cases are opt-in) |
| `make test-wheel` | The installed wheel (with `tools/static_sched.py` vendored) passes the same tests: 216 passed, 3 skipped |
| `make test-rtl` | 3 passed: the stream as the device plays it, in `core_prog_tb +static`: `mlp` `layer` TB_PASS, 20,791 cycles, 27 checks; `lenet16` `layer` TB_PASS, 19,101 cycles, 1,763 checks; `ws_signed` (26 moved checks) TB_PASS, 153 cycles, 41 checks; cycles = entries + 2 |

**Simulator** (`SimTransport` on the host: aarch64, Verilated model at about 256k core cycles/s). Hw is the modelled hardware time per image at the default Gen4 x4 and 74 MHz (the link does not bind at Gen4 x4, so it is the core time plus the DMA burst gaps and the capture clocks, the core clock running 92-94% of the job). Device (simulation wall time) and Python times are per image over CIFAR-10 test images 0-3 (0-1 for `lenet32`); the Python time is everything in `forward` except the device call: quantization, patching, decoding, and for checks `reference.run` and the comparisons. Compile time covers frontend, backend (`auto` places both WS and OS per layer with the tight placement to choose), assembly, encoding and the self-check; most of it is main's backend and `tools/static_sched.py`.

| Model | Check | Compile (s) | Entries = cycles | Captures | Input words | Hw (ms, modelled) | Device (ms, sim) | Python (ms) |
|---|---|---|---|---|---|---|---|---|
| `mlp` | none | 1.78 | 20,789 | 2 | 768 | 0.299 | 81 | 0.4 |
| `mlp` | layer | 1.77 | 20,789 | 27 | 768 | 0.299 | 81 | 1.0 |
| `lenet16` | none | 1.26 | 19,099 | 2 | 288 | 0.274 | 75 | 0.5 |
| `lenet16` | final | 1.28 | 19,099 | 883 | 288 | 0.274 | 75 | 0.7 |
| `lenet16` | layer | 1.36 | 19,099 | 1,763 | 288 | 0.282 | 75 | 0.7 |
| `bottleneck` | final | 1.19 | 18,265 | 947 | 288 | 0.262 | 72 | 0.8 |
| `bottleneck` | layer | 1.29 | 18,265 | 1,891 | 288 | 0.271 | 72 | 0.8 |
| `lenet32` | final | 12.33 | 104,084 | 4,163 | 1,368 | 1.495 | 407 | 1.9 |
| `lenet32` | layer | 13.40 | 104,084 | 8,323 | 1,368 | 1.537 | 407 | 2.0 |

Every memory check of these programs is read back on its own line (`exact`, device.md §4: 12 / 880 / 944 / 4,160 xmem reads in `layer`). Under other links see the table in [`../README.md`](../README.md#modelled-hardware-time): at Gen1 x1 `lenet16` takes 1.335 ms per image, at Gen3 x1 0.339 ms.

The cycle counts are the static schedules of `hardware/compiled/RESULTS_OS.md` minus the 2 trailing idle cycles of `core_prog_tb`; for example, `lenet16` `auto` is 19,101 there. A `layer` check costs no cycle in the tight placement (it only needs an idle cycle of its port); it costs capture clocks on the device (the capture register takes one capture at a time). Before the registered FIFO heads and scheduling changes, the same rows read 30,324 / 42,219 / 37,941 / 240,549 cycles (`none` / `final`), 828 input words for the CNNs (3,384 for `lenet32`) and 0.33-1.94 s of compile.

**QEMU guest** (`tests/guest_demo.sh`: `/dev/welsi0`, driver with MSI-X, the real device model behind vfio-user; 2026-12-01):

| Model | Check | Images | Result | Hw (ms/image, modelled) | Device (ms/image, sim) | Python (ms/image) |
|---|---|---|---|---|---|---|
| `lenet16` | layer | 0–3 | PASS: 4/4 match the reference, 1,763/1,763 checks each, device = torch 4/4, 4/4 correct | 0.282 | 83 | 1.5 |
| `mlp` | layer | 0–3 | PASS: 4/4 match the reference, 27/27 checks each, device = torch 4/4, 3/4 correct | 0.299 | 89 | 1.7 |
| `bottleneck` | final | 0–1 | PASS: 2/2 match the reference, 947/947 checks each | 0.262 | 77 | 1.6 |
| `welsi.play` | — | `lenet16` layer program | PASS, 19,099 cycles, 880 xmem checks exact, 0 unverifiable | — | — | — |
| `lenet32` | layer | 0–2 | PASS: 3/3 match the reference, 8,323/8,323 checks each, 3/3 correct; a 1.7 MB program the driver splits into 7 jobs | 1.537 | 445 | 3.8 |
| `lenet16` | none | 0–31 | PASS: 32/32 bit-identical logits, device = torch 32/32, 27/32 correct | 0.274 | 83 | 0.5 |

The VM boots and runs the `guest_demo.sh` set (the first four rows) in 16 s of wall time (`lspci` and `welsi.info` show the Gen4 x4 link). The Device column is simulation wall time, not hardware time.
