# pcie/: the core as a simulated PCIe device

Nothing under `hardware/`, `software/` or `tools/` is changed by this directory.

The 8×8 core, unchanged, sits behind a PCI device that a Linux guest in QEMU drives from PyTorch. The device is the real RTL under Verilator, attached to QEMU over vfio-user.

```text
Guest Linux (QEMU 11.1, KVM)                     Host container (welsi-pcie-qemu)
  PyTorch model
   -> welsi wheel                  python/
   -> /dev/welsi0 (welsi.ko)       driver/
   -> PCI 1234:0284, MSI-X  <--- vfio-user --->  welsi-vfu               server/
                                                 libwelsidev.so          sim/
                                                  Verilated welsi_dev_top  rtl/
                                                   registers, DMA, sequencer, clock gate,
                                                   corelet + SRAMs (hardware/rtl), capture
```

- Contract: [`docs/device.md`](docs/device.md), headers in [`include/`](include/)
- Per-part detail: [`sim/README.md`](sim/README.md), [`guest/README.md`](guest/README.md), [`python/README.md`](python/README.md)

## Build and run

Needs Docker only (no sudo; QEMU, Verilator and KVM access all live in the images).

```sh
make -C pcie images        # three docker images; about 4 min the first time (QEMU builds from source)
make -C pcie all           # device model, server, driver, guest image, wheel
```

Run PyTorch on the device in the guest (`DATA` is the folder that holds `cifar-10-batches-py`; `software/reproduce.sh` downloads it to `software/data`):

```sh
DATA=$PWD/software/data
pcie/scripts/guest-run --data $DATA -- sh -c '
  pip install --no-deps --break-system-packages /work/pcie/build/python/dist/welsi-*.whl &&
  python3 -m welsi.info &&
  python3 -m welsi.demo --model lenet16 --images 0:8 --check layer --data /data'
```

`guest-run` boots the VM (about 1 s), loads the driver, mounts the worktree at `/work` and the data at `/data`, runs the command as root and exits with its status. `pcie/scripts/guest-shell` gives an interactive shell in the same guest (`lspci -nn -vv`, `dmesg | grep welsi`, `welsi-run`). Both take `--link gen4x4|gen3x2|gen1x1|...|none` and `--clk-hz HZ` (default Gen4 x4 at 74 MHz): the modelled PCIe link, which the guest's `lspci` shows (below).

Without QEMU, the same wheel drives the Verilated device in-process:

```sh
WELSI_DEV_LIB=pcie/build/sim/libwelsidev.so pcie/build/python/venv/bin/python -m welsi.demo --model lenet16 --images 0:8 --data $DATA
```

In Python:

```python
import welsi
from welsi.data import load_model, cifar_test
model, shape, prep = load_model("lenet16")
cm = welsi.compile(model, shape, check="layer")   # compiles once; picks /dev/welsi0 or the simulator
logits = cm(prep(images))                         # one device run per image
```

## Checks

| Command | What it proves |
|---|---|
| `make -C pcie/sim regress` | Every `regress-static` program (tight placement), the compiled examples and the four trained models pass on the Verilated device through the DMA path; cycle counts equal `core_prog_tb` minus its 2 trailing idle cycles; every memory check accounted for (exact, moved, at the source, unverifiable by name); cross-checked in Icarus on a sample, as assembled and as the device plays it |
| `make -C pcie/sim test` | Device behaviour: job splitting, error paths, interrupt, soft reset; v1.1: `CLK_HZ`, `JOB_CLOCKS`, the link model against the analytic link time, results byte-identical under every link and clock |
| `make -C pcie/sim lint` | `verilator --lint-only -Wall` and `iverilog -g2001` on `rtl/` |
| `make -C pcie smoke` | In the guest: `lspci`, driver bind, programs replayed through `/dev/welsi0` byte-identical to the simulator, error paths, every interrupt mode, a Gen1 x1 link; `lspci -vv` shows `LnkCap` / `LnkSta` 16GT/s x4 by default and 8GT/s x2 with `--link gen3x2` |
| `make -C pcie/python test` | Assembler byte-identical to `tools/assemble_prog.py` (tight and seq), encoder and check resolution (byte-identical to `welsi-play`), struct layouts against the C headers, input patch map equals a fresh compile, layer checks on CIFAR images through the simulator, modelled time per link |
| `make -C pcie/python guest` | The final gate: PyTorch in the guest classifies CIFAR-10 images through `/dev/welsi0`; every checked value equals the integer reference |

## Verification record (2026-12-03)

Every gate above, and full VGG16-sq, run on `main` @ `620300f` plus the numpy fallback in `tools/static_sched.py` (see the note under the table). Tools: Verilator 5.020, Icarus Verilog, QEMU 11.1.3 (aarch64 guest, KVM), Docker images `welsi-pcie-sim` and `welsi-pcie-qemu`. Host: aarch64 Linux.

| Step | Command | Result |
|---|---|---|
| Verilator build from scratch | `make -C pcie/sim clean && make -C pcie/sim all` | builds in 81 s: `libwelsidev.so` (24-bit sums), `libwelsidev16.so`, `welsi-play`, test binaries |
| Lint | `make -C pcie/sim lint` | `verilator --lint-only -Wall` and `iverilog -g2001` clean at 24- and 16-bit sums |
| Device behaviour | `make -C pcie/sim test` | all passed |
| Program regression | `make -C pcie/sim regress` | 70 of 70 programs PASS on the Verilated device (673,627 device cycles, 29,922 checks; 48 memory checks moved to a safe cycle, 4 unverifiable in `ws_os_ws`, as before); all 12 Icarus cross-checks agree; about 155,000 device cycles/s on average |
| Guest smoke | `make -C pcie smoke` | ALL PASSED: stub device with MSI-X, MSI, INTx and polling, job timeout and recovery, small driver buffers; real device model with MSI-X, INTx, polling and a Gen1 x1 link; `lspci` link at the default Gen4 x4 and at Gen3 x2 |
| Python package | `make -C pcie/python test` | 329 passed, 4 skipped |
| Installed wheel | `make -C pcie/python test-wheel` | 329 passed, 4 skipped |
| Guest demo | `make -C pcie/python guest` | through `/dev/welsi0` in the QEMU guest (`LnkSta` 16GT/s x4): lenet16 4 of 4, mlp 4 of 4 and bottleneck 2 of 2 images equal to the integer reference and to 4-bit PyTorch; lenet16 19,099 cycles per image |
| **Full VGG16-sq, Verilated device** | `python -m welsi.demo --model vgg16_sq --images 0:8 --check layer --device sim --clk-hz 75760000` | **8 of 8** CIFAR-10 test images: 72,897 of 72,897 checks each, device = integer reference = 4-bit PyTorch = label; 11,282,502 device entries per image; **158.33 ms** modelled per image through the Gen4 x4 link at 75.76 MHz (94% duty); compile 109 s, simulation 44.5 s per image |
| **Full VGG16-sq, QEMU guest** | the same demo with `--images 0`, run by `pcie/scripts/guest-run --mem 12G --clk-hz 75760000` through `/dev/welsi0` and the driver (MSI-X) | 72,897 of 72,897 checks, equal to the integer reference and to 4-bit PyTorch, correct; 158.36 ms modelled; compile in the guest 122 s, VM wall time 175 s |

75.76 MHz is the clock the 24-bit core meets after place and route (13.2 ns, `hardware/fpga/README.md`); the device's default clock is 74 MHz. Modelled time is the device's count of bus clocks divided by that clock: it is not a measurement on hardware, and the host's time between the 11 jobs of a VGG16-sq image is not in it.

**Found by this run:** `make -C pcie smoke` failed. `pcie/scripts/lib/real-goldens` assembles two programs with the `python3` of the `welsi-pcie-qemu` image, which has no numpy, and since the host-spill change `tools/static_sched.py` needed numpy for every static assembly. `static_sched.py` now falls back to its dict storage when numpy is missing; the programs are byte-identical either way (`software/tests/test_static_sched_fast.py`, and checked on `big_batched`, `stream_overlap` and `ws_squeezed`). All rows above are with that fix.

## Modelled hardware time

Contract v1.1, [`docs/device.md`](docs/device.md) §7. QEMU and the Verilator model run far slower than hardware, so their wall times say nothing about the device. Since v1.1 the PCIe stand-in in `sim/` models a clock (`CLK_HZ`, default 74 MHz, the corelet's Fmax on the course FPGA) and a PCIe link (default Gen4 x4): it hands DMA data to the RTL only as fast as the link's usable bandwidth allows, per direction. The device counts the bus clocks a job is busy (`JOB_CLOCKS`). **Modelled hardware time = `JOB_CLOCKS` / `CLK_HZ`.** Results are byte-identical under every link and clock (the core clock is gated, so the core only ever sees the cycles of its program; tested in `make -C pcie/sim test`, the smoke test and `test_sim.py`).

Where it shows: `welsi-play` (`modelled hw:` line), `welsi-run` in the guest, `RunStats.job_clocks` / `hw_time` / `duty` in Python, and the `hw ms` column of `python -m welsi.demo` (next to `sim ms`, the simulation's wall time). Pick the link with `guest-run --link`, `welsi-play --link`, `SimTransport(link=...)`, or `$WELSI_LINK` / `$WELSI_CLK_HZ` for any embedder of `libwelsidev`.

Per image, `check="none"` (only the output captures; `check="final"` adds 13-4,161 results, which changes the times by at most 1 clock), 74 MHz, CIFAR-10 test image 0, one image per job, on the tight static placement of main's assembler (the programs `core_prog_tb` plays; cycles = `hardware/compiled/RESULTS_OS.md` − 2). Produced by `make -C pcie/python link-table` ([`python/tools/link_table.py`](python/tools/link_table.py)), 2026-12-01:

| model | cycles | Gen1 x1 ms (img/s) | Gen1 x4 ms (img/s) | Gen3 x1 ms (img/s) | Gen4 x1 ms (img/s) | Gen4 x4 ms (img/s) | no limit ms (img/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mlp` | 20,789 | 1.453 (688) | 0.363 (2,752) | 0.369 (2,710) | 0.299 (3,349) | 0.299 (3,349) | 0.299 (3,349) |
| `lenet16` | 19,099 | 1.335 (749) | 0.334 (2,996) | 0.339 (2,950) | 0.274 (3,646) | 0.274 (3,646) | 0.274 (3,646) |
| `bottleneck` | 18,265 | 1.276 (783) | 0.319 (3,133) | 0.324 (3,085) | 0.262 (3,812) | 0.262 (3,812) | 0.262 (3,812) |
| `lenet32` | 104,084 | 7.284 (137) | 1.821 (549) | 1.849 (541) | 1.495 (669) | 1.495 (669) | 1.495 (669) |

Before tight placement, WS gather, and shared im2col words, the same table read 30,324 / 42,219 / 37,941 / 240,549 cycles and 0.435 / 0.606 / 0.545 / 3.454 ms at Gen4 x4: the device time per image fell 1.45-2.3×, by the cycles alone.

Reading it:

- The device consumes one 16-byte command entry per core clock: 1.18 GB/s at 74 MHz. Links below that (Gen1 x1 0.23 GB/s, Gen1 x4 0.91, Gen3 x1 0.90 GB/s usable) set the time, at 16 bytes ÷ (bytes per clock) per entry: Gen1 x1 runs the core 19% of the time. From Gen4 x1 (1.80 GB/s, 24 bytes per clock) up, the link never binds and the time equals the unlimited case.
- Even with no limit the core runs 94% of the bus clocks, not 100%: the DMA read requester keeps one 32-entry burst in flight and leaves a 2-clock gap between bursts, and the sequencer has nothing to play in those clocks. A second outstanding read would close it (an RTL change, not made).
- images/s is 1 / time: back-to-back images, the host's time between jobs not modelled. The driver splits long programs into jobs of 16,384 entries; each job start adds a few clocks (`lenet32` through `/dev/welsi0`: 110,615 job clocks in 7 jobs vs 110,595 as one job).

## Limits

- Models: what `software/compiler`'s frontend lowers (the four example models and the course's VGG16-sq; 4-bit QAT, stride-1 conv, Linear, ReLU, max-pool). VGG16-sq's feature maps do not fit the core, so its program is host-spilled and played in 11 jobs, each job's host-loaded words filled from the codes the device wrote in the jobs before (`python -m welsi.demo --model vgg16_sq`, checkpoint from `$W284_VGG_CKPT`; results in `../docs/results.md`). Anything else raises `NotImplementedError`; there is no CPU fallback, `torch.compile` backend or `tensor.to("welsi")` device.
- One image per device run; a batch is a loop.
- The PCIe hard IP and its bus-master bridge are a C++ stand-in, not RTL. The clock gate is a behavioural latch model; on an FPGA it would be the vendor's clock-enable cell. None of `pcie/rtl` has been through Quartus.
- The link model is bandwidth only: no read-request latency, no flow-control credits, no host time between jobs (each job starts with full budgets), and the 74 MHz clock is the corelet's Fmax, not a closed timing of `pcie/rtl`. `--link none` turns the model off and leaves the link registers 0.
- Only aarch64 host and guest have been run.
