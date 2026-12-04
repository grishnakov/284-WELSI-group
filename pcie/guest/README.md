# WELSI in a QEMU guest: server, driver, guest image, run scripts

This covers the QEMU half of `pcie/` (contract: [`../docs/device.md`](../docs/device.md) §1, §3, §6, §7, §9.2):

| Path | What |
|---|---|
| `pcie/docker/qemu.Dockerfile` | image `welsi-pcie-qemu` (QEMU, libvfio-user, verilator, guest kernel headers) and, `--target guest`, image `welsi-pcie-guest` (the guest's user space + kernel) |
| `pcie/server/welsi-vfu.c` | vfio-user server: PCI 1234:0284 around `libwelsidev` (`welsi_dev.h`) |
| `pcie/server/stub_dev.c` | behavioural stand-in for `libwelsidev` (registers, jobs, DMA, IRQ, errors; computes nothing; v1.1 `CLK_HZ`, `JOB_CLOCKS` = its own step clocks, `set_link` stored but no bandwidth model) |
| `pcie/driver/welsi.c` | Linux driver, `/dev/welsiN`, `welsi_ioctl.h` |
| `pcie/driver/tools/welsi-run.c` | guest tool: run a `prog.bin`, write / compare `res.bin` |
| `pcie/guest/` | guest init, image builder, smoke test programs |
| `pcie/scripts/guest-run`, `guest-shell` | run a command / a shell in the guest, from the host |
| `pcie/Makefile` | `images sim server driver guest wheel all smoke` |

```text
host                     welsi-pcie-qemu container (as you, --device /dev/kvm)
pcie/scripts/guest-run -> pcie/scripts/lib/vm.sh
                           welsi-vfu (libvfio-user + libwelsidev) <- UNIX socket ->
                           qemu-system-aarch64 -M virt,accel=kvm -cpu host
                             -device pcie-root-port,x-speed=16,x-width=4  (the link)
                             -device vfio-user-pci,bus=<that port>         (the WELSI device)
                             memory-backend-memfd,share=on  (DMA straight into guest RAM)
                             virtio-blk  rootfs.img, snapshot=on (writable, thrown away)
                             virtio-9p   worktree -> /work (rw), DIR -> /data (ro), ctl
                             virtio-serial welsi.out / welsi.err -> our stdout / stderr
```

## Build

```sh
make -C pcie images    # docker images (first time ~4 min: QEMU from source; then cached)
make -C pcie all       # sim lib, welsi-vfu, welsi.ko + welsi-run, guest image (~15 s), wheel
make -C pcie smoke     # end-to-end test, ~25 s
```

Everything runs in containers as the calling user; outputs go to `pcie/build/{server,driver,guest,smoke}`.
`make guest` exports `welsi-pcie-guest` (`docker export`), and `mkimage.sh` (root, inside a container) turns it into `build/guest/Image` (uncompressed kernel) and `build/guest/rootfs.img` (ext4, ~1.2 GiB used + 2 GiB free).

`make server` builds `welsi-vfu-stub` always and `welsi-vfu-real` when `pcie/build/sim/libwelsidev.so` (or `.a`) exists; `build/server/welsi-vfu` links to the real one when it exists (`make server WELSI_DEV=stub` to change that).

## Run

```sh
pcie/scripts/guest-run -- lspci -nn -d 1234:0284
pcie/scripts/guest-run --data ../284-WELSI/software/data -- python3 my_script.py --flag
pcie/scripts/guest-run -- 'dmesg | grep welsi; welsi-run prog.bin res.bin --expect golden.bin'
pcie/scripts/guest-shell
```

- The command runs as root, cwd `/work` (= the worktree, read-write; files you create are owned by you on the host), `DIR` is `/data` (read-only). The root filesystem is a per-run snapshot: `pip install` works but is gone after the run. Several `guest-run`s can run at once.
- The command is an argv (quoting kept); a single argument containing whitespace runs with `bash -c`.
- stdout and stderr stream separately (`PYTHONUNBUFFERED=1` in the guest); the exit status is the command's; 124 = `--timeout`, 125 = the VM failed (logs are printed), 130 = interrupted. Nothing is left running.
- The driver is already loaded (`/dev/welsi0`), `welsi-run` is on `PATH` (`/work/pcie/build/driver`).
- Options: `--link gen4x4` (default; `genNxW` with N 1-5, W 1/2/4/8/16, or `none`) and `--clk-hz 74000000` (the modelled link and clock, below), `--mem 4G`, `--smp 4`, `--stub` / `--real` (device model), `--irq msix,msi,intx` (what the device offers), `--ko-args 'irq_mode=msi chunk_entries=4096'`, `--no-driver`, `--net` (slirp; the guest clock is the host's, so TLS works), `--tcg`, `--timeout SEC`, `--time`, `-v` (QEMU / server logs and guest console at the end), `--vfu-args`.

## Versions (pinned in `qemu.Dockerfile`)

| | |
|---|---|
| QEMU | 11.1.3 (release tarball; `aarch64-softmmu`, KVM, virtfs, slirp; the vfio-user client is built in since 10.1) |
| libvfio-user | `196eb1787f59c0be810198b7cee20c1484c8fc68` (master, built from source) |
| guest kernel | Ubuntu 24.04 `linux-image-virtual` = `6.8.0-151-generic` (no initramfs: virtio-blk, ext4, virtio-console are built in; 9p is a module) |
| guest user space | Ubuntu 24.04, Python 3.12.3, torch 2.14.1+cpu, torchvision 0.29.1+cpu, numpy 2.5.4 (pip, `download.pytorch.org/whl/cpu`), pciutils 3.10 |
| toolchain | gcc 13.3, verilator 5.020 (apt), kernel headers of the guest kernel |

The guest kernel version comes from apt at image build time; `qemu.Dockerfile` installs the headers of exactly the kernel it put into the guest stage (`/etc/welsi-kver`).

## The device the guest sees

`lspci -nn -vv`: `01:00.0 Processing accelerators [1200]: Device [1234:0284] (rev 01)`, subsystem 1234:0284, behind a QEMU PCIe root port (`00:05.0`, 1b36:000c),

- BAR0: 4 KiB 32-bit memory, the registers of `welsi_hw.h` (`welsi_dev_mmio_read/write`, 32- and 64-bit accesses).
- BAR2: 4 KiB 32-bit memory holding the MSI-X table (0x000) and PBA (0x800). QEMU emulates both; the device never sees them. (The contract names only BAR0; the MSI-X table needs a BAR, and a separate one keeps BAR0 = registers only.)
- Capabilities: PCI Express v2 Endpoint with FLR and the link of `--link`, MSI-X (1 vector), MSI (1 vector, 64-bit), INTx pin A.

### The link in the guest (contract v1.1)

QEMU and vfio-user move data at memory speed, so the device model in `pcie/sim` models the PCIe link's bandwidth and the bus clock (device.md §7); the server advertises the same link in the PCI Express capability, so the guest sees what the model does. Default:

```text
01:00.0 Processing accelerators [1200]: Device [1234:0284] (rev 01)
	Capabilities: [40] Express (v2) Endpoint, MSI 00
		LnkCap:	Port #0, Speed 16GT/s, Width x4, ASPM not supported
		LnkSta:	Speed 16GT/s, Width x4
		LnkCap2: Supported Link Speeds: 2.5-16GT/s, Crosslink- Retimer- 2Retimers- DRS-
		LnkCtl2: Target Link Speed: 16GT/s, EnterCompliance- SpeedDis-
root port 00:05.0:	LnkSta:	Speed 16GT/s, Width x4
```

and with `--link gen3x2`: `LnkCap: ... Speed 8GT/s, Width x2`, `LnkSta: Speed 8GT/s, Width x2`, `Supported Link Speeds: 2.5-8GT/s`.

- `welsi-vfu --link genNxW --clk-hz HZ` passes the link and clock to the model (`welsi_dev_set_link` / `welsi_dev_set_clk_hz`, again after every device reset) and writes Link Capabilities (max speed, max width; no ASPM), Link Capabilities 2 (supported-speeds vector 2.5 GT/s up to the generation), Link Status (current speed and width) and Link Control 2 (target speed). `--link none`: no limit in the model, link registers 0 (`lspci`: speed unknown; the driver reports 0 / 0).
- Why the root port: QEMU's vfio code (`hw/vfio/pci.c`, `vfio_setup_pcie_cap`, used by `vfio-user-pci` too) turns an Endpoint on the root bus into a Root Complex Integrated Endpoint and emulates its Link Capabilities / Control / Status (and the `2` versions) as 0, so whatever the server put there never reached the guest. Behind a `pcie-root-port` an Endpoint keeps its type and QEMU passes the link registers through from the server. `vm.sh` therefore adds `-device pcie-root-port,id=welsi_rp,bus=pcie.0,chassis=1,slot=1,x-speed=S,x-width=W` with the link's speed and width (QEMU also copies the device's Link Status into the port's, capped by these) and puts the device on `bus=welsi_rp`. The guest moved from `00:06.0` to `01:00.0`.
- libvfio-user (`lib/pci_caps.c`) accepts 2-byte writes to Link Control (ignored) and Link Control 2 (stored), so the guest's ASPM / retrain writes do nothing; Link Status is read-only.

## welsi-vfu

`welsi-vfu [--irq msix,msi,intx] [--conventional] [--link gen4x4|...|none] [--clk-hz 74000000] [--slice-us 200] [--persist] [-v...] SOCKET`

- One thread. The main loop polls the vfio-user socket; while a job runs it advances the model with `welsi_dev_step(256)` until 200 µs have passed (`--slice-us`), then polls again, so MMIO stays responsive during long jobs.
- DMA: `vfu_addr_to_sgl` + `vfu_sgl_get` (guest RAM is a shared memfd, so libvfio-user maps it and DMA is a `memcpy`); `vfu_sgl_read/write` (a message round trip) as a fallback when a region is not mappable. A failed lookup returns -1, so the model sets `ERR_DMA`.
- `irq(1)` → `vfu_irq_trigger(0)` on the rising edge of the line (libvfio-user picks MSI-X / MSI / INTx, whichever the guest enabled). INTx is level: QEMU masks it after it fires, and the server re-fires on unmask if the line is still high.
- Device reset (guest reboot, FLR, `VFIO_USER_DEVICE_RESET`) and client disconnect destroy and re-create the model (power-on state). Without `--persist` the server exits when QEMU disconnects. Exit stats with `-v`.
- `--throttle-us N` slows the device down (used by the smoke test for the timeout path).

## Driver (`welsi.ko`)

- Probe: `pci_enable_device_mem`, BAR0 (checks `ID` = "WELS"), `CLK_HZ`, the negotiated link (`pcie_capability_read_word(PCI_EXP_LNKSTA)`: speed and width, 0 / 0 without link registers), `dma_set_mask_and_coherent(64)` (else 32), bus master, two DMA-coherent buffers (`chunk_entries` = 16384 commands = 256 KiB, `res_entries` = 8192 results = 256 KiB), `SOFT_RESET`, interrupt, misc device `/dev/welsiN` (mode 0666). `dmesg`: `welsi 0000:01:00.0: WELSI id 0x57454c53 version 1.1, 8x8 array, psum 24 bit, act 4 bit; link PCIe Gen4 x4 (16 GT/s), clock 74.000 MHz; irq mode MSI-X; /dev/welsi0; chunk 16384 cmds, 8192 results`.
- `WELSI_IOC_INFO`: `id`, `version`, `caps`, `irq_mode`, and (v1.1) `clk_hz` (the `CLK_HZ` register), `link_speed` / `link_width` (Link Status, read at each call).
- Interrupt: MSI-X, else MSI, else INTx (shared), else polling `STATUS`; `irq_mode=auto|msix|msi|intx|poll` forces one. `WELSI_IOC_INFO.irq_mode` reports it (3/2/1/0).
- `WELSI_IOC_RUN` (per-device mutex): per chunk, `copy_from_user` into the command buffer, cut the chunk where its capture flags would exceed the result buffer, `RES_CAP` = min(result buffer, room left in the user's buffer) (so a short user buffer ends in the device's own `ERR_RES_OVERFLOW`), clear `ERR` / `IRQ_STATUS`, program the registers, `START | IRQ_EN`, sleep (killable) on the interrupt with the timeout (`timeout_ms`, default 10 s, module parameter), read `RES_COUNT` / `CMD_DONE` / `ERR`, `copy_to_user` the results. `err` accumulates; `RES_OVERFLOW`, `DMA`, `BAD_CMD` stop the run with `-EIO`; a timeout soft-resets the device and returns `-ETIMEDOUT`; a fatal signal soft-resets and returns `-EINTR`. `res_count`, `cmd_done`, `err`, `cycles` and (v1.1) `job_clocks` (`JOB_CLOCKS` read after each job, summed over the run's jobs) are filled in on every return path that reaches the device.
- `WELSI_IOC_RESET` = `CTRL.SOFT_RESET`. Remove / rebind / PCI remove+rescan / FLR are clean (tested); open files keep the device structure alive (`kref`) and get `-ENODEV` after removal.

## welsi-run

```text
welsi-run [options] prog.bin [res.bin]
  -e, --expect FILE     byte-compare the results with FILE (exit 1 on mismatch)
  -E, --expect-err HEX  the run must end with exactly this ERR (and -EIO if it is fatal)
  -c, --res-cap N       result capacity (default: the program's capture count)
  -t, --timeout MS   -n, --repeat N (time per ioctl)   -r, --reset   -d, --dev   -q
```

Prints the device info (with the link and the clock), `res_count`, `cmd_done`, `err`, `cycles`, the modelled hardware time and the ioctl's wall time (simulation time). Exit 0 ok, 1 mismatch, 2 usage / file error, 3 ioctl error.

```text
/dev/welsi0: id 0x57454c53 version 1.1, 8x8 array, psum 24 bit, act 4 bit, irq MSI-X, link Gen4 x4 (16 GT/s), clock 74.000 MHz
run: 104084 commands, 4163 results (cap 4163), cmd_done 104084, err 0x0 (none), cycles 116967, ioctl ok
modelled hw: job_clocks 110615 = 1.495 ms at 74.000 MHz, core clock ran 94.1% of them
time: 436.251 ms (wall time of the ioctl: simulation, not hardware)
```

## Smoke test (`make -C pcie smoke`)

1. Stub model: synthetic programs from `pcie/guest/tests/mkprog.py` with the stub's predicted results: 1, 100, 40000 (3 chunks) and 12000-command programs (the last cut by result count: 60000 results), `--res-cap 3` → `-EIO` + `ERR_RES_OVERFLOW` with the 3 results that fit, a reserved bit → `-EIO` + `ERR_BAD_CMD` with the results before it, FLR then a run, 5000 timed 1-command round trips, `import torch`. Then the same programs with MSI only, INTx only, polling, tiny driver buffers (1000 / 64), and a slowed-down device with a 5 ms job timeout (`-ETIMEDOUT`, then the next run works).
2. Real model (`welsi-vfu-real`): `pcie/scripts/lib/real-goldens` assembles `big_batched` (4,690 commands with main's tight placement) and `stream_overlap` (8,193; both one driver chunk now) from `hardware/compiled/examples` and takes `model_lenet32` (104,084 commands, 7 chunks of 16,384) from `pcie/build/sim/regress` when present; `welsi-play --dump-bin/--dump-res` makes program and golden (and must PASS against `expect.txt`, every memory check verified: 100 and 288 reads in idle cycles). In the guest every result stream is byte-identical to `welsi-play`'s, plus the overflow and bad-command paths. MSI-X, INTx, polling, and `--link gen1x1` (same results; `model_lenet32` takes 538,044 job clocks = 7.27 ms modelled instead of 110,615 = 1.495 ms).
3. The link: `lspci -vv` in the guest must show `LnkCap` and `LnkSta` at `16GT/s, Width x4` for the device, `LnkSta` the same for its root port, and the driver's probe line and `welsi-run` must report Gen4 x4; then the same at `8GT/s, Width x2` with `--link gen3x2 --clk-hz 100000000` (and 100 MHz reported).

## Numbers (DGX Spark host, KVM, 4 vCPUs)

- Kernel start to command: 0.22–0.34 s. VM wall time for `true`: 0.65–0.9 s; `guest-run -- true` from the host: ~1.1 s. `import torch`: 1.7 s.
- 1-command job, ioctl → MMIO → job → DMA → MSI-X → wake-up → results: 200–310 µs mean, 120–160 µs min (3300–4900 jobs/s) in earlier runs; 521 µs mean, 166 µs min in the 2026-12-01 smoke run. Polling is a little faster (~170 µs mean); MSI and INTx a little slower.
- Real model in the guest (2026-12-01, main's tight placement): `model_lenet32` (104,084 core cycles) in 0.44 s ≈ 239 k core cycles/s, close to `welsi-play` on the host (256 k/s): the transport is not the bottleneck. These are simulation times; the modelled hardware time of the same run is 1.495 ms at Gen4 x4, 74 MHz.

## Known limits

- KVM only works inside the container (`/dev/kvm` via `--device`); `--tcg` works too (boot ~2.6 s).
- `cycles` (and `CYCLES`) count since power-on / `SOFT_RESET`, not per run: that is the register's definition.
- The contract's user-space typedefs in `welsi_hw.h` / `welsi_ioctl.h` (`typedef uint64_t __u64`) collide with `<linux/types.h>` on aarch64 (`unsigned long long`). `welsi-vfu.c` and `welsi-run.c` rename them with macros around the include.
- `/work` is 9p (`cache=mmap`): fine for code and moderate data, slow for many small files.
- One WELSI device per VM (the scripts start one server).
