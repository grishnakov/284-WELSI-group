"""Against the real device model (pcie/build/sim/libwelsidev.so: the Verilated device top).
Skipped when the library is not built."""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

import welsi
from conftest import REPO, lib_path
from welsi import hw
from welsi._compiler import modules
from welsi.asm import F_CHECK_PMEM, read_program
from welsi.data import load_model
from welsi.progbin import EncodeError, encode

SIM = REPO / "pcie" / "build" / "sim"
REGRESS = SIM / "regress"
PLAY = SIM / "welsi-play"


def regress_dirs():
    lst = REGRESS / "list.txt"
    if not lst.is_file():
        return []
    out = []
    for line in lst.read_text().splitlines():
        parts = line.split("|")
        if len(parts) >= 3 and (REGRESS / parts[0] / "program.txt").is_file():
            out.append((parts[0], int(parts[2])))
    return out


# ---------------------------------------------------------------------------- the model end to end
@pytest.mark.parametrize("name,images", [("mlp", range(0, 16)), ("lenet16", range(0, 8))])
def test_compiled_model_layer_checks(sim, cifar, name, images):
    """Real CIFAR images, check='layer': every captured value equals reference.run, the logits
    are bit-identical to reference.logits, and the predictions are the 4-bit torch model's."""
    xs, ys = cifar
    m = modules()
    model, shape, prep = load_model(name)
    cm = welsi.compile(model, shape, device=sim, check="layer", name=name)
    idx = list(images)
    x = prep(torch.from_numpy(xs[idx].copy()))
    out = cm(x)                                    # raises CheckMismatch on any differing capture
    st = cm.last_stats
    assert st["mismatches"] == []
    assert st["checked"] == len(idx) * cm.build.enc.n_results
    assert all(c == len(cm.build.enc.cmds) for c in st["cycles"])      # one core clock per entry
    assert all(p["cmd_done"] == len(cm.build.enc.cmds) and p["err"] == 0 for p in st["per_image"])
    codes = m.frontend.input_codes(model, x)
    want = m.reference.logits(cm.graph, m.reference.run(cm.graph, codes, psum_bw=24))
    assert out.dtype == torch.float64
    assert np.array_equal(out.numpy(), want)                          # bit-identical
    with torch.no_grad():
        torch_pred = model(x).argmax(1).numpy()
    assert (out.numpy().argmax(1) == torch_pred).all()


@pytest.mark.parametrize("check", ["final", "none"])
def test_lenet16_final_and_none(sim, cifar, check):
    xs, ys = cifar
    m = modules()
    model, shape, prep = load_model("lenet16")
    cm = welsi.compile(model, shape, device=sim, check=check, name="lenet16")
    x = prep(torch.from_numpy(xs[8:12].copy()))
    out = cm(x)
    want = m.reference.logits(cm.graph, m.reference.run(cm.graph, m.frontend.input_codes(model, x), psum_bw=24))
    assert np.array_equal(out.numpy(), want)
    assert cm.last_stats["mismatches"] == []
    if check == "none":
        assert cm.build.enc.n_results == 2 and cm.last_stats["checked"] == 0
    else:
        assert cm.build.enc.counts()["XD"] == 880 and cm.last_stats["checked"] == 4 * 883


def test_bottleneck_and_lenet32_final(sim, cifar):
    xs, ys = cifar
    m = modules()
    for name in ("bottleneck", "lenet32"):
        model, shape, prep = load_model(name)
        cm = welsi.compile(model, shape, device=sim, check="final", name=name)
        x = prep(torch.from_numpy(xs[0:2].copy()))
        out = cm(x)
        want = m.reference.logits(cm.graph, m.reference.run(cm.graph, m.frontend.input_codes(model, x), psum_bw=24))
        assert np.array_equal(out.numpy(), want), name
        with torch.no_grad():
            assert (out.numpy().argmax(1) == model(x).argmax(1).numpy()).all(), name


# ---------------------------------------------------------------------------- transport paths
def test_raw_mmio_path_equals_run_local(sim):
    """The same job through BAR0 + DMA callbacks + interrupt as through welsi_dev_run_local."""
    model, shape, _ = load_model("mlp")
    cm = welsi.compile(model, shape, check="layer", name="mlp")
    cmds = cm.commands_for_codes(np.random.default_rng(3).integers(-8, 8, size=cm.graph.input.shape))
    res_a, st_a = sim.run(cmds)
    res_b, st_b, extra = sim.run_mmio(cmds)
    assert res_a.tobytes() == res_b.tobytes()
    assert st_b.err == 0 and st_b.cmd_done == len(cmds) == st_b.cycles == st_a.cycles
    assert extra["status"] & hw.STATUS_DONE and not extra["status"] & hw.STATUS_BUSY
    assert extra["irq_status"] & hw.IRQ_DONE and extra["irq_edges"] == 1 and extra["irq_level_after_clear"] == 0
    assert sim.dma_errors == 0


def test_errors_reported(sim):
    model, shape, _ = load_model("mlp")
    cm = welsi.compile(model, shape, check="final", name="mlp")
    cmds = cm.build.enc.cmds.copy()
    bad = cmds.copy()
    bad["w0"][10] |= np.uint64(1 << 60)            # a reserved bit: ERR_BAD_CMD, the job stops there
    with pytest.raises(welsi.DeviceError) as ei:
        sim.run(bad)
    assert ei.value.stats.err & hw.ERR_BAD_CMD and ei.value.stats.cmd_done == 10
    with pytest.raises(welsi.DeviceError) as ei:   # result buffer one entry short: RES_OVERFLOW
        sim.run(cmds, res_cap=cm.build.enc.n_results - 1)
    assert ei.value.stats.err & hw.ERR_RES_OVERFLOW
    sim.reset()
    assert sim.cycles() == 0
    res, st = sim.run(cmds)                        # and the device still works
    assert st.err == 0 and len(res) == cm.build.enc.n_results


def test_split_jobs_keep_state(sim):
    """Core state survives between jobs (device.md 2): a program split anywhere gives the same results."""
    model, shape, _ = load_model("lenet16")
    cm = welsi.compile(model, shape, check="layer", name="lenet16")
    cmds = cm.commands_for_codes(np.random.default_rng(5).integers(-8, 8, size=cm.graph.input.shape))
    whole, _ = sim.run(cmds)
    parts = []
    for a, b in ((0, 7), (7, 9000), (9000, 9001), (9001, len(cmds))):
        r, st = sim.run(cmds[a:b])
        assert st.cmd_done == b - a
        parts.append(r)
    assert np.concatenate(parts).tobytes() == whole.tobytes()


# ---------------------------------------------------------------------------- v1.1: link and time model
def _bytes_per_clock(gen, width, hz):
    lane = {1: 250e6, 2: 500e6, 3: 8e9 * 128 / 130 / 8, 4: 16e9 * 128 / 130 / 8, 5: 32e9 * 128 / 130 / 8}[gen]
    return lane * width * 256 / 280 / hz


def test_link_changes_time_not_results(cifar):
    """The same lenet16 run under every link: byte-identical results; JOB_CLOCKS follows the
    link (device.md 7); hw_time = job_clocks / clk_hz, duty = cycles / job_clocks."""
    from welsi.transport import SimTransport
    xs, ys = cifar
    model, shape, prep = load_model("lenet16")
    cm = welsi.compile(model, shape, check="final", name="lenet16")
    cmds = cm.commands_for(prep(torch.from_numpy(xs[3:4].copy())))
    n, r = len(cmds), cm.build.enc.n_results
    out = {}
    for link in ("none", "gen1x1", "gen1x4", "gen3x1", "gen4x1", "gen4x4"):
        with SimTransport(lib_path(), link=link) as t:
            i = t.info()
            assert i["clk_hz"] == hw.CLK_HZ_DEFAULT and (i["link_gen"], i["link_width"]) == hw.parse_link(link)
            res, st = t.run(cmds)
            out[link] = (res.tobytes(), st)
    ref, st0 = out["none"]
    for link, (res, st) in out.items():
        assert res == ref, link
        assert st.cycles == st.cmd_done == n and st.clk_hz == hw.CLK_HZ_DEFAULT
        assert st.hw_time == st.job_clocks / hw.CLK_HZ_DEFAULT and st.duty == n / st.job_clocks
        assert st.job_clocks >= st0.job_clocks
    assert n <= st0.job_clocks <= n * (1 + 2 / 32) + 64          # a 2-clock gap per 32-entry burst
    assert out["gen4x4"][1].job_clocks == out["gen4x1"][1].job_clocks == st0.job_clocks
    for link in ("gen1x1", "gen1x4", "gen3x1"):                   # the command stream is the bottleneck
        g, w = hw.parse_link(link)
        want = max((16 * n - 512) / _bytes_per_clock(g, w, hw.CLK_HZ_DEFAULT), st0.job_clocks)
        assert abs(out[link][1].job_clocks - want) <= 0.01 * want + 16, (link, out[link][1].job_clocks, want)
    assert out["gen1x1"][1].duty < 0.2 < 0.9 < st0.duty


def test_odd_clock_and_env(monkeypatch):
    """clk_hz only rescales bytes per clock; $WELSI_LINK / $WELSI_CLK_HZ apply when nothing is passed."""
    from welsi.transport import SimTransport
    model, shape, _ = load_model("mlp")
    cm = welsi.compile(model, shape, check="none", name="mlp")
    cmds = cm.build.enc.cmds
    n = len(cmds)
    with SimTransport(lib_path(), link="gen1x1", clk_hz=123456789) as t:
        assert t.info()["clk_hz"] == 123456789
        res_a, st = t.run(cmds)
        want = (16 * n - 512) / _bytes_per_clock(1, 1, 123456789)
        assert abs(st.job_clocks - want) <= 0.01 * want + 16
        assert abs(st.hw_time - want / 123456789) <= 0.011 * want / 123456789
        t.set_link("none")                                         # between jobs
        res_b, st_b = t.run(cmds)
        assert res_b.tobytes() == res_a.tobytes() and st_b.job_clocks < 1.1 * n
    monkeypatch.setenv("WELSI_LINK", "Gen1x4")
    monkeypatch.setenv("WELSI_CLK_HZ", "50e6")
    with SimTransport(lib_path()) as t:
        i = t.info()
        assert (i["link_gen"], i["link_width"], i["clk_hz"]) == (1, 4, 50000000)
        _, st_env = t.run(cmds)
    with SimTransport(lib_path(), link=(1, 4), clk_hz=50e6) as t:
        assert t.run(cmds)[1].job_clocks == st_env.job_clocks
    with pytest.raises(ValueError):
        SimTransport(lib_path(), link="gen7x1")


def test_runtime_reports_hw_time(sim, cifar):
    xs, ys = cifar
    model, shape, prep = load_model("mlp")
    cm = welsi.compile(model, shape, device=sim, check="none", name="mlp")
    cm(prep(torch.from_numpy(xs[0:2].copy())))
    st = cm.last_stats
    assert len(st["job_clocks"]) == 2 and all(j >= c for j, c in zip(st["job_clocks"], st["cycles"]))
    assert st["hw_time"] == pytest.approx(sum(st["job_clocks"]) / sim.info()["clk_hz"])
    assert all(0.5 < p["duty"] <= 1 and p["hw_time"] > 0 for p in st["per_image"])


def test_demo_prints_modelled_time(cifar, capsys):
    from welsi import demo
    from conftest import data_dir
    rc = demo.main(["--model", "mlp", "--images", "0:2", "--check", "none", "--data", str(data_dir()),
                    "--device", str(lib_path()), "--link", "gen1x1"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "hw ms" in out and "sim ms" in out and "not hardware time" in out
    assert "modelled hw" in out and "images/s (Gen1 x1 (2.5 GT/s" in out, out


# ---------------------------------------------------------------------------- vs welsi-play
@pytest.mark.skipif(not PLAY.is_file() or not regress_dirs(), reason="welsi-play / its regress dirs not built")
@pytest.mark.parametrize("name,bw", regress_dirs(), ids=[d for d, _ in regress_dirs()])
def test_encoder_byte_identical_to_welsi_play(name, bw, tmp_path):
    """The two translators agree byte for byte: the command entries and the check map (how every
    memory check is verified, and by which entry)."""
    d = REGRESS / name
    out, chk = tmp_path / "prog.bin", tmp_path / "checks.txt"
    r = subprocess.run([str(PLAY), str(d), "--psum-bw", str(bw), "--translate-only", "--dump-bin", str(out),
                        "--dump-checks", str(chk)], capture_output=True, text=True)
    try:
        enc = encode(read_program(d), psum_bw=bw)
    except EncodeError:
        assert r.returncode == 2, "welsi.progbin refused a program welsi-play accepts:\n" + r.stdout + r.stderr
        return
    assert r.returncode == 0, "welsi-play refused a program welsi.progbin accepts:\n" + r.stdout + r.stderr
    assert out.read_bytes() == enc.cmds.tobytes()
    assert chk.read_text() == enc.checks_text()


@pytest.mark.skipif(not (REGRESS / "ws_signed" / "program.txt").is_file() or not (SIM / "libwelsidev16.so").is_file(),
                    reason="pcie/sim regress dirs / libwelsidev16.so not built")
def test_moved_checks_where_a_read_on_the_check_line_would_corrupt():
    """ws_signed (tight placement): 36 CHECK_PMEMs sit between the SFU windows' pmem reads and
    their accs. Turning each peek into a read on its own line (the rule before the tight schedules)
    changes three SFU sums on the device; the resolved translation moves some of the reads to
    other idle cycles and verifies every check with the program's computation unchanged."""
    from welsi.transport import SimTransport
    prog = read_program(REGRESS / "ws_signed")
    enc = encode(prog, psum_bw=16)
    acc = enc.accounting()["pmem"]
    assert acc["later"] + acc["earlier"] > 0 and acc["unverifiable"] == 0
    # the program's own control words, the same capture bits (the same result stream), and a
    # read on every CHECK_PMEM line of the address it checks
    naive = enc.cmds.copy()
    keep = np.uint64(hw.CMD_RESET | hw.CMD_CAP_MASK)
    naive["w0"] = (enc.cmds["w0"] & keep) | prog.inst.astype(np.uint64)
    cen, wen = 1 << 32, 1 << 31                    # INST_CEN_PMEM / INST_WEN_PMEM
    for k, f in enumerate(enc.chk_flag.tolist()):
        if f == F_CHECK_PMEM:
            line = int(enc.chk_line[k])
            naive["w0"][line] = (int(naive["w0"][line]) & ~cen) | wen
    with SimTransport(SIM / "libwelsidev16.so") as t:
        good, _ = t.run(enc.cmds)
        rep = enc.verify(good)
        assert rep["mismatches"] == [] and rep["unverifiable"] == 0
        bad, _ = t.run(naive)
    assert len(bad) == len(good) and (bad["tag"] == good["tag"]).all()
    sfp = np.nonzero(enc.cap_kind == hw.RES_SFP)[0]
    changed = [int(enc.cap_line[i]) for i in sfp if good["data"][i].tobytes() != bad["data"][i].tobytes()]
    assert len(changed) == 3, changed


@pytest.mark.skipif(not regress_dirs(), reason="sim regress dirs not built")
def test_play_cli_on_regress_dirs(capsys):
    """python -m welsi.play on every regress dir of the matching psum_bw library."""
    from welsi.play import play
    from welsi.transport import SimTransport
    libs = {24: lib_path(), 16: SIM / "libwelsidev16.so"}
    devs = {bw: SimTransport(p) for bw, p in libs.items() if p and Path(p).is_file()}
    results = {}
    for name, bw in regress_dirs():
        if bw in devs:
            results[name] = play(REGRESS / name, devs[bw], quiet=True)
    assert results and all(v == 0 for v in results.values()), {k: v for k, v in results.items() if v}
