"""Driver (software/compiler/run.py, CLI tools/compile_model.py): compile + assemble without the
RTL (fast). The RTL runs themselves: tools/compile_model.py --all (minutes), results in
hardware/compiled/RESULTS.md."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from compiler import models, run  # noqa: E402

HAVE_CIFAR = (run.data_root() / "cifar-10-batches-py" / "test_batch").is_file()

LOG = """---- core_prog_tb report: lenet16
program lines 55000; WAIT bits used (test-only): cycle count includes the wait cycles
cycles 59971 (wait cycles 3544)  checks 883  mismatches 0  first mismatch at cycle -1  timeouts 0
useful MACs 333056  utilisation 8.67% of 3838144 MAC slots
TB_PASS core_prog_tb
"""


def test_parse_log():
    r = run.parse_log(LOG)
    assert r["pass"] and r["cycles"] == 59971 and r["wait_cycles"] == 3544 and r["checks"] == 883
    assert r["mismatches"] == 0 and r["timeouts"] == 0 and r["tb_macs"] == 333056 and r["errors"] == []
    bad = run.parse_log(LOG.replace("TB_PASS", "TB_FAIL") + "MISMATCH sfp_out at cycle 5\n")
    assert not bad["pass"] and bad["errors"] == ["MISMATCH sfp_out at cycle 5"]
    assert r["static_checked"] is None


STATIC_LOG = """---- core_prog_tb report: lenet16
program lines 59969; no wait cycles (static schedule: cycles = lines + 2 trailing idle)
static schedule check (+static): 639 quiet points and 880 ofifo reads checked
cycles 59971 (wait cycles 0)  checks 883  mismatches 0  first mismatch at cycle -1  timeouts 0
TB_PASS core_prog_tb
"""


def test_parse_log_static():
    r = run.parse_log(STATIC_LOG)
    assert r["pass"] and r["cycles"] == r["program_lines"] + 2 and r["wait_cycles"] == 0
    assert r["static_checked"] == {"quiet": 639, "ofifo_rd": 880}
    rep = dict(model="m", image_index=0, check="final", simulated=True, static=True, **r)
    assert not run.ok(rep)                       # static_ok is set by simulate()
    assert run.ok(dict(rep, static_ok=True))
    assert run.ok(dict(rep, static=False))


@pytest.mark.skipif(not HAVE_CIFAR, reason="CIFAR-10 missing (set W284_CIFAR_ROOT)")
@pytest.mark.parametrize("name", list(models.REGISTRY))
def test_compile_no_sim(name, tmp_path):
    rep = run.run_model(name, 3, "final", tmp_path / name, sim=False)
    assert (tmp_path / name / "program.txt").is_file() and (tmp_path / name / "expect.txt").is_file()
    assert json.loads((tmp_path / name / "report.json").read_text())["model"] == name
    assert rep["array_passes"] > 0 and rep["bus_words"] > 0 and rep["macs"] > 0
    assert rep["pred_reference"] == max(range(10), key=lambda k: rep["logits_reference"][k])
    assert len(rep["final_raw_sums"]) == 10 and run.ok(rep)
    assert "pass" not in rep and "pred_hw" not in rep
    # static schedule by default: no WAIT bits (flags bits 2, 3), the "#! static" header
    text = (tmp_path / name / "program.txt").read_text().splitlines()
    assert rep["static"] and "#! static" in text
    assert all(int(l.split()[0], 16) & 0x0C == 0 for l in text if not l.startswith("#"))


@pytest.mark.parametrize("mode", ("ws", "os", "auto"))
def test_m1_program_checks_out_txt(mode):
    """M1: the squeezed layer's program checks exactly the words of hardware/vectors/out.txt."""
    c = run.compile_m1(mode)
    assert c["info"]["m1_match"] and c["info"]["sfp_checks"] == 16
    assert c["info"]["modes"] == (["ws"] if mode == "ws" else ["os"])
    assert np.array_equal(run.m1_expected(), np.load(run.M1_EXPORT / "psum_relu_int.npy"))
    assert any(l.startswith("SFU ") for l in c["prog"].commands)
    assert "CONFIG sfu_op" not in " ".join(c["prog"].commands)          # ACC_RELU = sfu_op 0, the reset value
    c24 = run.compile_m1(mode, psum_bw=24)
    assert c24["info"]["m1_match"]


@pytest.mark.skipif(not HAVE_CIFAR, reason="CIFAR-10 missing (set W284_CIFAR_ROOT)")
def test_run_dirs_and_modes(tmp_path):
    assert run.run_dir_for(tmp_path, "mlp", 3).name == "mlp_img3"
    assert run.run_dir_for(tmp_path, "mlp", 3, "os").name == "mlp_os_img3"
    rep = run.run_model("mlp", 3, "final", tmp_path / "x", sim=False, mode="os")
    assert rep["modes"] == ["os", "os", "os"] and rep["est_cycles"] > 0      # l0_tr for the chained Linears
    assert run.run_model("mlp", 3, "final", tmp_path / "y", sim=False)["modes"] == ["os", "ws", "ws"]
