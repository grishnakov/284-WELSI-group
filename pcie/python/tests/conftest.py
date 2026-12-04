import os
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
PYDIR = HERE.parent
REPO = PYDIR.parents[1]
BUILD = REPO / "pcie" / "build" / "python"
if str(PYDIR) not in sys.path and not os.environ.get("WELSI_TEST_INSTALLED"):
    sys.path.insert(0, str(PYDIR))

from welsi import hw  # noqa: E402


def pytest_configure(config):
    # temporary files under pcie/build/python (git-ignored), not the system temp dir
    if not config.option.basetemp:
        config.option.basetemp = str(BUILD / "pytest-tmp")
    import welsi
    if os.environ.get("WELSI_TEST_INSTALLED"):
        # testing the installed wheel: welsi and its vendored compiler, not this source tree
        from welsi import _paths
        assert PYDIR not in Path(welsi.__file__).resolve().parents, welsi.__file__
        assert _paths.vendored(), _paths.base()


def data_dir():
    """CIFAR-10 (cifar-10-batches-py): $W284_CIFAR_ROOT, the repo's software/data, or the
    main checkout next to this worktree."""
    cands = [os.environ.get("W284_CIFAR_ROOT"), REPO / "software" / "data",
             REPO.parent / "284-WELSI" / "software" / "data"]
    for c in cands:
        if c and (Path(c) / "cifar-10-batches-py" / "test_batch").is_file():
            return Path(c)
    return None


@pytest.fixture(scope="session")
def cifar():
    d = data_dir()
    if d is None:
        pytest.skip("CIFAR-10 not found (set W284_CIFAR_ROOT)")
    from welsi import data
    return data.cifar_test(d)


def lib_path():
    for c in (os.environ.get("WELSI_DEV_LIB"), REPO / "pcie" / "build" / "sim" / "libwelsidev.so"):
        if c and Path(c).is_file():
            return Path(c)
    return None


@pytest.fixture(scope="session")
def sim():
    p = lib_path()
    if p is None:
        pytest.skip("libwelsidev.so not built (make -C pcie/sim lib)")
    from welsi.transport import SimTransport
    t = SimTransport(p)
    yield t
    t.close()


class EchoDevice:
    """A stand-in device for tests without the RTL: it recovers the input codes from the
    patched words of the command array (inverse patch map), runs reference.run and returns the
    results the device should return (kinds, tags, data). `corrupt` flips one result."""

    def __init__(self, cm, corrupt=None):
        self.cm = cm
        self.corrupt = corrupt
        self.runs = 0

    def info(self):
        return dict(transport="echo", psum_bw=self.cm.psum_bw)

    def decode_codes(self, cmds):
        cm = self.cm
        words = cmds["d_xmem"][cm.patch_lines].astype(np.int64)
        n = int(np.prod(cm.graph.input.shape))
        codes = np.zeros(n, dtype=np.int64)
        for k in range(8):
            sel = cm.patch_lanes[:, k] >= 0
            codes[cm.patch_lanes[sel, k]] = (words[sel] >> (4 * k)) & 0xF
        if cm.graph.input.signed:
            codes = np.where(codes >= 8, codes - 16, codes)
        return codes.reshape(cm.graph.input.shape)

    def run(self, cmds):
        from welsi.transport import RunStats
        cm = self.cm
        enc = cm.build.enc
        exp = cm._expected_lanes(cm._ref(self.decode_codes(cmds)))
        res = np.zeros(enc.n_results, dtype=hw.RES_DTYPE)
        res["kind"] = enc.cap_kind
        res["tag"] = enc.cap_line
        for i in range(enc.n_results):
            bits = int(cm.cap_bits[i]) or 4
            word = sum((int(v) & ((1 << bits) - 1)) << (bits * k) for k, v in enumerate(exp[i]))
            res["data"][i] = np.frombuffer(word.to_bytes(24, "little"), dtype=np.uint8)
        if self.corrupt is not None:
            res["data"][self.corrupt][0] ^= 1
        self.runs += 1
        return res, RunStats(len(cmds), 0, len(cmds), 0.0, len(res), None)
