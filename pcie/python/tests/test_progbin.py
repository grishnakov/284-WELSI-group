"""Encoder: program.txt lines -> struct welsi_cmd entries and the capture table."""
import numpy as np
import pytest

from conftest import REPO
from welsi import hw
from welsi._compiler import inst_bits
from welsi.asm import (F_CHECK_MODE_ERR, F_CHECK_PMEM, F_CHECK_SFP, F_CHECK_XMEM, F_CHECK_XSRC, F_RESET, Program,
                       assemble)
from welsi.progbin import EncodeError, ResultError, decode, encode, result_lanes, result_values

EX = REPO / "hardware" / "compiled" / "examples"


def bit(name):
    return 1 << inst_bits()[name][1]


def fake_results(enc):
    """What a correct device returns: every check's expect value in the capture that verifies it,
    an XD without a check the value of its paired XQ."""
    res = np.zeros(enc.n_results, dtype=hw.RES_DTYPE)
    res["kind"] = enc.cap_kind
    res["tag"] = enc.cap_line
    for i in range(enc.n_results):
        e = enc.cap_expect[i]
        if e is None and enc.cap_kind[i] == hw.RES_XD:
            j = enc.cap_pair[i]
            e = enc.cap_expect[j] if j >= 0 else 0
        res["data"][i] = np.frombuffer(int(e or 0).to_bytes(24, "little"), dtype=np.uint8)
    return res


@pytest.fixture(scope="module")
def layer_prog():
    import welsi
    from welsi.data import load_model
    model, shape, _ = load_model("lenet16")
    return welsi.compile(model, shape, check="layer", name="lenet16").build.program


def test_round_trip(layer_prog):
    p = layer_prog
    enc = encode(p)
    reset, inst, d, caps = decode(enc.cmds)
    assert enc.cmds.dtype.itemsize == 16 and len(enc.cmds) == len(p)
    assert (enc.cmds["tag"] == np.arange(len(p))).all()
    assert (reset == ((p.flags & (1 << F_RESET)) != 0)).all()
    assert (d == p.d).all()
    diff = np.nonzero(inst != p.inst)[0]
    # only the CHECK_XMEM lines changed, and only their xmem CEN bit (idle -> read)
    assert set(diff.tolist()) == set(np.nonzero(p.flags & (1 << F_CHECK_XMEM))[0].tolist())
    assert ((inst[diff] ^ p.inst[diff]) == np.uint64(bit("INST_CEN_XMEM"))).all()
    assert enc.converted == {"xmem": len(diff), "pmem": 0}
    # capture bits: SFP, XD, XQ, STAT exactly where the flags are
    for flag, cap in ((F_CHECK_SFP, 1), (F_CHECK_XSRC, 2), (F_CHECK_XMEM, 4), (F_CHECK_MODE_ERR, 16)):
        assert (((caps & np.uint64(cap)) != 0) == ((p.flags & (1 << flag)) != 0)).all()
    assert (enc.cmds["w0"] & np.uint64(hw.CMD_RSVD_MASK) == 0).all()
    assert enc.counts() == {"SFP": 2, "XD": 880, "XQ": 880, "PQ": 0, "STAT": 1}
    # every memory check is read back on its own line (the tight placement put it in an idle cycle)
    assert enc.accounting()["xmem"] == {"exact": 880, "later": 0, "earlier": 0, "source": 0, "unverifiable": 0}
    # every XD of a REQUANT/POOL with a check is paired with the later XQ of its address
    xd = np.nonzero(enc.cap_kind == hw.RES_XD)[0]
    assert (enc.cap_pair[xd] >= 0).all()
    assert (enc.cap_line[enc.cap_pair[xd]] > enc.cap_line[xd]).all()
    assert (enc.cap_addr[enc.cap_pair[xd]] == enc.cap_addr[xd]).all()


def test_verify(layer_prog):
    enc = encode(layer_prog)
    res = fake_results(enc)
    rep = enc.verify(res)
    assert rep["mismatches"] == [] and rep["unverified"] == 0 and rep["unverifiable"] == 0
    assert rep["checked"] == len(enc.chk_line) + int((enc.cap_pair >= 0).sum())
    bad = res.copy()
    bad["data"][5][0] ^= 4
    assert len(enc.verify(bad)["mismatches"]) >= 1
    with pytest.raises(ResultError):
        enc.verify(res[:-1])
    swapped = res.copy()
    swapped["tag"][3] += 1
    with pytest.raises(ResultError):
        enc.verify(swapped)


def test_result_decoding():
    res = np.zeros(2, dtype=hw.RES_DTYPE)
    lanes = [1, -2, 3, -(1 << 23), (1 << 23) - 1, 0, 7, -1]
    word = sum((v & 0xFFFFFF) << (24 * i) for i, v in enumerate(lanes))
    res["data"][0] = np.frombuffer(word.to_bytes(24, "little"), dtype=np.uint8)
    res["data"][1] = np.frombuffer((0x87654321).to_bytes(24, "little"), dtype=np.uint8)
    assert result_values(res)[0] == word
    assert result_lanes(res[:1], 24, signed=True).tolist() == [lanes]
    assert result_lanes(res[1:], 4).tolist() == [[1, 2, 3, 4, 5, 6, 7, 8]]


def test_wait_bits_rejected():
    p = assemble((EX / "conv1x1.cmd").read_text().splitlines(), psum_bw=24, static=False)
    with pytest.raises(EncodeError, match="WAIT"):
        encode(p)
    encode(assemble((EX / "conv1x1.cmd").read_text().splitlines(), psum_bw=24, static=True))


def _prog(lines):
    f, i, d = zip(*lines)
    exp = ["%x" % 5 for fl in f for b in (1, 5, 6, 4) if fl & (1 << b)]
    return Program(np.array(f, dtype=np.uint8), np.array(i, dtype=np.uint64), np.array(d, dtype=np.uint64), exp)


def words():
    """Control words: idle, xmem / pmem read and write of an address, consumers."""
    idle = bit("INST_CEN_XMEM") | bit("INST_WEN_XMEM") | bit("INST_CEN_PMEM") | bit("INST_WEN_PMEM")
    xa, pa = inst_bits()["INST_A_XMEM"][1], inst_bits()["INST_A_PMEM"][1]
    W = dict(idle=idle)
    W["xr"] = lambda a: (idle & ~bit("INST_CEN_XMEM")) | (a << xa)
    W["xw"] = lambda a: (idle & ~(bit("INST_CEN_XMEM") | bit("INST_WEN_XMEM"))) | (a << xa)
    W["xi"] = lambda a: idle | (a << xa)                       # idle port, address field a (a check)
    W["pr"] = lambda a: (idle & ~bit("INST_CEN_PMEM")) | (a << pa)
    W["pw"] = lambda a: (idle & ~(bit("INST_CEN_PMEM") | bit("INST_WEN_PMEM"))) | (a << pa)
    W["pi"] = lambda a: idle | (a << pa)
    return W


def how(enc):
    """(check line, how, entry of its capture) for the memory checks."""
    return [(int(enc.chk_line[k]), enc.chk_how[k], int(enc.cap_line[c]) if c >= 0 else -1)
            for k, c in enumerate(enc.chk_cap.tolist()) if enc.chk_flag[k] in (F_CHECK_XMEM, F_CHECK_PMEM)]


X, P = 1 << F_CHECK_XMEM, 1 << F_CHECK_PMEM


def test_check_on_idle_line_is_read_there():
    W = words()
    enc = encode(_prog([(X, W["xi"](12), 0), (0, W["idle"], 0)]))
    assert int(enc.cmds["w0"][0]) & hw.CMD_INST_MASK == W["xr"](12) and enc.cap_addr[0] == 12
    assert how(enc) == [(0, "exact", 0)] and enc.converted == {"xmem": 1, "pmem": 0}
    # a line that already reads the address is captured as it is, no conversion
    enc = encode(_prog([(X, W["xr"](12), 0), (0, W["idle"], 0)]))
    assert int(enc.cmds["w0"][0]) & hw.CMD_INST_MASK == W["xr"](12) and enc.converted["xmem"] == 0
    enc = encode(_prog([(P, W["pi"](5), 0), (0, W["idle"], 0)]))
    assert enc.cap_kind.tolist() == [hw.RES_PQ] and enc.converted["pmem"] == 1


@pytest.mark.parametrize("consumer", ["INST_L0_WR", "INST_IFIFO_WR"])
def test_read_that_would_be_consumed_moves(consumer):
    """The read on the check line would reach L0 / IFIFO: it goes to the next safe idle cycle,
    the program's own words are unchanged."""
    W = words()
    lines = [(0, W["xr"](3), 0), (X, W["xi"](12), 0), (0, W["idle"] | bit(consumer), 0), (0, W["idle"], 0)]
    enc = encode(_prog(lines))
    assert how(enc) == [(1, "later", 2)]
    inst = enc.cmds["w0"] & np.uint64(hw.CMD_INST_MASK)
    assert int(inst[1]) == W["xi"](12) and int(inst[2]) == W["xr"](12) | bit(consumer)
    # a pmem read the SFU would accumulate
    acc = W["idle"] | bit("INST_ACC")
    enc = encode(_prog([(0, W["pr"](3), 0), (P, W["pi"](9), 0), (0, acc, 0), (0, W["idle"], 0)]))
    assert how(enc) == [(1, "later", 2)]
    # under MAXPOOL acc reads xmem_q instead, so a pmem read there is harmless
    pool = acc | (3 << inst_bits()["INST_SFU_OP"][1])
    assert how(encode(_prog([(0, W["pr"](3), 0), (P, W["pi"](9), 0), (0, pool, 0)]))) == [(1, "exact", 1)]


def test_same_address_read_is_harmless():
    """If the last real read of the port read the checked word and the word was not written
    since, a read of it changes nothing even with a consumer pending."""
    W = words()
    l0 = W["idle"] | bit("INST_L0_WR")
    enc = encode(_prog([(0, W["xr"](12), 0), (0, W["xw"](13), 0), (X, W["xi"](12), 0), (0, l0, 0)]))
    assert how(enc) == [(2, "exact", 2)]
    # ... but not if the word was written in between: then the read moves past the consumer
    enc = encode(_prog([(0, W["xr"](12), 0), (0, W["xw"](12), 0), (X, W["xi"](12), 0), (0, l0, 0)]))
    assert how(enc) == [(2, "later", 3)]


def test_check_on_a_write_reads_before_it():
    """core_prog_tb's check on a line that writes the address sees the old word: an idle cycle
    after the previous write verifies it; with none, the capture of the previous write does."""
    W = words()
    enc = encode(_prog([(0, W["xw"](12), 0), (0, W["idle"], 0), (X, W["xw"](12), 0)]))
    assert how(enc) == [(2, "earlier", 1)]
    enc = encode(_prog([(0, W["xw"](12), 0), (X, W["xw"](12), 0), (0, W["idle"], 0)]))
    assert how(enc) == [(1, "source", 0)] and enc.cap_kind.tolist() == [hw.RES_XD]
    assert enc.chk_why == [""] and enc.cap_check.tolist() == [0]


def test_pmem_source_and_unverifiable():
    W = words()
    # the word was written from sfp_out (no ofifo_rd the cycle before): CAP_SFP of the write
    enc = encode(_prog([(0, W["idle"], 0), (0, W["pw"](5), 0), (P, W["pw"](5), 0)]))
    assert how(enc) == [(2, "source", 1)] and enc.cap_kind.tolist() == [hw.RES_SFP]
    # a psum store from the OFIFO: no capture can see it, reported by name
    ofrd = W["idle"] | bit("INST_OFIFO_RD")
    enc = encode(_prog([(0, ofrd, 0), (0, W["pw"](5), 0), (P, W["pw"](5), 0)]))
    assert how(enc) == [(2, "unverifiable", -1)] and enc.n_results == 0
    assert enc.unverifiable() == [dict(line=2, check="CHECK_PMEM", addr=5, why="ofifo")]
    assert enc.verify(np.zeros(0, dtype=hw.RES_DTYPE))["unverifiable"] == 1
    assert "CHECK_PMEM 2 0x005 unverifiable -1 ofifo" in enc.checks_text()
    # a reset in that cycle clears the select: the write stores sfp_out
    enc = encode(_prog([(1 << F_RESET, ofrd, 0), (0, W["pw"](5), 0), (P, W["pw"](5), 0)]))
    assert how(enc) == [(2, "source", 1)]


def test_matching_moves_a_check_to_free_a_slot():
    """Check A (line 1) can be read in slots 3 or 5, check B (line 3) only in slot 3 (its word is
    rewritten at 4, and slot 1 would feed the acc at 2). Taking slots in line order alone would
    leave B without one; the matching gives A slot 5 and B slot 3."""
    W = words()
    lines = [(0, W["pr"](6), 0), (P, W["pi"](9), 0), (0, W["pr"](8) | bit("INST_ACC"), 0), (P, W["pi"](7), 0),
             (0, W["pw"](7), 0), (0, W["idle"], 0)]
    enc = encode(_prog(lines))
    assert how(enc) == [(1, "later", 5), (3, "exact", 3)]
    inst = enc.cmds["w0"] & np.uint64(hw.CMD_INST_MASK)
    assert int(inst[5]) == W["pr"](9) and int(inst[3]) == W["pr"](7)


def test_tb_program_moves_checks_with_their_reads():
    W = words()
    lines = [(0, W["xr"](3), 0), (X, W["xi"](12), 0), (0, W["idle"] | bit("INST_L0_WR"), 0), (0, W["idle"], 0)]
    p = _prog(lines)
    tb = encode(p).tb_program(p)
    assert tb.flags.tolist() == [0, 0, X, 0] and tb.expects == ["5"]
    assert int(tb.inst[2]) == W["xr"](12) | bit("INST_L0_WR")


def test_refusals():
    W = words()
    with pytest.raises(EncodeError, match="x_src"):
        encode(_prog([(1 << F_CHECK_XSRC, W["idle"], 0)]))
    with pytest.raises(EncodeError, match="WAIT"):
        encode(_prog([(1 << 2, W["idle"], 0)]))


def test_xd_pairing_cancelled_by_write():
    W = words()
    xsrc = W["xw"](7) | bit("INST_X_SRC")
    p = _prog([(1 << F_CHECK_XSRC, xsrc, 0), (0, W["xw"](7), 0), (X, W["xi"](7), 0), (0, W["idle"], 0)])
    enc = encode(p)
    assert enc.cap_pair[0] == -1                  # the bus write at line 1 replaced the code
    p2 = _prog([(1 << F_CHECK_XSRC, xsrc, 0), (0, W["idle"], 0), (X, W["xi"](7), 0), (0, W["idle"], 0)])
    assert encode(p2).cap_pair[0] == 1
