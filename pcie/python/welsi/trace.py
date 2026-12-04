"""Compile a graph once and learn, from the compiler itself, which program words depend on the
input and which tensor element every checked value is.

The backend (software/compiler/backend.py, unchanged) is run with four of its module functions
wrapped for the duration of the call:

  evaluate        its per-layer values are returned with a tag in the high bits of every
                  element (value + tag << 32, tag = 1 + global element id over the tensors that
                  reach the program: the graph input, each layer's pre-pool codes and output).
                  The low bits are the true value, so every masked 4- or 24-bit lane is unchanged.
  vec             (lanes -> hex word) strips the tags, packs the true values as before, and if any
                  lane carried a tag returns a placeholder token instead and records (true word,
                  lane tags, lane width). Words of untagged values (weights, constants) are
                  returned unchanged.
  _emit_pixel_out after each REQUANT window, appends ` welsi_xsrc=<placeholder>` with the tags of
                  the code word it writes (the CHECK_XSRC value; in check='final' the backend has
                  no expect for it)
  _emit_pool      the same for each POOL line with xwb= (the pooled code word)

The placeholders are hex, so the backend's own cycle estimates (which run the assembler on
the lines) are unaffected, and the extra key= token is ignored by the assembler. Afterwards
resolve() puts the true words back and removes the tokens: the command list is the one the
unwrapped backend emits (tests/test_runtime.py compares them), and every placeholder position
tells which LOAD word is an input word (and which input elements are its lanes) and which
tensor elements an expect / XSRC value is.
"""
from __future__ import annotations

import contextlib
import re
import threading
from dataclasses import dataclass, field

import numpy as np

from ._compiler import modules

SHIFT = 32
_PH_FMT = "57454c5349%030x"                   # "WELSI" + serial: 40 hex digits, never a real word
_PH_RE = re.compile(r"57454c5349([0-9a-f]{30})")
_XSRC_RE = re.compile(r" welsi_xsrc=(57454c5349[0-9a-f]{30})")
_lock = threading.Lock()


@dataclass
class TensorSlot:
    key: str            # reference.run(keep_acc=True) key
    size: int
    offset: int         # tag of element 0


@dataclass
class Trace:
    tensors: list[TensorSlot] = field(default_factory=list)
    entries: list[tuple] = field(default_factory=list)   # (true word | None, tags tuple, bits)
    next_tag: int = 1

    def tag(self, arr: np.ndarray, key: str) -> np.ndarray:
        a = np.asarray(arr, dtype=np.int64)
        off = self.next_tag
        self.tensors.append(TensorSlot(key, int(a.size), off))
        self.next_tag += int(a.size)
        ids = (np.arange(a.size, dtype=np.int64) + off).reshape(a.shape)
        return a + (ids << SHIFT)

    def placeholder(self, word, tags, bits) -> str:
        self.entries.append((word, tuple(int(t) for t in tags), bits))
        return _PH_FMT % (len(self.entries) - 1)

    def slot_of(self, tag: int) -> TensorSlot:
        for s in self.tensors:
            if s.offset <= tag < s.offset + s.size:
                return s
        raise KeyError(tag)


def tag_of(v) -> int:
    return (int(v) + (1 << (SHIFT - 1))) >> SHIFT


def untag(v) -> int:
    v = int(v)
    return v - (tag_of(v) << SHIFT)


@contextlib.contextmanager
def traced(graph, trace: Trace):
    """Wrap the backend functions (see module docstring) while the block runs."""
    be = modules().backend
    orig = {k: getattr(be, k) for k in ("evaluate", "vec", "_emit_pixel_out", "_emit_pool")}

    def evaluate(layers, x, ref=None):
        vals = orig["evaluate"](layers, x, ref)
        out = []
        prev = None
        for i, (L, v) in enumerate(zip(layers, vals)):
            v = dict(v)
            # a later layer's input is the previous output with its tags: a layer whose input the
            # host loads (host spill) loads words that carry them (patched from captures at run time)
            v["in"] = trace.tag(v["in"], graph.input.name) if i == 0 else prev.reshape(np.shape(v["in"]))
            if "codes" in v:
                v["codes"] = trace.tag(v["codes"], L.name + ":prepool")
            v["out"] = trace.tag(v["out"], L.out)
            prev = v["out"]
            out.append(v)
        return out

    def vec(values, bits):
        ints = [int(v) for v in values]
        tags = [tag_of(v) for v in ints]
        if not any(tags):
            return orig["vec"](ints, bits)
        word = orig["vec"]([v - (t << SHIFT) for v, t in zip(ints, tags)], bits)
        return trace.placeholder(word, tags, bits)

    def lane_tags(arr, o, y, x, co, cols):
        co_valid = min(cols, co - o * cols)
        return [tag_of(arr[o * cols + t, y, x]) if t < co_valid else 0 for t in range(cols)]

    def emit_pixel_out(e, L, v, lout, temp_base, o, y, xx, y0, addrs, hw, check, last, **kw):
        orig["_emit_pixel_out"](e, L, v, lout, temp_base, o, y, xx, y0, addrs, hw, check, last, **kw)
        if L.requant is not None:
            if not e.lines[-1].startswith("REQUANT "):
                raise AssertionError("welsi.trace: _emit_pixel_out did not end with REQUANT: %r" % e.lines[-1])
            ph = trace.placeholder(None, lane_tags(v["codes"], o, y, xx, L.co, hw.cols), 4)
            e.lines[-1] = e.lines[-1] + " welsi_xsrc=" + ph

    def emit_pool(e, L, v, lout, temp_base, o, y0, r, hw, check, last, **kw):
        n0 = len(e.lines)
        orig["_emit_pool"](e, L, v, lout, temp_base, o, y0, r, hw, check, last, **kw)
        ph_, pw_ = L.out_hw
        k, ps = L.pool
        x0, tw = kw.get("tile") or (0, L.conv_hw[1])
        # the pooled pixels of this band (and tile): a host-spill window reuses its addresses
        where = {lout.at(o, py, px): (py, px) for py in range(ph_) for px in range(pw_)
                 if py * ps >= y0 and py * ps + k <= y0 + r and px * ps >= x0 and px * ps + k <= x0 + tw}
        for j in range(n0, len(e.lines)):
            ln = e.lines[j]
            if ln.startswith("POOL ") and " xwb=" in ln:
                dst = int(ln.split(" xwb=")[1].split()[0], 0)
                py, px = where[dst]
                ph = trace.placeholder(None, lane_tags(v["out"], o, py, px, L.co, hw.cols), 4)
                e.lines[j] = ln + " welsi_xsrc=" + ph

    with _lock:
        be.evaluate, be.vec = evaluate, vec
        be._emit_pixel_out, be._emit_pool = emit_pixel_out, emit_pool
        try:
            yield trace
        finally:
            for k, f in orig.items():
                setattr(be, k, f)


@dataclass
class Slot:
    command: int        # index in the command list
    what: str           # 'load' | 'expect' | 'xsrc'
    word: int           # LOAD: word index within the command
    entry: int          # trace entry


def resolve(commands: list[str], trace: Trace) -> tuple[list[str], list[Slot]]:
    """True command lines (placeholders replaced, welsi_xsrc tokens removed) and where every
    placeholder was."""
    out, slots = [], []
    for ci, line in enumerate(commands):
        if "57454c5349" not in line:
            out.append(line)
            continue
        m = _XSRC_RE.search(line)
        if m:
            slots.append(Slot(ci, "xsrc", -1, int(m.group(1)[10:], 16)))
            line = line[:m.start()] + line[m.end():]
        toks = line.split(" ")
        op = toks[0]
        for k, t in enumerate(toks):
            mm = _PH_RE.fullmatch(t.split("=", 1)[1] if t.startswith("expect=") else t)
            if not mm:
                if _PH_RE.search(t):
                    raise AssertionError("welsi.trace: placeholder in an unexpected place: %r" % line)
                continue
            entry = int(mm.group(1), 16)
            word = trace.entries[entry][0]
            if op == "LOAD" and k >= 2:
                slots.append(Slot(ci, "load", k - 2, entry))
                toks[k] = word
            elif (op in ("REQUANT", "SFU", "POOL", "STORE") and t.startswith("expect=")):
                slots.append(Slot(ci, "expect", -1, entry))
                toks[k] = "expect=" + word
            elif op == "XMEM_CHECK" and k == 2:
                slots.append(Slot(ci, "expect", -1, entry))
                toks[k] = word
            else:
                raise AssertionError("welsi.trace: placeholder in an unexpected place: %r" % line)
        out.append(" ".join(toks))
    return out, slots
