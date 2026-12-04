"""welsi.compile: a torch model -> a torch.nn.Module that runs on the WELSI device.

    cm = welsi.compile(model, (3, 16, 16), check="layer")   # compiles once
    logits = cm(x_float)                                      # [N, 10] float64, per image on the device
    cm.last_stats                                             # cycles, entries, captures, times, mismatches

Compile (once): frontend.from_torch -> backend.compile_graph on a fixed pseudo-random input,
traced (welsi.trace) -> assemble in memory (welsi.asm) -> encode (welsi.progbin). The schedule
does not depend on the data (hardware/compiled/RESULTS.md), so only the load-bus words that carry
input codes change from one input to the next. The trace says which program lines those are and
which input element each of their 8 lanes is (the patch map), and which tensor element every
checked lane is (the check map).

Forward, per image: frontend.input_codes (host quantization), patch the input words into a copy
of the cached command array, run it, decode the final raw sums from the CAP_SFP results and turn
them into logits with reference.logits (float64). With check != "none", every captured value is
compared with reference.run(..., keep_acc=True) for that input.
"""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from . import hw
from ._compiler import modules
from .asm import (F_CHECK_MODE_ERR, F_CHECK_PMEM, F_CHECK_SFP, F_CHECK_XMEM, F_CHECK_XSRC, Program, assemble,
                  expect_positions)
from .progbin import Encoded, encode, result_lanes
from .trace import _PH_FMT, _PH_RE, Trace, resolve, traced

CHECKS = ("final", "layer", "none")
LANES = 8


class CheckMismatch(RuntimeError):
    """A captured value differs from the integer reference."""

    def __init__(self, msg, mismatches):
        super().__init__(msg)
        self.mismatches = mismatches


@dataclass
class Build:
    """Everything a compile produces (one input)."""
    graph: object
    commands: list[str]          # the backend's command file lines (true words)
    program: Program             # assembled, static
    enc: Encoded
    compile_seconds: float
    stats: dict
    traced_commands: list[str] | None = None    # the same with welsi.trace placeholders (traced compile)


def example_codes(graph, seed: int = 284) -> np.ndarray:
    """A fixed pseudo-random input in the graph's code range (signed -8..7 or unsigned 0..15)."""
    rng = np.random.default_rng(seed)
    lo, hi = (-8, 7) if graph.input.signed else (0, 15)
    return rng.integers(lo, hi + 1, size=tuple(graph.input.shape), dtype=np.int64)


def _backend_check(check):
    if check not in CHECKS:
        raise ValueError("check must be one of %s" % (CHECKS,))
    return "layer" if check == "layer" else "final"


def build_program(graph, codes, check="final", mode="auto", psum_bw=24, trace: Trace | None = None, hwc=None):
    """The plain pipeline for one input (no patching): reference.run -> compile_graph ->
    assemble -> encode. With `trace`, the backend runs traced and the slots are returned too.
    hwc: the compiler's HwConfig (default: the course core at psum_bw)."""
    m = modules()
    t0 = time.perf_counter()
    hwc = hwc if hwc is not None else m.ir.HwConfig(psum_bw=psum_bw)
    ref = m.reference.run(graph, codes, psum_bw=psum_bw)
    if trace is not None:
        with traced(graph, trace):
            prog = m.backend.compile_graph(graph, codes, ref, hwc, check=_backend_check(check), mode=mode)
        raw = list(prog.commands)
        commands, slots = resolve(raw, trace)

        def true_word(text):
            mm = _PH_RE.fullmatch(text)
            return trace.entries[int(mm.group(1), 16)][0] if mm else None
        # one placement of the traced list, true words substituted (= the plain compile's program)
        asm = assemble(raw, psum_bw=psum_bw, static=True, words=true_word)
    else:
        raw = None
        prog = m.backend.compile_graph(graph, codes, ref, hwc, check=_backend_check(check), mode=mode)
        commands, slots = list(prog.commands), []
        asm = assemble(commands, psum_bw=psum_bw, static=True)
    if check == "none":
        keep = [i for i in np.nonzero(asm.flags & (1 << F_CHECK_SFP))[0].tolist()]
        # a host-spilled program needs the code words the host keeps (CAP_XD), whatever the check
        spill = any(ls.get("spill_in") for ls in prog.stats.get("layers", ()))
        enc = encode(asm, psum_bw, captures="keep", keep_lines=keep, keep_xd=spill)
    else:
        enc = encode(asm, psum_bw)
    return Build(graph, commands, asm, enc, time.perf_counter() - t0, prog.stats, raw), slots


class CompiledModel(nn.Module):
    """A model compiled for the WELSI device. forward(x) takes the float input the torch model
    takes ([N, C, H, W] or [C, H, W]) and returns float64 logits ([N, n_out] or [n_out])."""

    def __init__(self, model: nn.Module | None, input_shape, device=None, check: str = "final", mode: str = "auto",
                 psum_bw: int = 24, name: str | None = None, on_mismatch: str = "raise", graph=None, hw_config=None):
        super().__init__()
        if on_mismatch not in ("raise", "record"):
            raise ValueError("on_mismatch must be 'raise' or 'record'")
        m = modules()
        t0 = time.perf_counter()
        self.model = model.eval() if model is not None else None
        self.check, self.mode, self.psum_bw, self.on_mismatch = check, mode, psum_bw, on_mismatch
        self.input_shape = tuple(int(v) for v in input_shape)
        hwc = hw_config if hw_config is not None else m.ir.HwConfig(psum_bw=psum_bw)
        # graph: an ir.Graph to compile instead of lowering `model` (forward then needs codes:
        # run_codes / forward_codes)
        self.graph = graph if graph is not None else m.frontend.from_torch(
            self.model, self.input_shape, name or type(model).__name__.lower(), hwc)
        self._device = device
        self.trace = Trace()
        codes0 = example_codes(self.graph)
        self.build, slots = build_program(self.graph, codes0, check, mode, psum_bw, self.trace, hwc)
        self._make_maps(slots)
        self._self_check(codes0)
        self.compile_seconds = time.perf_counter() - t0
        self.last_stats: dict = {}
        self.history: list[dict] = []

    # ------------------------------------------------------------------ compile-time maps
    def _make_maps(self, slots):
        """Patch map and check map. The tight placement overlaps commands, so where a command's
        words went is found without line ranges: LOAD words and x_src write-backs through the
        program's xmem writes in command order (welsi.asm xwrites), and every traced expect value
        through its placeholder text (the program is the traced command list assembled once, true
        words substituted: welsi.asm.assemble(words=...))."""
        tr, prog, enc = self.trace, self.build.program, self.build.enc
        inp = tr.tensors[0]
        if inp.key != self.graph.input.name:
            raise AssertionError("welsi: the first traced tensor is not the graph input")
        at_expect = {text: (line, flag) for text, line, flag in expect_positions(prog)}
        xw = {(c, k): line for c, k, line in prog.xwrites}
        xsrc_line = {c: line for c, k, line in prog.xwrites if prog.flags[line] & (1 << F_CHECK_XSRC)}
        # input patch map: LOAD words whose lanes are input codes or (host spill) codes of a map
        # the device wrote earlier and the host keeps from its captures
        outs = {self.graph.input.name} | {op.out for op in self.graph.ops}
        lines, lanes, ptags = [], [], []
        prov = {}                          # (program line, check flag) -> trace entry
        for s in slots:
            _, tags, bits = tr.entries[s.entry]
            if s.what == "load":
                if bits != 4 or any(t and tr.slot_of(t).key not in outs for t in tags):
                    raise AssertionError("welsi: a LOAD word carries values that are not input or layer output codes")
                line = xw.get((s.command, s.word))
                if line is None:
                    raise AssertionError("welsi: LOAD word %d of command %d is not an xmem write" % (s.word, s.command))
                lines.append(line)
                lanes.append([t - inp.offset if t and inp.offset <= t < inp.offset + inp.size else -1 for t in tags])
                ptags.append(list(tags))
            elif s.what == "xsrc":
                if s.command not in xsrc_line:
                    raise AssertionError("welsi: command %d (%r) has no CHECK_XSRC write" % (s.command, self.build.commands[s.command]))
                prov[(xsrc_line[s.command], F_CHECK_XSRC)] = s.entry
            else:
                pos = at_expect.get(_PH_FMT % s.entry)
                if pos is None:
                    raise AssertionError("welsi: traced expect value %d of command %d is not in the program" % (s.entry, s.command))
                if pos[1] not in (F_CHECK_SFP, F_CHECK_XMEM, F_CHECK_PMEM):
                    raise AssertionError("welsi: unexpected check flag %d" % pos[1])
                prov[pos] = s.entry
        order = np.argsort(lines, kind="stable")
        self.patch_lines = np.asarray(lines, dtype=np.int64)[order]
        self.patch_lanes = np.asarray(lanes, dtype=np.int64).reshape(-1, LANES)[order]
        self.patch_tags = np.asarray(ptags, dtype=np.int64).reshape(-1, LANES)[order]
        if len(set(self.patch_lines.tolist())) != len(self.patch_lines):
            raise AssertionError("welsi: two input words on one program line")

        # check map, aligned with the captures (result order): an XD capture of a CHECK_XSRC write
        # is the code word written; any other capture is the value of the check it verifies
        n = enc.n_results
        self.cap_tags = np.zeros((n, LANES), dtype=np.int64)
        self.cap_bits = np.zeros(n, dtype=np.int64)
        self.cap_has_prov = np.zeros(n, dtype=bool)
        for i, (line, kind) in enumerate(zip(enc.cap_line.tolist(), enc.cap_kind.tolist())):
            e = prov.get((line, F_CHECK_XSRC)) if kind == hw.RES_XD else None
            k = int(enc.cap_check[i])
            if e is None and k >= 0:
                e = prov.get((int(enc.chk_line[k]), int(enc.chk_flag[k])))
            if e is not None:
                _, tags, bits = tr.entries[e]
                self.cap_tags[i] = tags
                self.cap_bits[i] = bits
                self.cap_has_prov[i] = True
        missing = [i for i in range(n) if not self.cap_has_prov[i] and enc.cap_kind[i] != hw.RES_STAT]
        if missing:
            i = missing[0]
            raise AssertionError("welsi: %d captures without a reference value (first: line %d kind %s)"
                                 % (len(missing), enc.cap_line[i], hw.RES_NAMES[int(enc.cap_kind[i])]))
        # final output: which SFP capture lanes are which raw sums
        last = self.graph.ops[-1]
        fin = next(s for s in tr.tensors if s.key == last.out)
        self.final_slot = fin
        sfp = np.nonzero(enc.cap_kind == hw.RES_SFP)[0]
        t = self.cap_tags[sfp]
        sel = (t >= fin.offset) & (t < fin.offset + fin.size)
        self.out_cap = np.repeat(sfp, LANES).reshape(-1, LANES)[sel]
        self.out_lane = np.tile(np.arange(LANES), (len(sfp), 1))[sel]
        self.out_index = t[sel] - fin.offset
        self.raw_out = getattr(last, "requant", None) is None
        if not self.raw_out:                # a sub-graph that ends in codes (checked, no logits)
            self.out_cap = self.out_lane = self.out_index = np.zeros(0, dtype=np.int64)
        elif sorted(self.out_index.tolist()) != list(range(fin.size)):
            raise AssertionError("welsi: the SFP captures do not cover the %d final raw sums once each" % fin.size)
        self.n_out = fin.size if self.raw_out else 0
        self._make_segments()

    def _make_segments(self):
        """Host spill: the jobs the stream is played in. A LOAD word whose lanes are codes the
        device wrote (not input codes) can be filled only after the capture of that write has come
        back, so the stream is cut before the first such word whose producing capture is in the
        current job. Each XD capture with a reference tag fills the host copy of that tensor
        element; a layer without max-pool writes its output codes as REQUANT write-backs, whose
        tags are its pre-pool tensor's, so those fill the output tensor too (self.alias)."""
        tr, enc = self.trace, self.build.enc
        inp = tr.tensors[0]
        self.n_tags = tr.next_tag
        slot = {t.key: t for t in tr.tensors}
        self.alias = []                                   # (output offset, pre-pool offset, size)
        for op in self.graph.ops:
            pre = slot.get(op.name + ":prepool")
            if pre is not None and getattr(op, "pool", None) is None and op.out in slot:
                self.alias.append((slot[op.out].offset, pre.offset, pre.size))
        xd = np.nonzero((enc.cap_kind == hw.RES_XD) & self.cap_has_prov)[0]
        self.xd_caps = xd
        src = np.full(self.n_tags, -1, dtype=np.int64)    # entry of the capture that brings each tag
        t = self.cap_tags[xd]
        src[t.reshape(-1)] = np.repeat(enc.cap_line[xd], LANES)
        src[0] = -1
        for dst, pre, n in self.alias:
            src[dst:dst + n] = src[pre:pre + n]
        pt = self.patch_tags
        is_inp = (pt >= inp.offset) & (pt < inp.offset + inp.size)
        need_t = np.where((pt == 0) | is_inp, -1, src[pt])
        if np.any((pt != 0) & ~is_inp & (need_t < 0)):
            raise AssertionError("welsi: a host-loaded word needs codes no capture of the program brings back")
        need = need_t.max(axis=1) if len(pt) else np.zeros(0, dtype=np.int64)
        if np.any(need >= self.patch_lines):
            raise AssertionError("welsi: a host-loaded word comes before the write of its codes")
        cuts, start = [0], 0
        for line, nd in zip(self.patch_lines.tolist(), need.tolist()):
            if nd >= start:
                cuts.append(line)
                start = line
        cuts.append(len(enc.cmds))
        self.segments = list(zip(cuts[:-1], cuts[1:]))
        self.spilled = len(self.segments) > 1 or bool(np.any((pt != 0) & ~is_inp))

    def _host_ref(self, codes) -> np.ndarray:
        """Host values by tag as the compiler assumed them: the input codes, and for a spilled
        program every tensor from reference.run (what the device writes when it is correct)."""
        if self.spilled:
            return self._ref(codes)
        host = np.zeros(self.n_tags, dtype=np.int64)
        inp = self.trace.tensors[0]
        host[inp.offset:inp.offset + inp.size] = np.asarray(codes, dtype=np.int64).reshape(-1)
        return host

    def _patch_words(self, host: np.ndarray, sel=None) -> np.ndarray:
        tags = self.patch_tags if sel is None else self.patch_tags[sel]
        v = host[tags] & 0xF                              # tag 0 -> host[0] = 0
        return (v << (4 * np.arange(LANES, dtype=np.int64))).sum(axis=1).astype(np.uint32)

    def _self_check(self, codes0):
        """The maps reproduce the compile-time program and every expect value it verifies."""
        words = self._patch_words(self._host_ref(codes0))
        if not np.array_equal(words, self.build.program.d[self.patch_lines].astype(np.uint32)):
            raise AssertionError("welsi: the input patch map does not reproduce the compiled input words")
        ref = self._ref(codes0)
        exp = self._expected_lanes(ref)
        enc = self.build.enc
        for k, c in enumerate(enc.chk_cap.tolist()):
            if c < 0 or not self.cap_has_prov[c] or enc.chk_flag[k] == F_CHECK_MODE_ERR:
                continue
            bits = int(self.cap_bits[c])
            word = sum((int(v) & ((1 << bits) - 1)) << (bits * j) for j, v in enumerate(exp[c]))
            if word != enc.chk_expect[k]:
                raise AssertionError("welsi: the check map does not reproduce expect value %d (line %d)"
                                     % (k, enc.chk_line[k]))
        bad = enc.unverifiable()
        if bad:                             # never silent: summary()["checks"] counts them too
            warnings.warn("welsi: %d check(s) of this program cannot be verified on the device "
                          "(device.md 4), first: %s" % (len(bad), bad[0]))

    # ------------------------------------------------------------------ per input
    def commands_for_codes(self, codes) -> np.ndarray:
        """The whole stream for one input. A host-spilled program gets the reference codes in its
        host-loaded words (what the device produces when it computes correctly; forward() plays
        the stream job by job and loads what the device actually captured)."""
        codes = np.asarray(codes, dtype=np.int64).reshape(self.graph.input.shape)
        cmds = self.build.enc.cmds.copy()
        cmds["d_xmem"][self.patch_lines] = self._patch_words(self._host_ref(codes))
        return cmds

    def run_codes(self, dev, codes):
        """Play the stream for one input on `dev`, job by job (self.segments): before each job its
        host-loaded words are filled from the host copy of the tensors, which the previous jobs'
        CAP_XD captures filled. Returns (results, RunStats summed over the jobs, jobs)."""
        codes = np.asarray(codes, dtype=np.int64).reshape(self.graph.input.shape)
        enc = self.build.enc
        if not self.spilled:
            res, st = dev.run(self.commands_for_codes(codes))
            return res, st, 1
        cmds = enc.cmds.copy()
        host = np.zeros(self.n_tags, dtype=np.int64)
        inp = self.trace.tensors[0]
        host[inp.offset:inp.offset + inp.size] = codes.reshape(-1)
        parts, sts = [], []
        xd_line = enc.cap_line[self.xd_caps]
        for a, b in self.segments:
            i0, i1 = np.searchsorted(self.patch_lines, [a, b])
            if i1 > i0:
                cmds["d_xmem"][self.patch_lines[i0:i1]] = self._patch_words(host, slice(i0, i1))
            c0 = int(np.searchsorted(enc.cap_line, a))
            res, st = dev.run(cmds[a:b])
            parts.append(res)
            sts.append(st)
            j0, j1 = np.searchsorted(xd_line, [a, b])
            if j1 > j0:
                caps = self.xd_caps[j0:j1]
                lanes = result_lanes(res[caps - c0], 4)
                tags = self.cap_tags[caps]
                host[tags[tags > 0]] = lanes[tags > 0]
                for dst, pre, n in self.alias:
                    host[dst:dst + n] = host[pre:pre + n]
        res = np.concatenate(parts) if parts else np.zeros(0, dtype=hw.RES_DTYPE)
        last = sts[-1]
        jc = [s.job_clocks for s in sts]
        st = type(last)(sum(s.cycles for s in sts), int(np.bitwise_or.reduce([s.err for s in sts])),
                        sum(s.cmd_done for s in sts), sum(s.wall for s in sts), sum(s.res_count for s in sts),
                        last.cycles_total, None if None in jc else sum(jc), last.clk_hz)
        return res, st, len(self.segments)

    def input_codes(self, x) -> np.ndarray:
        """Host quantization, exactly frontend.input_codes (batch [N, *shape])."""
        x = torch.as_tensor(x)
        if x.dim() == len(self.input_shape):
            x = x.unsqueeze(0)
        return modules().frontend.input_codes(self.model, x)

    def commands_for(self, x) -> np.ndarray:
        """Command entries for one float input."""
        return self.commands_for_codes(self.input_codes(x)[0])

    def _ref(self, codes) -> np.ndarray:
        """reference.run(keep_acc=True) for one input, as one int64 vector indexed by tag."""
        out = modules().reference.run(self.graph, np.asarray(codes, dtype=np.int64), psum_bw=self.psum_bw,
                                      keep_acc=True)
        parts = [np.zeros(1, dtype=np.int64)]
        for s in self.trace.tensors:
            a = np.asarray(out[s.key]).reshape(-1)
            if a.size != s.size:
                raise AssertionError("welsi: reference %r has %d values, the program %d" % (s.key, a.size, s.size))
            parts.append(a.astype(np.int64))
        return np.concatenate(parts)

    def _expected_lanes(self, ref_flat) -> np.ndarray:
        return ref_flat[self.cap_tags] * (self.cap_tags != 0)

    @property
    def device(self):
        if self._device is None or isinstance(self._device, str):
            from .transport import open as open_device
            self._device = open_device(self._device)
        return self._device

    def _check_device(self, dev):
        info = dev.info()
        if info.get("psum_bw") not in (None, self.psum_bw):
            raise RuntimeError("the device is built with psum_bw %s, the program needs %d" % (info.get("psum_bw"), self.psum_bw))

    def compare(self, results, codes) -> tuple[int, list[dict]]:
        """Every captured value with a reference value against reference.run for `codes`."""
        enc = self.build.enc
        exp = self._expected_lanes(self._ref(codes))
        mism, checked = [], 0
        for bits in (24, 4):
            for kind in (hw.RES_SFP, hw.RES_XD, hw.RES_XQ, hw.RES_PQ):
                idx = np.nonzero(self.cap_has_prov & (self.cap_bits == bits) & (enc.cap_kind == kind))[0]
                if not len(idx):
                    continue
                got = result_lanes(results[idx], bits)
                want = exp[idx] & ((1 << bits) - 1)
                bad = np.nonzero((got != want).any(axis=1))[0]
                checked += len(idx)
                for j in bad[:20].tolist():
                    i = int(idx[j])
                    mism.append(dict(index=i, line=int(enc.cap_line[i]), kind=hw.RES_NAMES[kind],
                                     expected=want[j].tolist(), got=got[j].tolist()))
                if len(bad) > 20:
                    mism.append(dict(more=int(len(bad) - 20), kind=hw.RES_NAMES[kind]))
        # constant expects (CHECK_MODE_ERR -> STAT bit 0)
        st = np.nonzero(enc.cap_kind == hw.RES_STAT)[0]
        for i in st.tolist():
            e = enc.cap_expect[i]
            if e is None:
                continue
            checked += 1
            got = int(results["data"][i][0]) & 1
            if got != (e & 1):
                mism.append(dict(index=i, line=int(enc.cap_line[i]), kind="STAT", expected=e & 1, got=got))
        return checked, mism

    def forward_codes(self, codes):
        """forward() on input codes [N, *shape] (the host quantization already done)."""
        return self.forward(None, codes=np.asarray(codes, dtype=np.int64))

    def forward(self, x, codes=None):
        t0 = time.perf_counter()
        if codes is None:
            x = torch.as_tensor(x)
            single = x.dim() == len(self.input_shape)
            codes = self.input_codes(x)
        else:
            single = codes.ndim == len(self.input_shape)
            if single:
                codes = codes[None]
        dev = self.device
        if not self.history:
            self._check_device(dev)
        ref_mod = modules().reference
        last = self.graph.ops[-1]
        logits = np.empty((len(codes), self.n_out), dtype=np.float64)
        per = []
        all_mism = []
        for b in range(len(codes)):
            res, st, jobs = self.run_codes(dev, codes[b])
            self.build.enc.check_stream(res)
            if self.raw_out:
                lanes = result_lanes(res[self.out_cap], 24 if self.psum_bw == 24 else self.psum_bw, signed=True)
                acc = np.zeros(self.n_out, dtype=np.int64)
                acc[self.out_index] = lanes[np.arange(len(self.out_cap)), self.out_lane]
                logits[b] = ref_mod.logits(self.graph, {last.out: acc.reshape(self.graph.tensor(last.out).shape)})
            checked, mism = (0, [])
            if self.check != "none":
                checked, mism = self.compare(res, codes[b])
            for mm in mism:
                mm["image"] = b
            all_mism += mism
            # job_clocks / hw_time / duty: the modelled hardware time (device.md 7), None from a
            # device that does not report it; device_wall is the simulation's wall time
            per.append(dict(cycles=st.cycles, cmd_done=st.cmd_done, err=st.err, device_wall=st.wall,
                            job_clocks=getattr(st, "job_clocks", None), clk_hz=getattr(st, "clk_hz", None),
                            hw_time=getattr(st, "hw_time", None), duty=getattr(st, "duty", None),
                            entries=len(self.build.enc.cmds), captures=len(res), checked=checked,
                            mismatches=len(mism), jobs=jobs))
        total = time.perf_counter() - t0
        dev_wall = sum(p["device_wall"] for p in per)
        hw_times = [p["hw_time"] for p in per]
        self.last_stats = dict(images=len(codes), entries=len(self.build.enc.cmds), captures=self.build.enc.n_results,
                               cycles=[p["cycles"] for p in per], checked=sum(p["checked"] for p in per),
                               job_clocks=[p["job_clocks"] for p in per],
                               hw_time=sum(hw_times) if hw_times and None not in hw_times else None,
                               device_wall=dev_wall, total_wall=total, python_overhead=total - dev_wall,
                               mismatches=all_mism, per_image=per, check=self.check)
        self.history.append(self.last_stats)
        if all_mism and self.on_mismatch == "raise":
            raise CheckMismatch("%d captured value(s) differ from the integer reference, first: %s"
                                % (len(all_mism), all_mism[0]), all_mism)
        out = torch.from_numpy(logits)
        return out[0] if single else out

    def extra_repr(self) -> str:
        e = self.build.enc
        return "graph=%s, check=%s, entries=%d, captures=%d, input words=%d" % (
            self.graph.name, self.check, len(e.cmds), e.n_results, len(self.patch_lines))

    def summary(self) -> dict:
        e, p = self.build.enc, self.build.program
        return dict(graph=self.graph.name, check=self.check, mode=self.mode, modes=self.build.stats.get("modes"),
                    entries=len(e.cmds), captures=e.n_results, capture_kinds=e.counts(),
                    input_words=len(self.patch_lines), peeks_to_reads=e.converted, checks=e.accounting(),
                    commands=len(self.build.commands), macs=p.macs,
                    compile_seconds=round(self.compile_seconds, 3))


def compile(model: nn.Module, input_shape, device=None, check: str = "final", mode: str = "auto",
            **kw) -> CompiledModel:
    """Compile `model` (a model frontend.from_torch can lower; others raise its
    NotImplementedError) for inputs of `input_shape` ([C, H, W]). device: a transport, a path
    ('/dev/welsi0' or a libwelsidev.so), or None for welsi.open() at the first forward.
    check: 'final' (final raw sums + every code write-back), 'layer' (also every code word each
    layer writes, read back from xmem), 'none' (only the captures the output needs)."""
    return CompiledModel(model, input_shape, device=device, check=check, mode=mode, **kw)
