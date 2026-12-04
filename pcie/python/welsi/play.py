"""python -m welsi.play DIR: replay a program.txt / expect.txt directory on a WELSI device and
check every capture (the Python twin of pcie/sim's welsi-play).

    python -m welsi.play hardware/build/compiled/lenet16_img0 [--device /dev/welsi0|sim|LIB.so]
                         [--dump-bin prog.bin] [--dump-res res.bin] [--max-report N] [-q]

The program must be static (assemble_prog.py --static). It is encoded per device.md 4 and 5
(welsi.progbin), run as one WELSI_IOC_RUN / one job, and every expect.txt check is compared with
the capture that verifies it; CHECK_XSRC captures are compared with the later read-back of the
same address when the program has one. The memory checks are accounted for (exact, moved later /
earlier, at the source, unverifiable) and every unverifiable one is printed by name, also with -q.
Exit status: 0 pass, 1 mismatch or device error, 2 program refused.
"""
from __future__ import annotations

import argparse
import sys
import time

from . import hw
from .asm import F_CHECK_MODE_ERR, read_program
from .progbin import EncodeError, encode
from .transport import DeviceError, open as open_device


UNVERIFIABLE_WHY = {"ofifo": "a psum store from the OFIFO (no capture of pmem_d), no idle safe pmem cycle "
                             "while the word is unchanged",
                    "unwritten": "the program never writes this word"}


def play(directory, device=None, dump_bin=None, dump_res=None, max_report=5, quiet=False, out=print) -> int:
    t0 = time.perf_counter()
    try:
        prog = read_program(directory)
        dev = device if device is not None and not isinstance(device, str) else open_device(device)
        info = dev.info()
        bw = info.get("psum_bw") or 24
        enc = encode(prog, psum_bw=bw)
    except EncodeError as e:
        out("REFUSED %s: %s" % (directory, e))
        return 2
    if dump_bin:
        with open(dump_bin, "wb") as f:
            f.write(enc.cmds.tobytes())
    t_enc = time.perf_counter() - t0
    try:
        res, st = dev.run(enc.cmds)
    except DeviceError as e:
        out("FAIL welsi.play %s: %s" % (prog.name, e))
        return 1
    if dump_res:
        with open(dump_res, "wb") as f:
            f.write(res.tobytes())
    rep = enc.verify(res)
    errors = []
    expect_err1 = any(f == F_CHECK_MODE_ERR and e & 1 for f, e in zip(enc.chk_flag.tolist(), enc.chk_expect))
    if st.err & hw.ERR_MODE and not expect_err1:
        errors.append("mode_err rose during the run, but the program expects no mode error")
    if st.cmd_done != len(enc.cmds) or st.cycles != len(enc.cmds):
        errors.append("cmd_done %d, cycles %d, entries %d" % (st.cmd_done, st.cycles, len(enc.cmds)))
    for m in rep["mismatches"][:max_report]:
        out("MISMATCH %s at entry %d (result %d, check on line %d, %s)\n  expected %s\n  actual   %s"
            % (m["kind"], m["line"], m["index"], m["check_line"], m["how"], m["expected"], m["got"]))
    ok = not rep["mismatches"] and not errors
    for e in errors:
        out("ERROR " + e)
    bad = enc.unverifiable()
    if not quiet or not ok or bad:
        a = rep["accounting"]
        out("memory checks: " + ", ".join("%s %d (%s)" % (p, sum(a[p].values()), ", ".join("%s %d" % hv for hv in a[p].items()))
                                          for p in ("xmem", "pmem")))
        for u in bad:
            out("UNVERIFIABLE %s at entry %d %s[0x%03x]: %s" % (u["check"], u["line"], u["check"][6:].lower(), u["addr"],
                                                               UNVERIFIABLE_WHY[u["why"]]))
    if not quiet or not ok:
        kinds = ", ".join("%s %d" % (k, v) for k, v in rep["per_kind"].items() if v)
        out("entries %d  captures %d (%s)  reads into idle cycles %d/%d  checked %d  unverified XD %d  "
            "unverifiable %d  mismatches %d"
            % (len(enc.cmds), enc.n_results, kinds or "none", enc.converted["xmem"], enc.converted["pmem"],
               rep["checked"], rep["unverified"], rep["unverifiable"], len(rep["mismatches"])))
        out("cycles %d (core_prog_tb: %d)  err %s  device %.3f s (%.0f core cycles/s)  encode %.3f s  [%s]"
            % (st.cycles, st.cycles + 2, hw.err_names(st.err), st.wall, st.cycles / st.wall if st.wall else 0,
               t_enc, info.get("transport")))
    out("%s welsi.play %s cycles %d" % ("PASS" if ok else "FAIL", prog.name, st.cycles))
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m welsi.play", description=__doc__.splitlines()[0])
    ap.add_argument("dir", help="directory with program.txt and expect.txt")
    ap.add_argument("--device", default=None, help="/dev/welsi0, sim, or a libwelsidev.so (default: welsi.open())")
    ap.add_argument("--dump-bin", help="write the command entries (struct welsi_cmd[]) here")
    ap.add_argument("--dump-res", help="write the result entries (struct welsi_res[]) here")
    ap.add_argument("--max-report", type=int, default=5)
    ap.add_argument("-q", "--quiet", action="store_true")
    a = ap.parse_args(argv)
    return play(a.dir, a.device, a.dump_bin, a.dump_res, a.max_report, a.quiet)


if __name__ == "__main__":
    sys.exit(main())
