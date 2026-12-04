#!/usr/bin/env python3
"""Turn a static single-core program into a two-core program for tb/multicore_tb.v.

    multicore_dup.py <single-core dir> <out dir> [--out-sel 0|1] [--ncore 2]

Both cores get the same control word every cycle (bus_sel = 0: every core sees the external
bus word, and each writes it to its own xmem when its own word says so), so both compute the
same results; the check lines compare core <out-sel>'s sfp_out. multicore_tb accepts only the
RESET and CHECK_SFP flags, so the other checks (CHECK_PMEM, CHECK_XMEM, CHECK_MODE_ERR) and
their expected values are dropped, and programs with CHECK_XSRC are refused. Both cores write
the same psum addresses (each to its own pmem), so play it with
-Pmulticore_tb.STRICT_DISJOINT=0. Used for the weight re-arm check of the two-core top.
"""
import argparse
import os
import sys

ORDER = (1, 5, 6, 4)          # flag bits that consume an expect.txt value, in the player's order


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--out-sel", type=int, default=0)
    ap.add_argument("--ncore", type=int, default=2)
    a = ap.parse_args()
    lines = [l.split() for l in open(os.path.join(a.src, "program.txt"))
             if l.strip() and not l.startswith("#")]
    exp = [l.strip() for l in open(os.path.join(a.src, "expect.txt")) if l.strip()]
    out, keep, k = [], [], 0
    for f, inst, d in lines:
        f = int(f, 16)
        if f & (1 << 7):
            sys.exit("CHECK_XSRC is not supported by multicore_tb")
        for bit in ORDER:
            if f & (1 << bit):
                if bit == 1:
                    keep.append(exp[k])
                k += 1
        out.append("%02x %x %x %s %s" % (f & 3, 0, a.out_sel, " ".join([inst] * a.ncore), d))
    if k != len(exp):
        sys.exit("expect.txt has %d values, the program consumes %d" % (len(exp), k))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "program.txt"), "w") as fh:
        fh.write("# %s on %d cores (tools/multicore_dup.py), sfp_out of core %d checked\n"
                 % (a.src, a.ncore, a.out_sel))
        fh.write("\n".join(out) + "\n")
    with open(os.path.join(a.out, "expect.txt"), "w") as fh:
        fh.write("\n".join(keep) + "\n")
    print("%d lines, %d sfp_out checks -> %s" % (len(out), len(keep), a.out))


if __name__ == "__main__":
    sys.exit(main())
