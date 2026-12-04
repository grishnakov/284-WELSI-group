#!/usr/bin/env python3
"""mkprog.py OUTDIR : synthetic command streams for the driver / vfio-user smoke test.

Writes OUTDIR/<name>.bin (struct welsi_cmd[]) and OUTDIR/<name>.stub.res, the result
stream pcie/server/stub_dev.c produces for it (each capture: kind, tag, data = w0, d_xmem,
kind). The programs exercise the transport, not the core: with the real device model
only their counters (results, commands, errors) are meaningful, not their data.

  tiny      1 command, 1 capture (round-trip timing)
  short     100 commands, mixed captures
  long      40000 commands, > 2 driver chunks of 16384 entries, ~1.6 captures each
  dense     12000 commands with all 5 capture flags (60000 results: the driver must cut
            chunks at 8192 results, not at 16384 commands)
  bad       10 commands, a reserved bit in command 5 -> ERR_BAD_CMD after 5 commands
Also short.ovf3.stub.res: the first 3 results of short (--res-cap 3 -> ERR_RES_OVERFLOW).
"""
import os
import struct
import sys

INST_MASK = (1 << 43) - 1
RESET = 1 << 48
CAP = {  # flag, result kind, in device order
    "SFP": (1 << 49, 1),
    "XD": (1 << 50, 2),
    "XQ": (1 << 51, 3),
    "PQ": (1 << 52, 4),
    "STAT": (1 << 53, 5),
}
ORDER = ["SFP", "XD", "XQ", "PQ", "STAT"]


def cmd(w0, d, tag):
    return struct.pack("<QII", w0, d & 0xFFFFFFFF, tag & 0xFFFFFFFF)


def stub_results(prog):
    out = []
    for i in range(0, len(prog), 16):
        w0, d, tag = struct.unpack_from("<QII", prog, i)
        for name in ORDER:
            flag, kind = CAP[name]
            if w0 & flag:
                data = struct.pack("<QIB", w0, d, kind) + bytes(11)
                out.append(struct.pack("<B3xI", kind, tag) + data)
    return b"".join(out)


def lcg(seed):
    x = seed
    while True:
        x = (x * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        yield x >> 11


def program(n, seed, caps_of):
    r = lcg(seed)
    p = []
    for i in range(n):
        inst = next(r) & INST_MASK
        w0 = inst | (RESET if i < 2 else 0)
        for name in caps_of(i, next(r)):
            w0 |= CAP[name][0]
        p.append(cmd(w0, next(r), i))
    return b"".join(p)


def mixed(i, x):
    return [name for k, name in enumerate(ORDER) if (x >> (3 * k)) % 5 < [2, 1, 1, 1, 3][k]]


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    progs = {
        "tiny": program(1, 1, lambda i, x: ["SFP"]),
        "short": program(100, 2, mixed),
        "long": program(40000, 3, mixed),
        "dense": program(12000, 4, lambda i, x: ORDER),
    }
    bad = bytearray(program(10, 5, mixed))
    struct.pack_into("<Q", bad, 5 * 16, struct.unpack_from("<Q", bad, 5 * 16)[0] | (1 << 60))
    progs["bad"] = bytes(bad)
    for name, p in progs.items():
        with open(os.path.join(out, name + ".bin"), "wb") as f:
            f.write(p)
        res = stub_results(p if name != "bad" else p[: 5 * 16])
        with open(os.path.join(out, name + ".stub.res"), "wb") as f:
            f.write(res)
        print(f"{name}: {len(p) // 16} commands, {len(res) // 32} stub results")
    with open(os.path.join(out, "short.ovf3.stub.res"), "wb") as f:
        f.write(stub_results(progs["short"])[: 3 * 32])


if __name__ == "__main__":
    main()
