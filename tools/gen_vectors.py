#!/usr/bin/env python3
"""Write the course testbench vectors for the squeezed layer (3x3, 4x4 output), plain or channel tiled.

    gen_vectors.py --random [--seed N] [--signed-act] --out hardware/vectors
    gen_vectors.py --export hardware/model_export --out hardware/vectors
    gen_vectors.py --random --in-ch 16 --out-ch 16 --out hardware/vectors_c16
    gen_vectors.py --export hardware/model_export_c16 --in-ch 16 --out-ch 16 --out hardware/vectors_c16

--in-ch / --out-ch (multiples of 8, default 8) set the layer's channel counts. 8 in / 8 out
is the course layer (tb/core_tb.v, make core); anything wider is cut into 8-channel tiles
for tb/core_tiled_tb.v (make core-tiled): input tile i = input channels 8i..8i+7, output
tile o = output channels 8o..8o+7, one WS pass per (o, i, kij) on the unchanged core.

Every file starts with 3 single-word header tokens, which the testbenches skip with %s
(the third is "#random_seed_<N>#" or "#export:<dir>#"); data lines are binary, left-most
character = most significant bit, so a line reads lane 7 first.

8 in / 8 out (tb/core_tb.v):

    activation_tile0.txt             36 x 32b   padded pixel nij, lane r = input channel r
    weight_itile0_otile0_kij<k>.txt  8 x 32b    line t = output channel t, lane r = input channel r
                                                (ascending output channel: PR #1 kernel load order)
    out.txt                          16 x 128b  ReLU(sum), lane c = output channel c (16-bit)
    acc_address.txt                  144 x 11b  9 pmem addresses per output pixel
    psum_kij<k>.txt                  36 x 128b  expected raw OFIFO vectors of pass k (checked after OFIFO READ)
    writeback.txt                    16 lines   "<11b address> <128b value>" expected stage-7 write-back
                                                (ReLU result at 0x600 + onij)
    accsum.txt                       16 lines   "<11b address> <128b value>" expected stage-6 write-back
                                                (raw accumulated sum at 0x610 + onij, before ReLU)
    raw.txt                          16 x 128b  expected signed sum before ReLU

    pmem map (hardware/docs/interfaces.md 13.3): pass psums at kij*36 + nij, write-back at
    WB_BASE + onij.

Tiled (tb/core_tiled_tb.v), NI = in_ch/8 input tiles, NO = out_ch/8 output tiles:

    activation_tile<i>.txt                 36 x 32b   lane r = input channel 8i+r
    weight_itile<i>_otile<o>_kij<k>.txt    8 x 32b    line t = output channel 8o+t, lane r = input channel 8i+r
    psum_itile<i>_otile<o>_kij<k>.txt      36 x 128b  expected pass psums of that tile pair
                                                      (summed over input tile i only)
    acc_address_otile<o>.txt               16 x (NI*9) x 11b  per output pixel: i = 0..NI-1, then kij = 0..8
    out_otile<o>.txt, raw_otile<o>.txt     16 x 128b  ReLU(sum) / sum, lane c = output channel 8o+c
    writeback_otile<o>.txt                 16 lines   "<11b addr> <128b value>", ReLU at 0x600 + 16o + onij
    accsum_otile<o>.txt                    16 lines   "<11b addr> <128b value>", raw sum at 0x620 + 16o + onij

    xmem: activations at 36*i + nij, weights at 0x400..0x407 (rewritten each pass).
    pmem: pass psums at ((NI*o + i)*9 + kij)*36 + nij (no reuse), ReLU write-back at
    0x600 + 16o + onij, raw sum at 0x620 + 16o + onij. With these regions NI*NO <= 4 and
    NO <= 2, so 16 in / 16 out is the largest layer this map holds.

Numeric contract (software/qvgg/quant.py): weights signed -8..7, activations unsigned 0..15
(signed -8..7 for the first layer), zero points 0. Every pass psum, every running total in
the SFU's accumulation order and every final sum must fit psum_bw = 16 signed bits.

Needs numpy (only).
"""
import argparse
import json
import os
import sys

import numpy as np

TILE = 8                         # array rows / columns: channels per tile
IN_CH, OUT_CH, K, OUT_HW = 8, 8, 3, 4
PAD_HW = OUT_HW + K - 1          # 6
NIJ = PAD_HW * PAD_HW            # 36
ONIJ = OUT_HW * OUT_HW           # 16
KIJ = K * K                      # 9
PSUM_BW = 16
WB_BASE = 0x600                  # pmem map signed off 2026-11-23 (interfaces.md 13.3)
ACC_BASE = 0x610                 # stage 6 raw-sum region, same sign-off (interfaces.md 13.3)
# Stage 6 expected raw sums go to accsum.txt (format of writeback.txt; signed off 2026-11-24, PR #14).
# Tiled map (channel tiling alpha): ReLU at WB_BASE + 16o + onij, raw sum at TILED_ACC_BASE + 16o + onij.
TILED_ACC_BASE = 0x620


def twos(value, bits):
    value = int(value)
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    if not lo <= value <= hi:
        raise ValueError("%d does not fit %d signed bits" % (value, bits))
    return format(value & ((1 << bits) - 1), "0%db" % bits)


def unsigned(value, bits):
    value = int(value)
    if not 0 <= value < (1 << bits):
        raise ValueError("%d does not fit %d unsigned bits" % (value, bits))
    return format(value, "0%db" % bits)


def lanes(values, enc, bits):
    """values[0] is lane 0; the line is printed lane 7 first."""
    return "".join(enc(v, bits) for v in reversed(list(values)))


def conv_reference(x_pad, w):
    """psum_kij[k, oc, nij] (raw WS pass sums over all inputs) and out[oc, oy, ox] after ReLU."""
    out_ch, in_ch = w.shape[:2]
    psum_kij = np.zeros((KIJ, out_ch, NIJ), dtype=np.int64)
    xf = x_pad.reshape(in_ch, NIJ).astype(np.int64)
    for kh in range(K):
        for kw in range(K):
            kij = kh * K + kw
            psum_kij[kij] = w[:, :, kh, kw].astype(np.int64) @ xf
    full = np.zeros((out_ch, OUT_HW, OUT_HW), dtype=np.int64)
    for kh in range(K):
        for kw in range(K):
            p = psum_kij[kh * K + kw].reshape(out_ch, PAD_HW, PAD_HW)
            full += p[:, kh:kh + OUT_HW, kw:kw + OUT_HW]
    return psum_kij, np.maximum(full, 0), full


def acc_addresses():
    addrs = []
    for oy in range(OUT_HW):
        for ox in range(OUT_HW):
            for kh in range(K):
                for kw in range(K):
                    kij = kh * K + kw
                    addrs.append(kij * NIJ + (oy + kh) * PAD_HW + (ox + kw))
    return addrs


def write(path, headers, lines):
    assert len(headers) == 3 and all(" " not in h for h in headers)
    with open(path, "w", newline="\n") as f:
        for h in headers:
            f.write(h + "\n")
        for line in lines:
            f.write(line + "\n")


def random_layer(seed, signed_act, in_ch=IN_CH, out_ch=OUT_CH):
    rng = np.random.default_rng(seed)
    x = np.zeros((in_ch, PAD_HW, PAD_HW), dtype=np.int64)        # zero border = padding 1
    lo, hi = (-8, 8) if signed_act else (0, 16)
    x[:, 1:1 + OUT_HW, 1:1 + OUT_HW] = rng.integers(lo, hi, size=(in_ch, OUT_HW, OUT_HW))
    w = rng.integers(-8, 8, size=(out_ch, in_ch, K, K))
    return x, w


def export_layer(d, in_ch=IN_CH, out_ch=OUT_CH):
    """Load an export dir (software/qvgg/recover_psum.py) and cross-check it.

    Layouts (scales.json "layouts"): x_int_padded (in,6,6) [ic][y][x], w_int (out,in,3,3)
    [oc][ic][kh][kw], psum_kij (9,out,6,6) summed over all inputs, psum_int and
    psum_relu_int (out,4,4), x_int (in,4,4). Other files in the directory are ignored.
    """
    x = np.load(os.path.join(d, "x_int_padded.npy")).astype(np.int64)
    w = np.load(os.path.join(d, "w_int.npy")).astype(np.int64)
    if x.shape != (in_ch, PAD_HW, PAD_HW) or w.shape != (out_ch, in_ch, K, K):
        sys.exit("unexpected export shapes: x %s, w %s" % (x.shape, w.shape))
    if x.min() < 0 or x.max() > 15 or w.min() < -8 or w.max() > 7:
        sys.exit("export codes out of range: x [%d, %d], w [%d, %d]" % (x.min(), x.max(), w.min(), w.max()))
    psum_kij, out, full = conv_reference(x, w)
    for name, ref in (("psum_kij.npy", psum_kij.reshape(KIJ, out_ch, PAD_HW, PAD_HW)),
                      ("psum_int.npy", full),
                      ("psum_relu_int.npy", out),
                      ("x_int.npy", x[:, 1:1 + OUT_HW, 1:1 + OUT_HW])):
        p = os.path.join(d, name)
        if os.path.exists(p) and not np.array_equal(np.load(p).astype(np.int64), ref):
            sys.exit("export %s disagrees with x_int_padded and w_int" % name)
    scales = os.path.join(d, "scales.json")
    if os.path.exists(scales):
        print("scales.json:", json.load(open(scales)))
    return x, w


def write_course(out_dir, x, w, act_enc, tag):
    """8 in / 8 out: the course file set for tb/core_tb.v (byte for byte as before tiling)."""
    psum_kij, out, full = conv_reference(x, w)
    o = lambda n: os.path.join(out_dir, n)
    write(o("activation_tile0.txt"),
          ["#activation_tile0:36_padded_pixels,lane_r=in_ch_r#", "#lane7_first,32b_per_line#", tag],
          [lanes(x[:, nij // PAD_HW, nij % PAD_HW], act_enc, 4) for nij in range(NIJ)])
    for kh in range(K):
        for kw in range(K):
            kij = kh * K + kw
            write(o("weight_itile0_otile0_kij%d.txt" % kij),
                  ["#weight_kij%d:line_t=out_ch_t,lane_r=in_ch_r#" % kij, "#lane7_first,signed_4b#", tag],
                  [lanes(w[t, :, kh, kw], twos, 4) for t in range(OUT_CH)])
            write(o("psum_kij%d.txt" % kij),
                  ["#psum_kij%d:36_ofifo_vectors_of_pass_%d#" % (kij, kij), "#lane7_first,signed_16b#", tag],
                  [lanes(psum_kij[kij, :, nij], twos, PSUM_BW) for nij in range(NIJ)])
    out_lines = [lanes(out[:, o_ // OUT_HW, o_ % OUT_HW], twos, PSUM_BW) for o_ in range(ONIJ)]
    raw_lines = [lanes(full[:, o_ // OUT_HW, o_ % OUT_HW], twos, PSUM_BW) for o_ in range(ONIJ)]
    write(o("out.txt"), ["#out:16_output_pixels,lane_c=out_ch_c#", "#lane7_first,16b_after_relu#", tag], out_lines)
    write(o("raw.txt"), ["#raw:16_output_pixels,lane_c=out_ch_c#", "#lane7_first,16b_before_relu#", tag], raw_lines)
    write(o("acc_address.txt"),
          ["#acc_address:16_outputs_x_9_kij#", "#addr=kij*36+(oy+kh)*6+(ox+kw)#", tag],
          [unsigned(a, 11) for a in acc_addresses()])
    write(o("writeback.txt"),
          ["#writeback:16_lines_addr_value#", "#addr=0x600+onij,value=out.txt_line#", tag],
          ["%s %s" % (unsigned(WB_BASE + i, 11), out_lines[i]) for i in range(ONIJ)])
    write(o("accsum.txt"),
          ["#accsum:16_lines_addr_value#", "#addr=0x610+onij,value=raw_sum_before_relu#", tag],
          ["%s %s" % (unsigned(ACC_BASE + i, 11),
                      lanes(full[:, i // OUT_HW, i % OUT_HW], twos, PSUM_BW)) for i in range(ONIJ)])


def tiled_reference(x, w):
    """Per tile pair pass psums tp[o][i][kij, c, nij], the pmem address lists per output tile,
    and the running SFU totals in that order (for the psum_bw check)."""
    ni, no = x.shape[0] // TILE, w.shape[0] // TILE
    xf = x.reshape(ni * TILE, NIJ)
    tp = np.zeros((no, ni, KIJ, TILE, NIJ), dtype=np.int64)
    for o_ in range(no):
        for i in range(ni):
            for kh in range(K):
                for kw in range(K):
                    wt = w[TILE * o_:TILE * (o_ + 1), TILE * i:TILE * (i + 1), kh, kw]
                    tp[o_, i, kh * K + kw] = wt @ xf[TILE * i:TILE * (i + 1)]
    addrs = []                     # addrs[o][onij] = list of NI*9 pmem addresses
    for o_ in range(no):
        per_out = []
        for oy in range(OUT_HW):
            for ox in range(OUT_HW):
                a = []
                for i in range(ni):
                    for kh in range(K):
                        for kw in range(K):
                            kij = kh * K + kw
                            a.append(((ni * o_ + i) * KIJ + kij) * NIJ + (oy + kh) * PAD_HW + (ox + kw))
                per_out.append(a)
        addrs.append(per_out)
    flat = tp.reshape(-1, TILE, NIJ)               # pmem order: ((NI*o + i)*9 + kij)
    pmem = flat.transpose(0, 2, 1).reshape(-1, TILE)
    sums, running_peak = [], 0
    for o_ in range(no):
        s = np.zeros((ONIJ, TILE), dtype=np.int64)
        for onij in range(ONIJ):
            run = np.cumsum(pmem[addrs[o_][onij]], axis=0)
            running_peak = max(running_peak, int(np.abs(run).max()))
            s[onij] = run[-1]
        sums.append(s)
    return tp, addrs, sums, running_peak


def write_tiled(out_dir, x, w, act_enc, tag):
    """Channel-tiled file set for tb/core_tiled_tb.v. Returns the peak |value| it encoded."""
    ni, no = x.shape[0] // TILE, w.shape[0] // TILE
    if ni * no * KIJ * NIJ > WB_BASE or no * ONIJ > TILED_ACC_BASE - WB_BASE:
        sys.exit("%d x %d tiles do not fit the pmem map (passes below 0x600, NO <= 2)" % (ni, no))
    tp, addrs, sums, running_peak = tiled_reference(x, w)
    _, _, full = conv_reference(x, w)
    for o_ in range(no):           # the tiled totals are the full convolution
        assert np.array_equal(sums[o_], full[TILE * o_:TILE * (o_ + 1)].reshape(TILE, ONIJ).T)
    peak = max(int(np.abs(tp).max()), running_peak)
    if peak >= (1 << (PSUM_BW - 1)):
        sys.exit("tiled psums exceed %d bits: %d" % (PSUM_BW, peak))

    o = lambda n: os.path.join(out_dir, n)
    for i in range(ni):
        write(o("activation_tile%d.txt" % i),
              ["#activation_tile%d:36_padded_pixels,lane_r=in_ch_%d+r#" % (i, TILE * i),
               "#lane7_first,32b_per_line#", tag],
              [lanes(x[TILE * i:TILE * (i + 1), nij // PAD_HW, nij % PAD_HW], act_enc, 4) for nij in range(NIJ)])
    for o_ in range(no):
        for i in range(ni):
            for kh in range(K):
                for kw in range(K):
                    kij = kh * K + kw
                    write(o("weight_itile%d_otile%d_kij%d.txt" % (i, o_, kij)),
                          ["#weight_itile%d_otile%d_kij%d:line_t=out_ch_%d+t,lane_r=in_ch_%d+r#"
                           % (i, o_, kij, TILE * o_, TILE * i), "#lane7_first,signed_4b#", tag],
                          [lanes(w[TILE * o_ + t, TILE * i:TILE * (i + 1), kh, kw], twos, 4) for t in range(TILE)])
                    base = ((ni * o_ + i) * KIJ + kij) * NIJ
                    write(o("psum_itile%d_otile%d_kij%d.txt" % (i, o_, kij)),
                          ["#psum_itile%d_otile%d_kij%d:36_ofifo_vectors,pmem_0x%03x+nij#" % (i, o_, kij, base),
                           "#lane7_first,signed_16b,sum_over_in_tile_only#", tag],
                          [lanes(tp[o_, i, kij, :, nij], twos, PSUM_BW) for nij in range(NIJ)])
        raw = sums[o_]
        out = np.maximum(raw, 0)
        out_lines = [lanes(out[n], twos, PSUM_BW) for n in range(ONIJ)]
        raw_lines = [lanes(raw[n], twos, PSUM_BW) for n in range(ONIJ)]
        write(o("out_otile%d.txt" % o_),
              ["#out_otile%d:16_output_pixels,lane_c=out_ch_%d+c#" % (o_, TILE * o_), "#lane7_first,16b_after_relu#", tag],
              out_lines)
        write(o("raw_otile%d.txt" % o_),
              ["#raw_otile%d:16_output_pixels,lane_c=out_ch_%d+c#" % (o_, TILE * o_), "#lane7_first,16b_before_relu#", tag],
              raw_lines)
        write(o("acc_address_otile%d.txt" % o_),
              ["#acc_address_otile%d:16_outputs_x_%d_itiles_x_9_kij#" % (o_, ni),
               "#addr=((%d*o+i)*9+kij)*36+(oy+kh)*6+(ox+kw)#" % ni, tag],
              [unsigned(a, 11) for per in addrs[o_] for a in per])
        write(o("writeback_otile%d.txt" % o_),
              ["#writeback_otile%d:16_lines_addr_value#" % o_,
               "#addr=0x600+16*%d+onij,value=out_otile%d.txt_line#" % (o_, o_), tag],
              ["%s %s" % (unsigned(WB_BASE + ONIJ * o_ + n, 11), out_lines[n]) for n in range(ONIJ)])
        write(o("accsum_otile%d.txt" % o_),
              ["#accsum_otile%d:16_lines_addr_value#" % o_,
               "#addr=0x620+16*%d+onij,value=raw_sum_before_relu#" % o_, tag],
              ["%s %s" % (unsigned(TILED_ACC_BASE + ONIJ * o_ + n, 11), raw_lines[n]) for n in range(ONIJ)])
    return int(np.abs(tp).max()), running_peak


def channels(s):
    v = int(s)
    if v <= 0 or v % TILE:
        raise argparse.ArgumentTypeError("channel count must be a positive multiple of %d" % TILE)
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--random", action="store_true", help="seeded random layer (default)")
    src.add_argument("--export", metavar="DIR", help="hardware/model_export/ from software/qvgg/recover_psum.py")
    ap.add_argument("--seed", type=int, default=284)
    ap.add_argument("--signed-act", action="store_true",
                    help="signed -8..7 activations (first layer). core_tb.v drives act_signed = 0, "
                         "so these vectors are for core_prog_tb, not make core")
    ap.add_argument("--in-ch", type=channels, default=IN_CH, help="input channels, multiple of 8 (default 8)")
    ap.add_argument("--out-ch", type=channels, default=OUT_CH, help="output channels, multiple of 8 (default 8)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.export:
        x, w = export_layer(args.export, args.in_ch, args.out_ch)
        source = "export:" + os.path.basename(os.path.normpath(args.export))
    else:
        x, w = random_layer(args.seed, args.signed_act, args.in_ch, args.out_ch)
        source = "random_seed_%d%s" % (args.seed, "_signed_act" if args.signed_act else "")

    psum_kij, out, full = conv_reference(x, w)
    os.makedirs(args.out, exist_ok=True)
    act_enc = twos if args.signed_act else unsigned
    tag = "#" + source + "#"

    if (args.in_ch, args.out_ch) == (IN_CH, OUT_CH):
        peak = int(np.abs(psum_kij).max()), int(np.abs(full).max())
        if max(peak) >= (1 << (PSUM_BW - 1)):
            sys.exit("psums exceed %d bits: %s" % (PSUM_BW, peak))
        write_course(args.out, x, w, act_enc, tag)
        print("wrote %s (%s): max |pass psum| %d, max |sum| %d" % (args.out, source, peak[0], peak[1]))
    else:
        pass_peak, run_peak = write_tiled(args.out, x, w, act_enc, tag)
        print("wrote %s (%s, %d in / %d out = %d x %d tiles): max |pass psum| %d, max |running sum| %d, max |sum| %d"
              % (args.out, source, args.in_ch, args.out_ch, args.in_ch // TILE, args.out_ch // TILE,
                 pass_peak, run_peak, int(np.abs(full).max())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
