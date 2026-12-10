#!/usr/bin/env python3
"""Refresh the standalone ECE 284 hardware demos from the working tree."""

import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
HW = ROOT / "hardware"
TEAM = ROOT
ALPHAS = TEAM / "Part3_Alphas"
VANILLA = TEAM / "Part1_Vanilla" / "hardware"
VIDEO = TEAM / "Part2_Diff_Processing"


def replace(source, old, new):
    if old not in source:
        raise ValueError(f"Canonical testbench changed near {old!r}")
    return source.replace(old, new)


def replace_section(source, start, end, replacement):
    left = source.index(start)
    right = source.index(end, left)
    return source[:left] + replacement + source[right:]


def vanilla_tb():
    source = (HW / "tb/core_tb.v").read_text()
    for old, new in (
        ("activation_tile0.txt", "activation.txt"),
        ("weight_itile0_otile0_kij", "weight_kij"),
        ("out.txt", "psum.txt"),
    ):
        source = replace(source, old, new)

    # Preserve the course timing and derive the reference from this run's inputs.
    source = replace_section(source, "// SFU write-back addresses", "task fatal;", """\
integer rd_cnt, wr_cnt, since_rd, steps, n_bad;
integer pass_checks, wb_checks, as_checks, n_bad6;
reg [psum_bw*col-1:0] expect_vec, got_vec, expect_raw;
reg [10:0] wb_addr, as_addr;
reg [bw*row-1:0] activation_words [0:len_nij-1];
reg [bw*row-1:0] weight_words [0:col-1];
reg [psum_bw*col-1:0] pass_gold [0:len_kij*len_nij-1];

function [10:0] pass_address;
  input integer pixel;
  input integer tap;
  begin
    pass_address = tap*len_nij + (pixel/4 + tap/3)*6 + pixel%4 + tap%3;
  end
endfunction

function [psum_bw*col-1:0] dot_product;
  input [bw*row-1:0] x;
  integer oc, ic, total;
  reg signed [bw:0] activation;
  reg signed [bw-1:0] weight;
  begin
    for (oc=0; oc<col; oc=oc+1) begin
      total = 0;
      for (ic=0; ic<row; ic=ic+1) begin
        activation = {1'b0, x[ic*bw +: bw]};
        weight = weight_words[oc][ic*bw +: bw];
        total = total + activation * weight;
      end
      dot_product[oc*psum_bw +: psum_bw] = total;
    end
  end
endfunction

function [psum_bw*col-1:0] raw_sum;
  input integer pixel;
  integer oc, tap;
  reg signed [psum_bw-1:0] total;
  begin
    for (oc=0; oc<col; oc=oc+1) begin
      total = 0;
      for (tap=0; tap<len_kij; tap=tap+1)
        total = total + pass_gold[pass_address(pixel, tap)][oc*psum_bw +: psum_bw];
      raw_sum[oc*psum_bw +: psum_bw] = total;
    end
  end
endfunction

""")
    for var, data, description in (
        ("x", "activation_words", "activation.txt"),
        ("w", "weight_words", "weight_kij file"),
    ):
        anchor = f'{var}_scan_file = $fscanf({var}_file,"%32b", D_xmem);'
        source = replace(source, anchor, f"""{anchor}
    if ({var}_scan_file != 1 || (^D_xmem === 1'bx)) fatal("invalid {description}");
    {data}[t] = D_xmem;
    """)
    source = replace_section(source, "    // Part C check:", "    n_bad = 0;", "")
    source = replace(source, 'p_scan_file = $fscanf(p_file,"%128b", expect_vec);',
                     "expect_vec = dot_product(activation_words[t]);\n"
                     "      pass_gold[kij*len_nij + t] = expect_vec;")
    source = replace(source, "p_scan_file != 1 || ", "")
    source = replace(source, "    $fclose(p_file);\n", "")
    source = replace(source, "psum check: %0d vectors matched", "psum Data matched: %0d vectors")

    source = replace_section(source, '  raw_file = $fopen', '  $display("############ Verification', "")
    source = replace(source, 'acc_scan_file = $fscanf(acc_file,"%11b", A_pmem);',
                     "A_pmem = pass_address(i%len_onij, j);")
    source = replace(source, "if (sfp_out == answer)", "if (out_scan_file == 1 && sfp_out === answer)")
    source = replace_section(source, "  // Part C: the template's", "    // ---- stage 6:", """\
  $fclose(out_file);

  // Check the raw sum and ReLU after each has been written back to SRAM.
  out_file = $fopen("psum.txt", "r");
  if (out_file == 0) fatal("cannot reopen psum.txt");
  repeat (3) out_scan_file = $fscanf(out_file,"%s", answer);

  n_bad6 = 0;
  n_bad = 0;
  for (i=0; i<len_onij; i=i+1) begin
    as_addr = 11'h610 + i;
    wb_addr = 11'h600 + i;
    expect_raw = raw_sum(i);
    out_scan_file = $fscanf(out_file,"%128b", expect_vec);
    if (out_scan_file != 1 || (^expect_vec === 1'bx)) fatal("invalid psum.txt");

""")
    for handle in ("acc", "as", "wb", "raw"):
        source = replace(source, f"  $fclose({handle}_file);\n", "")
    source = replace(source, "matched\", len_onij);", "Data matched\", len_onij);")
    return replace(source, '$display("TB_FAIL core_tb");', '$fatal(1, "TB_FAIL core_tb");')


def player(psum, *, parallel=False, ncore=False):
    top = "ncore_prog_tb" if ncore else "core_prog_tb"
    source = (HW / "tb" / f"{top}.v").read_text()
    source = replace(source, "parameter psum_bw = `PSUM_BW;", f"parameter psum_bw = {psum};")
    source = replace(source, 'if (!$test$plusargs("NO_VCD"))', 'if ($test$plusargs("VCD"))')
    source = replace(source, 'if ($test$plusargs("static")) static_mode = 1;', 'static_mode = 1;')
    source = replace(source, 'if ($test$plusargs("static") || $test$plusargs("phys")) phys_mode = 1;',
                     'phys_mode = 1;')
    source = replace(source, f'$display("TB_FAIL {top}");', f'$fatal(1, "TB_FAIL {top}");')
    source = replace(source, f"$dumpvars(0, {top});", "$dumpvars(0);")
    if not parallel:
        return replace(source, f"module {top};", "module core_tb;")
    source = replace(source, f"module {top};", """\
module video_player #(parameter CONVENTIONAL = 0)
  (output reg finished = 0, output integer measured_cycles);""")
    for name in ("program", "expect"):
        source = replace(source, f'"{name}.txt", "r"',
                         f'CONVENTIONAL ? "conventional/{name}.txt" : "differential/{name}.txt", "r"')
    source = replace(source, '  $finish;\nend\n\nendmodule',
                     '  measured_cycles = cycle;\n  finished = 1;\nend\n\nendmodule')
    return source + """
module core_tb;
  wire diff_done, conv_done;
  wire [31:0] diff_cycles, conv_cycles;
  video_player diff(diff_done, diff_cycles);
  video_player #(1) conv(conv_done, conv_cycles);
  initial begin
    wait (diff_done && conv_done);
    $display("Differential: %0d array passes, %0d cycles", 16*9*5, diff_cycles);
    $display("Conventional: %0d array passes, %0d cycles", 16*9*8, conv_cycles);
    $display("TB_PASS core_tb: Y0-Y3 matched for both video schedules");
    $finish;
  end
endmodule
"""


def install_rtl(dest, bench, extras=()):
    verilog = dest / "verilog"
    sim = dest / "sim"
    verilog.mkdir(parents=True, exist_ok=True)
    sim.mkdir(exist_ok=True)
    rtl = sorted(p for p in (HW / "rtl").rglob("*.v") if p.parent.name != "system")
    for path in [*rtl, HW / "rtl/core_defs.vh", HW / "tb/stub_banner.vh", *extras]:
        shutil.copyfile(path, verilog / path.name)
    (verilog / "core_tb.v").write_text(bench)
    entries = [f"../verilog/{path.name}" for path in (*rtl, *extras) if path.suffix == ".v"]
    (sim / "filelist").write_text("\n".join(["+incdir+../verilog", *entries, "../verilog/core_tb.v", ""]))
    return sim


def assemble(cmd, out, bits):
    subprocess.run([sys.executable, str(ROOT / "tools/assemble_prog.py"), str(cmd),
                    "--out", str(out), "--psum-bw", str(bits), "--static"], check=True)


def vanilla_vectors(src, dst):
    mapping = {"activation_tile0.txt": "activation.txt", "out.txt": "psum.txt"}
    mapping.update({f"weight_itile0_otile0_kij{k}.txt": f"weight_kij{k}.txt" for k in range(9)})
    for original, submitted in mapping.items():
        shutil.copyfile(src / original, dst / submitted)


def package_video():
    sim = install_rtl(VIDEO, player(24, parallel=True))
    for k in range(4):
        shutil.copyfile(HW / "video" / f"X{k}.txt", sim / f"X{k}.txt")
    for k in range(9):
        shutil.copyfile(HW / "vectors" / f"weight_itile0_otile0_kij{k}.txt", sim / f"weight_kij{k}.txt")
    shutil.copyfile(HW / "model_export/w_int.npy", sim / "w_int.npy")
    gen = sim / "gen"
    for data in sorted((HW / "video/gen").iterdir()):
        gen.mkdir(exist_ok=True)
        shutil.copyfile(data, gen / data.name)
    for name in ("gen_video.py", "assemble_prog.py", "static_sched.py"):
        source = (ROOT / "tools" / name).read_text()
        if name == "assemble_prog.py":
            source = replace(source, 'os.path.join(ROOT, "hardware", "rtl", "core_defs.vh")',
                             'os.path.join(ROOT, "verilog", "core_defs.vh")')
        (sim / name).write_text(source)
    for name, subdir in (("video_diff", "differential"), ("video_conventional", "conventional")):
        cmd = sim / f"{name}.cmd"
        shutil.copyfile(HW / "regress" / cmd.name, cmd)
        assemble(cmd, sim / subdir, 24)


def package_spill(sim):
    # A deterministic two-layer graph with a reduced activation region forces
    # the producer and consumer to use the compiler's host-spill path.
    import numpy as np
    from compiler import backend, reference
    from compiler.ir import Conv, Graph, HwConfig, Requant, Tensor

    rng = np.random.default_rng(21)
    inp = Tensor("input", (8, 12, 12))
    mid = Tensor("mid", (16, 12, 12))
    out = Tensor("out", (8, 12, 12))
    weights = rng.integers(-8, 8, (16, 8, 3, 3), dtype=np.int64)
    requant = Requant(np.full(16, 16), np.zeros(16, dtype=np.int64), np.full(2, 9))
    producer = Conv("producer", inp.name, mid.name, weights, padding=1, requant=requant)
    consumer = Conv("consumer", mid.name, out.name, rng.integers(-8, 8, (8, 16, 1, 1), dtype=np.int64))
    graph = Graph("host_spill", inp, [producer, consumer], {t.name: t for t in (inp, mid, out)})
    x = rng.integers(0, 16, inp.shape, dtype=np.int64)
    program = backend.compile_graph(graph, x, reference.run(graph, x, psum_bw=24),
                                    HwConfig(xmem_act_words=128), mode="ws")
    first, second = program.stats["layers"]
    if not (first["spill_out"] and second["spill_in"]):
        raise RuntimeError("The host-spill example must spill the intermediate map")
    with TemporaryDirectory() as scratch:
        cmd = Path(scratch) / "host_spill.cmd"
        backend.write_cmd(program, str(cmd))
        assemble(cmd, sim, 24)


def package_alphas():
    # A fixed example runs immediately in each simulator. The alpha READMEs
    # link to the canonical commands for model compilation and larger runs.
    for number, cmd, bits in (
        (1, HW / "regress/ws_os_ws_export.cmd", 16),
        (3, HW / "compiled/examples/pool_fuse_conv_pool.cmd", 24),
        (4, HW / "compiled/examples/auto_linear_final.cmd", 24),
    ):
        sim = install_rtl(ALPHAS / f"alpha{number}/hardware", player(bits))
        assemble(cmd, sim, bits)

    tiled = (HW / "tb/core_tiled_tb.v").read_text()
    tiled = replace(tiled, "module core_tiled_tb;", "module core_tb;")
    tiled = replace(tiled, "$dumpvars(0,core_tiled_tb);", "$dumpvars(0,core_tb);")
    tiled = replace(tiled, '!$test$plusargs("novcd")', '$test$plusargs("VCD")')
    tiled = replace(tiled, '$display("TB_FAIL core_tiled_tb");', '$fatal(1, "TB_FAIL core_tiled_tb");')
    sim = install_rtl(ALPHAS / "alpha2/hardware", tiled)
    for vector in sorted((HW / "vectors_c16").glob("*.txt")):
        shutil.copyfile(vector, sim / vector.name)

    sim = install_rtl(ALPHAS / "alpha6/hardware", player(16, ncore=True), [HW / "rtl/system/ncore_top.v"])
    sys.path.insert(0, str(ROOT / "software"))
    from compiler.multicore import merge

    package_spill(install_rtl(ALPHAS / "alpha5/hardware", player(24)))
    with TemporaryDirectory() as scratch:
        single = Path(scratch)
        assemble(HW / "compiled/examples/m1_ws.cmd", single, 16)
        merge([single, single], sim)

    pcie = ALPHAS / "alpha7/hardware"
    smoke = (ALPHAS / "alpha7/device_smoke.v").read_text()
    install_rtl(pcie, smoke, sorted((ROOT / "pcie/rtl").glob("*.v*")))


def main():
    vanilla_vectors(HW / "vectors", install_rtl(VANILLA, vanilla_tb()))
    package_video()
    package_alphas()


if __name__ == "__main__":
    main()
