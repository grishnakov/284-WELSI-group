// core_defs.vh : shared control-word definitions for the WELSI core.
//
// The per-cycle control word `inst` IS the core's instruction set. Bits [33:0]
// are fixed by the course testbench template (core_tb.v) and must never move.
// Bits [INST_EXT_BW-1:34] are our extension. A testbench that drives only the
// 34-bit template word gets all extension bits as 0, which is plain
// weight-stationary behaviour, so the template flow needs no adapter.
//
// Change protocol: edit this file and docs/interfaces.md in the same commit and
// tell the other three part owners. Never renumber an existing bit.

`ifndef CORE_DEFS_VH
`define CORE_DEFS_VH

// ---------------------------------------------------------------- template word
`define INST_BW            34      // width driven by the course core_tb.v
`define INST_LOAD          0       // kernel loading into PE weight registers (WS)
`define INST_EXECUTE       1       // MAC execute
`define INST_L0_WR         2       // xmem Q -> L0
`define INST_L0_RD         3       // L0 -> array west edge
`define INST_IFIFO_RD      4       // IFIFO -> array north edge (OS only)
`define INST_IFIFO_WR      5       // xmem Q -> IFIFO (OS only)
`define INST_OFIFO_RD      6       // OFIFO -> pmem D
`define INST_A_XMEM        17:7    // activation/weight SRAM address
`define INST_WEN_XMEM      18      // active low write enable
`define INST_CEN_XMEM      19      // active low chip enable
`define INST_A_PMEM        30:20   // psum SRAM address
`define INST_WEN_PMEM      31
`define INST_CEN_PMEM      32
`define INST_ACC           33      // SFU accumulate

// --------------------------------------------------------------- extension word
`define INST_MODE          34      // 0 = weight stationary, 1 = output stationary
`define INST_OS_DRAIN      35      // OS: shift PE accumulators south into OFIFO
`define INST_ACT_SIGNED    36      // 0 = unsigned codes; 1 = signed codes (VGG first layer, video deltas)
`define INST_SFU_OP        39:37   // SFU operation, see SFU_OP_* below
`define INST_X_SRC         40      // xmem D source: 0 = D_xmem bus, 1 = SFU code_out
`define INST_SFU_PARAM_WR  41      // shift D_xmem into the SFU per-channel constants
`define INST_L0_TR         42      // L0 transposed write: one xmem word -> one row
`define INST_EXT_BW        43      // full control word width

// ------------------------------------------------------------------- SFU opcodes
`define SFU_OP_ACC_RELU    3'd0    // template: accumulate while acc, then ReLU
`define SFU_OP_ACC_RAW     3'd1    // accumulate, no ReLU (classifier logits, debug)
`define SFU_OP_REQUANT     3'd2    // accumulate, then code = clamp(round(M*acc+B >> S), 0, 15)
`define SFU_OP_MAXPOOL     3'd3    // lane-wise running max over xmem words while acc
`define SFU_OP_ACC_SHL4    3'd4    // Part 2 (proposed): accumulate p_q << 4, no ReLU; docs/interfaces.md 15
`define SFU_OP_REQUANT_MAXPOOL 3'd5 // per-read: fold the pixel sum into a running max; REQUANT of the max (interfaces.md 7)

// --------------------------------------------------------------------- dataflow
`define MODE_WS            1'b0
`define MODE_OS            1'b1

`endif
