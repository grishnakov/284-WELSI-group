// stub_banner.vh : announces simulation stand-ins.                   OWNER: Part C
// The Makefile defines STUBS_LIST (e.g. "l0,ofifo,sfu") whenever STUBS selects any
// module from sim/stubs/. Testbenches print the banner at start and end, so no
// result is mistaken for a result against the real RTL.
//   usage:  `STUB_BANNER;
`ifndef STUB_BANNER_VH
`define STUB_BANNER_VH
`ifdef STUBS_LIST
`define STUB_BANNER $display("RESULT VALID AGAINST STUBS: %0s", `STUBS_LIST)
`else
`define STUB_BANNER
`endif
`endif
