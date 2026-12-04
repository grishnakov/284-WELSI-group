# Course unit-testbench data

Run directory for `make course-units`, which runs the two unmodified course testbenches:

| Testbench | Top module | Reads | Copied from (ECE 284 course repo, homework) |
|---|---|---|---|
| `tb/unit/l0_tb.v` | `l0_tb` | `b_data.txt` (decimal weights) | `hardware/wk6/hw1/b_data.txt` |
| `tb/unit/sram_tb.v` | `sram_tb` | `activation.txt` | `hardware/wk7/hw1/activation.txt` |

Both files are private ECE 284 course material. Neither testbench is self-checking (they print, and do not end with `TB_PASS`/`TB_FAIL`), so they are not part of `make units`. `l0_tb` exercises L0, so its output is only meaningful with a real `rtl/buffers/l0.v` or `STUBS=l0`.
