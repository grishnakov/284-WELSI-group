/* dlcheck.c : load a libwelsidev*.so with dlopen, as an embedder would, and talk to it.
 *
 *   welsi-dlcheck path/to/libwelsidev.so [expected psum_bw]
 *
 * Plain C, links only libc, so it runs in a bare ubuntu:24.04 container (test.sh does
 * that). Creates a device without host ops, checks ID / VERSION / CAPS / CLK_HZ, runs a job
 * of PROG_LEN 0 (no DMA), sets the link and the clock, and exits 0 if all is well. */
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "welsi_dev.h"
#include "welsi_hw.h"

int main(int argc, char **argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: welsi-dlcheck lib.so [psum_bw]\n");
    return 2;
  }
  int want = argc > 2 ? atoi(argv[2]) : 24;
  void *h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (!h) {
    fprintf(stderr, "dlopen: %s\n", dlerror());
    return 1;
  }
  welsi_dev_t *(*create)(const welsi_host_ops_t *) = (welsi_dev_t * (*)(const welsi_host_ops_t *)) dlsym(h, "welsi_dev_create");
  void (*destroy)(welsi_dev_t *) = (void (*)(welsi_dev_t *))dlsym(h, "welsi_dev_destroy");
  uint32_t (*rd)(welsi_dev_t *, uint32_t) = (uint32_t(*)(welsi_dev_t *, uint32_t))dlsym(h, "welsi_dev_mmio_read");
  void (*wr)(welsi_dev_t *, uint32_t, uint32_t) = (void (*)(welsi_dev_t *, uint32_t, uint32_t))dlsym(h, "welsi_dev_mmio_write");
  int (*busy)(welsi_dev_t *) = (int (*)(welsi_dev_t *))dlsym(h, "welsi_dev_busy");
  uint64_t (*step)(welsi_dev_t *, uint64_t) = (uint64_t(*)(welsi_dev_t *, uint64_t))dlsym(h, "welsi_dev_step");
  void *run_local = dlsym(h, "welsi_dev_run_local");
  int (*set_link)(welsi_dev_t *, int, int) = (int (*)(welsi_dev_t *, int, int))dlsym(h, "welsi_dev_set_link");
  int (*set_clk)(welsi_dev_t *, uint32_t) = (int (*)(welsi_dev_t *, uint32_t))dlsym(h, "welsi_dev_set_clk_hz");
  if (!create || !destroy || !rd || !wr || !busy || !step || !run_local || !set_link || !set_clk) {
    fprintf(stderr, "missing symbol\n");
    return 1;
  }
  welsi_dev_t *d = create(NULL);
  uint32_t id = rd(d, WELSI_REG_ID), ver = rd(d, WELSI_REG_VERSION), caps = rd(d, WELSI_REG_CAPS);
  wr(d, WELSI_REG_PROG_LEN, 0);
  wr(d, WELSI_REG_CTRL, WELSI_CTRL_START);
  uint32_t st = rd(d, WELSI_REG_STATUS);
  uint32_t hz0 = rd(d, WELSI_REG_CLK_HZ);
  int link_ok = set_link(d, 1, 1) == 0 && set_link(d, 7, 1) == -1 && set_clk(d, 100000000u) == 0 &&
                rd(d, WELSI_REG_CLK_HZ) == 100000000u && rd(d, WELSI_REG_JOB_CLOCKS_LO) == 0;
  int ok = id == WELSI_ID_VALUE && ver == WELSI_VERSION_VALUE && (int)((caps >> 16) & 0xff) == want &&
           st == WELSI_STATUS_DONE && !busy(d) && step(d, 100) == 0 && hz0 == WELSI_CLK_HZ_DEFAULT && link_ok;
  printf("%s: ID %08x VERSION %08x CAPS %08x (psum_bw %u) STATUS after empty job %08x CLK_HZ %u set_link/set_clk_hz %s: %s\n",
         argv[1], id, ver, caps, (caps >> 16) & 0xff, st, hz0, link_ok ? "ok" : "WRONG", ok ? "OK" : "WRONG");
  destroy(d);
  dlclose(h);
  return ok ? 0 : 1;
}
