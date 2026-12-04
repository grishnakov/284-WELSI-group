/* welsi-run : run a WELSI program through /dev/welsi0 (guest user space tool).
 *
 *   welsi-run [options] prog.bin [res.bin]
 *
 * prog.bin is an array of struct welsi_cmd (16 bytes each), res.bin receives the
 * struct welsi_res array (32 bytes each) the device wrote. Prints the device info (with the
 * PCIe link and the clock), the run's counters, the modelled hardware time (job_clocks /
 * clk_hz, device.md 7) and the wall time of the ioctl (which is simulation time).
 *
 * Exit status: 0 ok, 1 --expect / --expect-err mismatch, 2 usage or file error,
 * 3 the ioctl failed (and no --expect-err was given).
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <getopt.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "welsi_hw.h"
#include "welsi_ioctl.h"

static const char *irq_names[] = { "polling", "INTx", "MSI", "MSI-X" };
static const char *gts[] = { "?", "2.5", "5", "8", "16", "32", "64" };

static void *read_file(const char *path, size_t *len)
{
	FILE *f = fopen(path, "rb");
	struct stat st;
	void *buf;

	if (!f || fstat(fileno(f), &st)) {
		fprintf(stderr, "welsi-run: %s: %s\n", path, strerror(errno));
		exit(2);
	}
	buf = malloc(st.st_size ? st.st_size : 1);
	if (!buf || fread(buf, 1, st.st_size, f) != (size_t)st.st_size) {
		fprintf(stderr, "welsi-run: %s: read failed\n", path);
		exit(2);
	}
	fclose(f);
	*len = st.st_size;
	return buf;
}

static const char *err_str(uint32_t e, char *buf, size_t n)
{
	buf[0] = 0;
	if (e & WELSI_ERR_RES_OVERFLOW) strncat(buf, "RES_OVERFLOW ", n - strlen(buf) - 1);
	if (e & WELSI_ERR_DMA)          strncat(buf, "DMA ", n - strlen(buf) - 1);
	if (e & WELSI_ERR_BAD_CMD)      strncat(buf, "BAD_CMD ", n - strlen(buf) - 1);
	if (e & WELSI_ERR_MODE)         strncat(buf, "MODE ", n - strlen(buf) - 1);
	if (buf[0])
		buf[strlen(buf) - 1] = 0;
	else
		strncat(buf, "none", n - 1);
	return buf;
}

static double now_us(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec * 1e6 + ts.tv_nsec / 1e3;
}

static void usage(FILE *f)
{
	fprintf(f,
		"usage: welsi-run [options] prog.bin [res.bin]\n"
		"  -e, --expect FILE     compare the results byte for byte with FILE\n"
		"  -E, --expect-err HEX  the run must end with exactly this ERR value (and -EIO if\n"
		"                        it has RES_OVERFLOW, DMA or BAD_CMD); exit 0 if so\n"
		"  -c, --res-cap N       result capacity in entries (default: the program's\n"
		"                        capture flag count)\n"
		"  -t, --timeout MS      per-job timeout (default: driver's)\n"
		"  -n, --repeat N        run N times, report time per ioctl (results of the last)\n"
		"  -r, --reset           WELSI_IOC_RESET before the run\n"
		"  -d, --dev PATH        device (default /dev/welsi0)\n"
		"  -q, --quiet           only print errors\n");
}

int main(int argc, char **argv)
{
	static const struct option opts[] = {
		{ "expect", required_argument, 0, 'e' },
		{ "expect-err", required_argument, 0, 'E' },
		{ "res-cap", required_argument, 0, 'c' },
		{ "timeout", required_argument, 0, 't' },
		{ "repeat", required_argument, 0, 'n' },
		{ "reset", no_argument, 0, 'r' },
		{ "dev", required_argument, 0, 'd' },
		{ "quiet", no_argument, 0, 'q' },
		{ "help", no_argument, 0, 'h' },
		{ 0, 0, 0, 0 },
	};
	const char *expect = NULL, *dev = "/dev/welsi0", *prog_path, *res_path = NULL;
	long long res_cap = -1, expect_err = -1;
	unsigned timeout = 0, repeat = 1, quiet = 0, reset = 0;
	struct welsi_info info;
	struct welsi_run run;
	size_t prog_bytes, n;
	struct welsi_cmd *prog;
	void *res;
	double t_min = 1e300, t_sum = 0;
	char ebuf[64];
	int c, fd, ret = 0, saved_errno = 0, status = 0;

	while ((c = getopt_long(argc, argv, "e:E:c:t:n:rd:qh", opts, NULL)) != -1) {
		switch (c) {
		case 'e': expect = optarg; break;
		case 'E': expect_err = strtoll(optarg, NULL, 16); break;
		case 'c': res_cap = strtoll(optarg, NULL, 0); break;
		case 't': timeout = strtoul(optarg, NULL, 0); break;
		case 'n': repeat = strtoul(optarg, NULL, 0); break;
		case 'r': reset = 1; break;
		case 'd': dev = optarg; break;
		case 'q': quiet = 1; break;
		case 'h': usage(stdout); return 0;
		default: usage(stderr); return 2;
		}
	}
	if (argc - optind < 1 || argc - optind > 2 || repeat < 1) {
		usage(stderr);
		return 2;
	}
	prog_path = argv[optind];
	if (argc - optind == 2)
		res_path = argv[optind + 1];

	prog = read_file(prog_path, &prog_bytes);
	if (prog_bytes % WELSI_CMD_BYTES) {
		fprintf(stderr, "welsi-run: %s: %zu bytes is not a multiple of %d\n", prog_path,
			prog_bytes, WELSI_CMD_BYTES);
		return 2;
	}
	n = prog_bytes / WELSI_CMD_BYTES;
	if (res_cap < 0) {
		res_cap = 0;
		for (size_t i = 0; i < n; i++)
			res_cap += __builtin_popcountll(prog[i].w0 & WELSI_CMD_CAP_MASK);
	}
	res = calloc(res_cap ? res_cap : 1, WELSI_RES_BYTES);
	if (!res) {
		perror("welsi-run: calloc");
		return 2;
	}

	fd = open(dev, O_RDWR);
	if (fd < 0) {
		fprintf(stderr, "welsi-run: %s: %s\n", dev, strerror(errno));
		return 2;
	}
	if (ioctl(fd, WELSI_IOC_INFO, &info)) {
		fprintf(stderr, "welsi-run: WELSI_IOC_INFO: %s\n", strerror(errno));
		return 3;
	}
	if (!quiet) {
		char link[48];
		if (info.link_speed || info.link_width)
			snprintf(link, sizeof(link), "Gen%u x%u (%s GT/s)", info.link_speed, info.link_width,
				 gts[info.link_speed < 7 ? info.link_speed : 0]);
		else
			snprintf(link, sizeof(link), "none reported");
		printf("%s: id 0x%08x version %u.%u, %ux%u array, psum %u bit, act %u bit, irq %s, "
		       "link %s, clock %.3f MHz\n",
		       dev, info.id, info.version >> 16, info.version & 0xffff, info.caps & 0xff,
		       (info.caps >> 8) & 0xff, (info.caps >> 16) & 0xff, info.caps >> 24,
		       info.irq_mode < 4 ? irq_names[info.irq_mode] : "?", link, info.clk_hz / 1e6);
	}
	if (reset && ioctl(fd, WELSI_IOC_RESET)) {
		fprintf(stderr, "welsi-run: WELSI_IOC_RESET: %s\n", strerror(errno));
		return 3;
	}

	for (unsigned k = 0; k < repeat; k++) {
		double t0, dt;
		memset(&run, 0, sizeof(run));
		run.prog = (uintptr_t)prog;
		run.res = (uintptr_t)res;
		run.prog_len = n;
		run.res_cap = res_cap;
		run.timeout_ms = timeout;
		t0 = now_us();
		ret = ioctl(fd, WELSI_IOC_RUN, &run);
		dt = now_us() - t0;
		saved_errno = ret ? errno : 0;
		t_sum += dt;
		if (dt < t_min)
			t_min = dt;
		if (ret)
			break;
	}

	if (!quiet || ret) {
		printf("run: %zu commands, %u results (cap %lld), cmd_done %u, err 0x%x (%s), cycles %" PRIu64
		       ", ioctl %s\n",
		       n, run.res_count, res_cap, run.cmd_done, run.err,
		       err_str(run.err, ebuf, sizeof(ebuf)), (uint64_t)run.cycles,
		       ret ? strerror(saved_errno) : "ok");
		printf("modelled hw: job_clocks %" PRIu64 " = %.3f ms at %.3f MHz, core clock ran %.1f%% of them\n",
		       (uint64_t)run.job_clocks, info.clk_hz ? 1e3 * run.job_clocks / info.clk_hz : 0.0,
		       info.clk_hz / 1e6, run.job_clocks ? 100.0 * run.cmd_done / run.job_clocks : 0.0);
		if (repeat == 1)
			printf("time: %.3f ms (wall time of the ioctl: simulation, not hardware)\n", t_sum / 1e3);
	}
	if (repeat > 1 && !ret)
		printf("time: %u runs of %zu commands, %.1f us mean, %.1f us min per ioctl (%.0f runs/s)\n",
		       repeat, n, t_sum / repeat, t_min, 1e6 * repeat / t_sum);
	if (ret && expect_err < 0) {
		fprintf(stderr, "welsi-run: WELSI_IOC_RUN: %s\n", strerror(saved_errno));
		status = 3;
	}

	if (res_path) {
		FILE *f = fopen(res_path, "wb");
		if (!f || fwrite(res, WELSI_RES_BYTES, run.res_count, f) != run.res_count ||
		    fclose(f)) {
			fprintf(stderr, "welsi-run: %s: write failed\n", res_path);
			return 2;
		}
	}

	if (expect_err >= 0) {
		int want_eio = (expect_err & (WELSI_ERR_RES_OVERFLOW | WELSI_ERR_DMA | WELSI_ERR_BAD_CMD)) != 0;
		int ok = run.err == (uint32_t)expect_err &&
			 (want_eio ? (ret && saved_errno == EIO) : !ret);
		printf("expect-err 0x%llx%s: %s\n", expect_err, want_eio ? " with EIO" : "",
		       ok ? "OK" : "MISMATCH");
		if (!ok)
			status = 1;
	}

	if (expect) {
		size_t glen, rlen = (size_t)run.res_count * WELSI_RES_BYTES;
		uint8_t *g = read_file(expect, &glen);
		if (glen == rlen && memcmp(g, res, rlen) == 0) {
			printf("expect %s: OK (%zu results identical)\n", expect, glen / WELSI_RES_BYTES);
		} else {
			size_t i, m = glen < rlen ? glen : rlen;
			for (i = 0; i < m && g[i] == ((uint8_t *)res)[i]; i++)
				;
			printf("expect %s: MISMATCH (%zu vs %zu result bytes, first difference in entry %zu)\n",
			       expect, rlen, glen, i / WELSI_RES_BYTES);
			status = 1;
		}
		free(g);
	}
	close(fd);
	free(res);
	free(prog);
	return status;
}
