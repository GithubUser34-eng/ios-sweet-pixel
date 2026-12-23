/*
 * sweetgpu-test: Stage 6U userspace test for the SweetGPU kernel service.
 *
 * Runs as root (LaunchDaemon). It waits for the Stage 6 service, exercises
 * selectors 10/13/14 with a 64x64 clear/copy on kernel BOs, imports and
 * clears an IOSurface through selector 12, checks that a bad submit is
 * refused, and prints the info block from selector 15.
 */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdarg.h>
#include <unistd.h>
#include <fcntl.h>
#include <IOKit/IOKitLib.h>
#include <mach/mach.h>

#define ST_W                    64u
#define ST_H                    64u
#define ST_WORDS                (ST_W * ST_H)
#define ST_CLEAR                0xff336699u
#define ST_POISON               0x5ee7deadu
#define ST_CLEAR_DW             (3u + ST_WORDS)
#define ST_COPY_DW              (6u * ST_WORDS)

#define PM4_CP_MEM_WRITE        0x3du
#define PM4_CP_MEM_TO_MEM       0x73u
#define M2M_WAIT_FOR_MEM_WRITES (1u << 30)

struct sweet_gsvc_ib {
	uint32_t handle, offset, size_dw;
};

struct sgpu_info_out {
	uint32_t chip_id;
	uint32_t gmem_size;
	uint32_t gmem_base;
	uint32_t cur_khz;
	uint32_t max_khz;
	uint64_t fence_user_va;
	uint32_t last_retired;
	uint32_t flags;
};

struct sgpu_bo {
	uint32_t handle;
	uint64_t gpu_va;
	volatile uint32_t *cpu;
	uint32_t size;
};

static FILE *g_console;
static io_connect_t g_conn;

static void
logmsg(const char *fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	vprintf(fmt, ap);
	va_end(ap);
	fflush(stdout);
	if (g_console != NULL) {
		va_start(ap, fmt);
		vfprintf(g_console, fmt, ap);
		va_end(ap);
		fflush(g_console);
	}
}

static uint32_t
pm4_parity(uint32_t v)
{
	return (0x9669u >> (0xfu & (v ^ (v >> 4) ^ (v >> 8) ^ (v >> 12) ^ (v >> 16) ^ (v >> 20) ^
	       (v >> 24) ^ (v >> 28)))) & 1u;
}

static uint32_t
pkt7(uint32_t op, uint32_t cnt)
{
	return 0x70000000u | cnt | (pm4_parity(cnt) << 15) | ((op & 0x7fu) << 16) | (pm4_parity(op) << 23);
}

static int
gpu_bo_new(uint32_t size, uint32_t flags, struct sgpu_bo *bo)
{
	uint64_t in[2] = { size, flags };
	uint64_t out[3] = { 0, 0, 0 };
	uint32_t outcnt = 3;
	kern_return_t kr = IOConnectCallScalarMethod(g_conn, 10, in, 2, out, &outcnt);
	if (kr != KERN_SUCCESS || outcnt < 3) {
		logmsg("sweetgpu-test: bo_new(%u) failed kr=0x%x outcnt=%u\n", size, kr, outcnt);
		return -1;
	}
	bo->handle = (uint32_t)out[0];
	bo->gpu_va = out[1];
	bo->cpu = (volatile uint32_t *)(uintptr_t)out[2];
	bo->size = size;
	logmsg("sweetgpu-test: bo_new %u -> handle %u gva 0x%llx uva 0x%llx\n", size, bo->handle,
	    (unsigned long long)bo->gpu_va, (unsigned long long)out[2]);
	return 0;
}

static int
gpu_bo_free(struct sgpu_bo *bo)
{
	if (bo->handle == 0) {
		return 0;
	}
	uint64_t in = bo->handle;
	kern_return_t kr = IOConnectCallScalarMethod(g_conn, 11, &in, 1, NULL, NULL);
	logmsg("sweetgpu-test: bo_free %u -> 0x%x\n", bo->handle, kr);
	if (kr == KERN_SUCCESS) {
		bo->handle = 0;
		return 0;
	}
	return -1;
}

static int
gpu_bo_import(uint32_t surface_id, struct sgpu_bo *bo)
{
	uint64_t in = surface_id;
	uint64_t out[3] = { 0, 0, 0 };
	uint32_t outcnt = 3;
	kern_return_t kr = IOConnectCallScalarMethod(g_conn, 12, &in, 1, out, &outcnt);
	if (kr != KERN_SUCCESS || outcnt < 3) {
		logmsg("sweetgpu-test: import surface %u failed kr=0x%x outcnt=%u\n", surface_id, kr, outcnt);
		return -1;
	}
	bo->handle = (uint32_t)out[0];
	bo->gpu_va = out[1];
	bo->cpu = NULL;
	bo->size = (uint32_t)out[2];
	logmsg("sweetgpu-test: import surface %u -> handle %u gva 0x%llx size %u\n", surface_id, bo->handle,
	    (unsigned long long)bo->gpu_va, bo->size);
	return 0;
}

static int
gpu_submit(const struct sweet_gsvc_ib *ibs, uint32_t count, uint32_t *seq)
{
	uint32_t buf[1 + 16 * 3];
	if (count == 0 || count > 16) {
		return -1;
	}
	buf[0] = count;
	for (uint32_t i = 0; i < count; ++i) {
		buf[1 + i * 3] = ibs[i].handle;
		buf[2 + i * 3] = ibs[i].offset;
		buf[3 + i * 3] = ibs[i].size_dw;
	}
	uint64_t out = 0;
	uint32_t outcnt = 1;
	kern_return_t kr = IOConnectCallMethod(g_conn, 13, NULL, 0, buf, (count * 3 + 1) * 4,
	    &out, &outcnt, NULL, NULL);
	if (seq != NULL) {
		*seq = (uint32_t)out;
	}
	if (kr != KERN_SUCCESS) {
		logmsg("sweetgpu-test: submit failed kr=0x%x\n", kr);
		return -1;
	}
	return 0;
}

static int
gpu_wait(uint32_t seq, uint32_t timeout_ms)
{
	uint64_t in[2] = { seq, timeout_ms };
	kern_return_t kr = IOConnectCallScalarMethod(g_conn, 14, in, 2, NULL, NULL);
	if (kr != KERN_SUCCESS) {
		logmsg("sweetgpu-test: wait seq %u failed kr=0x%x\n", seq, kr);
		return -1;
	}
	return 0;
}

static int
gpu_submit_wait(const struct sweet_gsvc_ib *ibs, uint32_t count, uint32_t *seq_out)
{
	uint32_t seq = 0;
	if (gpu_submit(ibs, count, &seq) != 0) {
		return -1;
	}
	if (gpu_wait(seq, 2000) != 0) {
		return -1;
	}
	if (seq_out != NULL) {
		*seq_out = seq;
	}
	return 0;
}

static void
build_clear_ib(volatile uint32_t *p, uint64_t dst)
{
	uint32_t n = 0;
	p[n++] = pkt7(PM4_CP_MEM_WRITE, 2u + ST_WORDS);
	p[n++] = (uint32_t)dst;
	p[n++] = (uint32_t)(dst >> 32);
	for (uint32_t i = 0; i < ST_WORDS; ++i) {
		p[n++] = ST_CLEAR;
	}
	__asm__ __volatile__("dsb sy" ::: "memory");
}

static void
build_copy_ib(volatile uint32_t *p, uint64_t dst, uint64_t src)
{
	uint32_t n = 0;
	for (uint32_t i = 0; i < ST_WORDS; ++i) {
		p[n++] = pkt7(PM4_CP_MEM_TO_MEM, 5);
		p[n++] = i == 0 ? M2M_WAIT_FOR_MEM_WRITES : 0;
		p[n++] = (uint32_t)(dst + 4ull * i);
		p[n++] = (uint32_t)((dst + 4ull * i) >> 32);
		p[n++] = (uint32_t)(src + 4ull * i);
		p[n++] = (uint32_t)((src + 4ull * i) >> 32);
	}
	__asm__ __volatile__("dsb sy" ::: "memory");
}

static uint32_t
count_bad(volatile uint32_t *p, int pattern)
{
	uint32_t bad = 0;
	for (uint32_t i = 0; i < ST_WORDS; ++i) {
		uint32_t want = pattern ? (((i / ST_W) << 16) | (i % ST_W)) : ST_CLEAR;
		uint32_t got = p[i];
		if (got != want) {
			if (bad < 4) {
				logmsg("sweetgpu-test: pixel (%u,%u) 0x%08x want 0x%08x\n", i % ST_W, i / ST_W, got, want);
			}
			bad++;
		}
	}
	return bad;
}

static int
create_test_surface(uint32_t *surface_id, uint64_t *pixels_out)
{
	static const char xml[] =
	    "<dict>"
	    "<key>IOSurfaceWidth</key><integer size=\"32\">64</integer>"
	    "<key>IOSurfaceHeight</key><integer size=\"32\">64</integer>"
	    "<key>IOSurfaceBytesPerElement</key><integer size=\"32\">4</integer>"
	    "<key>IOSurfaceBytesPerRow</key><integer size=\"32\">256</integer>"
	    "<key>IOSurfacePixelFormat</key><integer size=\"32\">1111970369</integer>"
	    "</dict>";
	io_service_t root = IOServiceGetMatchingService(kIOMasterPortDefault, IOServiceMatching("IOCoreSurfaceRoot"));
	if (root == 0) {
		logmsg("sweetgpu-test: IOCoreSurfaceRoot not found\n");
		return -1;
	}
	io_connect_t conn = 0;
	kern_return_t kr = IOServiceOpen(root, mach_task_self(), 0, &conn);
	IOObjectRelease(root);
	if (kr != KERN_SUCCESS) {
		logmsg("sweetgpu-test: IOServiceOpen(IOCoreSurfaceRoot) failed 0x%x\n", kr);
		return -1;
	}
	uint64_t parent = 0;
	uint8_t result[0xa68];
	size_t result_size = sizeof(result);
	memset(result, 0, sizeof(result));
	kr = IOConnectCallMethod(conn, 0, &parent, 1, xml, strlen(xml) + 1, NULL, NULL, result, &result_size);
	if (kr != KERN_SUCCESS || result_size < 0x20) {
		logmsg("sweetgpu-test: IOSurface create failed kr=0x%x size=%zu\n", kr, result_size);
		IOServiceClose(conn);
		return -1;
	}
	uint32_t id = 0;
	uint64_t pixels = 0;
	memcpy(&pixels, result + 0x00, 8);
	memcpy(&id, result + 0x18, 4);
	logmsg("sweetgpu-test: created IOSurface id %u pixels 0x%llx\n", id, (unsigned long long)pixels);
	if (id == 0) {
		IOServiceClose(conn);
		return -1;
	}
	*surface_id = id;
	*pixels_out = pixels;
	/* Keep the surface connection open until the test is over (memory stays). */
	(void)conn;
	return 0;
}

static int
get_info(struct sgpu_info_out *info)
{
	size_t size = sizeof(*info);
	memset(info, 0, sizeof(*info));
	kern_return_t kr = IOConnectCallStructMethod(g_conn, 15, NULL, 0, info, &size);
	if (kr != KERN_SUCCESS) {
		return -1;
	}
	return 0;
}

static int
wait_ready(struct sgpu_info_out *info)
{
	for (int i = 0; i < 1800; ++i) {
		if (get_info(info) == 0) {
			if (info->flags & 2) {
				logmsg("sweetgpu-test: GPU service is DEAD (flags 0x%x)\n", info->flags);
				return -1;
			}
			if (info->flags & 1) {
				return 0;
			}
		}
		if ((i % 15) == 0) {
			logmsg("sweetgpu-test: waiting for GPU service (flags 0x%x)\n", info->flags);
		}
		sleep(1);
	}
	logmsg("sweetgpu-test: GPU service did not become ready in 1800 s\n");
	return -1;
}

int
main(void)
{
	struct sgpu_info_out info;
	struct sgpu_bo a = { 0 }, b = { 0 }, c = { 0 }, d = { 0 }, surf = { 0 };
	int failed = 0;

	g_console = fopen("/dev/console", "a");
	logmsg("sweetgpu-test: starting (pid %d)\n", getpid());

	io_service_t service = IOServiceGetMatchingService(kIOMasterPortDefault, IOServiceMatching("SweetGPU"));
	if (service == 0) {
		logmsg("sweetgpu-test: SweetGPU service not found (boot with sweetgpu=8)\n");
		return 1;
	}
	kern_return_t kr = IOServiceOpen(service, mach_task_self(), 0, &g_conn);
	IOObjectRelease(service);
	if (kr != KERN_SUCCESS) {
		logmsg("sweetgpu-test: IOServiceOpen(SweetGPU) failed 0x%x\n", kr);
		return 1;
	}

	if (wait_ready(&info) != 0) {
		failed = 1;
		goto out;
	}

	memset(&info, 0, sizeof(info));
	if (get_info(&info) != 0) {
		logmsg("sweetgpu-test: info selector failed\n");
		failed = 1;
		goto out;
	}
	logmsg("sweetgpu-test: info chip_id 0x%08x gmem_size 0x%x gmem_base 0x%x cur %u kHz max %u kHz "
	    "fence_va 0x%llx last_retired %u flags 0x%x\n", info.chip_id, info.gmem_size, info.gmem_base,
	    info.cur_khz, info.max_khz, (unsigned long long)info.fence_user_va, info.last_retired, info.flags);
	if (info.chip_id != 0x06010800u || info.gmem_size != 0x80000u || info.fence_user_va == 0) {
		logmsg("sweetgpu-test: info values unexpected\n");
		failed = 1;
		goto out;
	}
	{
		volatile uint32_t *fence = (volatile uint32_t *)(uintptr_t)info.fence_user_va;
		logmsg("sweetgpu-test: fence page read: %u %u %u (last_retired %u)\n", fence[0], fence[1], fence[2],
		    info.last_retired);
	}

	if (gpu_bo_new(4u * ST_WORDS, 0, &a) != 0 || gpu_bo_new(4u * ST_WORDS, 0, &b) != 0 ||
	    gpu_bo_new(4u * ST_CLEAR_DW, 0, &c) != 0 || gpu_bo_new(4u * ST_COPY_DW, 0, &d) != 0) {
		failed = 1;
		goto out;
	}

	/* 6.4 clear and copy through selectors 10/13/14. */
	build_clear_ib(c.cpu, a.gpu_va);
	struct sweet_gsvc_ib ib = { c.handle, 0, ST_CLEAR_DW };
	if (gpu_submit_wait(&ib, 1, NULL) != 0) {
		failed = 1;
		goto out;
	}
	uint32_t bad_clear = count_bad(a.cpu, 0);

	build_copy_ib(d.cpu, b.gpu_va, a.gpu_va);
	ib = (struct sweet_gsvc_ib){ d.handle, 0, ST_COPY_DW };
	if (gpu_submit_wait(&ib, 1, NULL) != 0) {
		failed = 1;
		goto out;
	}
	uint32_t bad_copy = count_bad(b.cpu, 0);

	for (uint32_t i = 0; i < ST_WORDS; ++i) {
		a.cpu[i] = ((i / ST_W) << 16) | (i % ST_W);
	}
	__asm__ __volatile__("dsb sy" ::: "memory");
	build_copy_ib(d.cpu, b.gpu_va, a.gpu_va);
	ib = (struct sweet_gsvc_ib){ d.handle, 0, ST_COPY_DW };
	if (gpu_submit_wait(&ib, 1, NULL) != 0) {
		failed = 1;
		goto out;
	}
	uint32_t bad_pattern = count_bad(b.cpu, 1);
	logmsg("sweetgpu-test: BO self-test clear %u bad, copy %u bad, pattern copy %u bad: %u bad pixels\n",
	    bad_clear, bad_copy, bad_pattern, bad_clear + bad_copy + bad_pattern);
	if (bad_clear + bad_copy + bad_pattern != 0) {
		failed = 1;
	}

	/* Bad submit: IB outside its BO must be refused with no GPU work. */
	uint32_t seq_before = 0, seq_after = 0;
	if (get_info(&info) == 0) {
		seq_after = info.last_retired;
	}
	seq_before = seq_after;
	struct sweet_gsvc_ib bad = { a.handle, 4u * ST_WORDS - 4u, 64u };
	uint32_t bad_seq = 0;
	int bad_rc = gpu_submit(&bad, 1, &bad_seq);
	if (bad_rc == 0) {
		logmsg("sweetgpu-test: BAD submit was accepted (seq %u)!\n", bad_seq);
		failed = 1;
	} else {
		if (get_info(&info) == 0) {
			seq_after = info.last_retired;
		}
		logmsg("sweetgpu-test: bad submit refused, last_retired %u -> %u\n", seq_before, seq_after);
		if (seq_after != seq_before) {
			logmsg("sweetgpu-test: bad submit changed the fence!\n");
			failed = 1;
		}
	}

	/* IOSurface import (selector 12) plus a GPU clear and readback through a BO. */
	uint32_t surface_id = 0;
	uint64_t surface_pixels = 0;
	if (create_test_surface(&surface_id, &surface_pixels) != 0) {
		failed = 1;
		goto out;
	}
	if (gpu_bo_import(surface_id, &surf) != 0) {
		failed = 1;
		goto out;
	}
	build_clear_ib(c.cpu, surf.gpu_va);
	ib = (struct sweet_gsvc_ib){ c.handle, 0, ST_CLEAR_DW };
	if (gpu_submit_wait(&ib, 1, NULL) != 0) {
		failed = 1;
		goto out;
	}
	build_copy_ib(d.cpu, b.gpu_va, surf.gpu_va);
	ib = (struct sweet_gsvc_ib){ d.handle, 0, ST_COPY_DW };
	if (gpu_submit_wait(&ib, 1, NULL) != 0) {
		failed = 1;
		goto out;
	}
	uint32_t bad_surface = count_bad(b.cpu, 0);
	logmsg("sweetgpu-test: IOSurface %u clear+readback: %u bad pixels\n", surface_id, bad_surface);
	if (bad_surface != 0) {
		failed = 1;
	}

	logmsg("sweetgpu-test: %s\n", failed ? "FAIL" : "PASS (BO and IOSurface 0 bad pixels, bad submit refused)");

out:
	(void)gpu_bo_free(&surf);
	(void)gpu_bo_free(&d);
	(void)gpu_bo_free(&c);
	(void)gpu_bo_free(&b);
	(void)gpu_bo_free(&a);
	if (g_conn != 0) {
		IOServiceClose(g_conn);
	}
	return failed ? 1 : 0;
}
