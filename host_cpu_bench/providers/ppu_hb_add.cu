// PPU (HGGC) Add provider for host_cpu_bench.
//
// The benchmark dlopens this .so via HOST_CPU_BENCH_ADD_LIB and calls the four
// C symbols below. The kernel/launch pattern is the same as the working
// ppu_add/add.cu + launch.cu reference (hggcLaunchKernel with a __global__
// function pointer).
//
// Build on the PPU server (see ../providers/build_ppu.sh):
//   hgcc -O2 -arch=native -shared -fPIC \
//     -I../include -I/usr/local/PPU_SDK/targets/x86_64-linux/include \
//     -o libhbadd_ppu.so ppu_hb_add.cu \
//     /usr/local/PPU_SDK/lib/libhggcrt.13.0.so \
//     /usr/local/PPU_SDK/lib/libhggc.so
//
// Note: the SDK has no libhggcrt.so symlink, so pass the real
// libhggcrt.13.0.so file instead of -lhggcrt.
//
// Run:
//   HOST_CPU_BENCH_ADD_LIB=$PWD/libhbadd_ppu.so \
//     ../run.sh run --scene launch --backend ppu --cpu 0 --iters 20 \
//     --label ppu --out ppu-launch.json

#include <hggc_runtime.h>
#include <cstdio>

#include "device.h"

__global__ void hb_add_kernel(const float *a, const float *b, float *c, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        c[i] = a[i] + b[i];
}

static hggcStream_t g_stream = 0;

extern "C" int hb_add_setup(const struct hb_add_env *env) {
    if (!env)
        return -1;
    // The benchmark already switches to this device in device_acquire(); this
    // is an idempotent confirmation before any kernel launch.
    if (env->device_id >= 0 && hggcSetDevice(env->device_id) != hggcSuccess) {
        fprintf(stderr, "[hbadd] hggcSetDevice(%d) failed: %s\n", env->device_id,
                hggcGetErrorString(hggcGetLastError()));
        return -1;
    }
    g_stream = (hggcStream_t)env->stream;
    return 0;
}

extern "C" int hb_add_enqueue(const void *a, const void *b, void *c, unsigned n) {
    if (n == 0)
        return 0;
    const float *pa = (const float *)a;
    const float *pb = (const float *)b;
    float *pc = (float *)c;
    unsigned block = 256;
    unsigned grid = (n + block - 1) / block;
    // hggcLaunchKernel reads the pointer values from args[] synchronously
    // before returning; pa/pb/pc/n only need to live for this call.
    void *args[] = {&pa, &pb, &pc, &n};
    hggcError_t e = hggcLaunchKernel((const void *)hb_add_kernel,
                                     dim3(grid), dim3(block),
                                     args, 0, g_stream);
    if (e != hggcSuccess) {
        fprintf(stderr, "[hbadd] hggcLaunchKernel failed: %s\n", hggcGetErrorString(e));
        return -1;
    }
    return 0;
}

extern "C" int hb_add_sync(void) {
    hggcError_t e = g_stream ? hggcStreamSynchronize(g_stream)
                             : hggcDeviceSynchronize();
    if (e != hggcSuccess) {
        fprintf(stderr, "[hbadd] sync failed: %s\n", hggcGetErrorString(e));
        return -1;
    }
    return 0;
}

extern "C" void hb_add_teardown(void) {}
