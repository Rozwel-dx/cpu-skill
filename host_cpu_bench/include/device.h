#ifndef HOST_CPU_BENCH_DEVICE_H
#define HOST_CPU_BENCH_DEVICE_H

#include <stddef.h>

struct scene;

/* Elements per launch ("launch") and per dispatch ("dispatch"). Kept equal on
 * every backend so the host-side dispatch cost is measured with the same work. */
#define HOST_BENCH_LAUNCH_N 8
/* Add nodes captured into one graph for the "graph" scene. Same node count on
 * every backend so graph-replay cost is comparable. */
#define HOST_BENCH_GRAPH_NODES 64

int scene_uses_device(const struct scene *sc);

/* backend: cpu|auto|cuda|gpu|npu|ascend|xpu|ppu. device_id -1 = first idle card.
 * Returns 0 if an idle card was claimed. On failure fills err and
 * device_check_text(); caller must not run copy/launch/operator. */
int device_acquire(const char *backend, int device_id, char *err, size_t errn);
void device_release(void);
int device_ready(void);
const char *device_backend_name(void);
int device_index(void);
const char *device_check_text(void);

/* Timed host<->device copies. */
int device_malloc(void **p, size_t n);
int device_free(void *p);
int device_host_alloc(void **p, size_t n, int *pinned); /* pinned if possible */
void device_host_free(void *p, int pinned);
int device_h2d(void *d, const void *h, size_t n);
int device_d2h(void *h, const void *d, size_t n);
int device_sync(void);

/* launch / operator. Both scenes are only comparable when their method matches:
 *   "add"  = one real elementwise c=a+b dispatch (native kernel, aclnnAdd, or
 *            the optional out-of-tree provider below)
 *   "copy" = an async D2D copy stands in for the add (explicit fallback; NOT
 *            comparable with "add")
 * Native add is always used on CUDA/Ascend when available. XPU/PPU need either
 * HOST_CPU_BENCH_ADD_LIB=... or --allow-copy-fallback, otherwise the scene is
 * skipped instead of silently reporting a dissimilar measurement. */
int device_prepare_launch(void);
int device_launch_once(void);
int device_prepare_operator(size_t nelem);
int device_operator_once(void);
int device_operator_roundtrip(const void *ha, const void *hb, void *hc, size_t bytes);
const char *device_launch_method(void);
const char *device_operator_method(void);

/* Why the last prepare failed (actionable hint for the skip_reason). */
const char *device_last_error(void);
void device_set_allow_copy_fallback(int on);

/* Aligned dispatch floor (scene "dispatch"): one async D2D copy of LAUNCH_N
 * floats on the same queue as sync, implemented with the native async-copy
 * primitive of every backend. Identical work on CUDA/Ascend/XPU/PPU. */
int device_prepare_dispatch(void);
int device_dispatch_once(void);

/* Graph-mode dispatch (scene "graph"): build one graph with
 * HOST_BENCH_GRAPH_NODES real Add nodes once (prepare), then time only
 * graph replay + sync. CUDA uses CUDA Graph capture; Ascend uses
 * aclmdlRICapture; PPU uses hggc stream capture + graph instantiate. */
int device_prepare_graph(void);
int device_graph_launch(void);

/* Optional out-of-tree Add provider: HOST_CPU_BENCH_ADD_LIB=/path/libhbadd.so.
 *
 * It lets XPU/PPU (or any future backend) expose a *real* Add with the exact
 * same host-side structure as CUDA/Ascend, without the benchmark guessing a
 * vendor ABI. The .so must export:
 *
 *   int  hb_add_setup(const struct hb_add_env *env);   // once per run
 *   int  hb_add_enqueue(const void *a, const void *b, void *c, unsigned n);
 *   int  hb_add_sync(void);                            // required: wait for enqueued adds
 *   void hb_add_teardown(void);                        // optional
 *
 * hb_add_enqueue must enqueue exactly `c[i] = a[i] + b[i]` for n floats on the
 * given queue and return without waiting on the host. a/b/c are device pointers
 * from this process. hb_add_sync must wait for every add enqueued so far; it is
 * always called once per timed iteration, so the measured wall time always
 * covers completion and never just enqueue.
 */
#define HOST_BENCH_ADD_ABI 1

struct hb_add_env {
    int abi;             /* HOST_BENCH_ADD_ABI */
    const char *backend; /* "cuda" | "ascend" | "xpu" | "ppu" */
    int device_id;
    void *stream;  /* the queue/stream also used by device_sync (may be NULL) */
    void *context; /* Level Zero context for Intel XPU, else NULL */
    void *device;  /* Level Zero device for Intel XPU, else NULL */
};

#endif
