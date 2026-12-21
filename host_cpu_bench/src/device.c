#define _GNU_SOURCE
#include "bench.h"

#include <dlfcn.h>
#include <glob.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define UTIL_IDLE_MAX 5.0
#define MEM_IDLE_MAX_MB 1024.0
#define MEM_IDLE_FRAC 0.10
#define LAUNCH_N HOST_BENCH_LAUNCH_N

#define CUDA_SUCCESS 0
#define CUDA_H2D 1
#define CUDA_D2H 2
#define CUDA_D2D 3
#define ACL_SUCCESS 0
#define ACL_H2D 1
#define ACL_D2H 2
#define ACL_D2D 3
#define ACL_HUGE_FIRST 0
#define ACL_FLOAT 0
#define ACL_FORMAT_ND 2

enum { DEV_NONE = 0, DEV_CUDA, DEV_ASCEND, DEV_XPU, DEV_PPU };
enum { XPU_FLAVOR_NONE = 0, XPU_FLAVOR_KLX = 1, XPU_FLAVOR_INTEL = 2 };

struct cand {
    int kind;
    int id;
    int flavor;
    double util;
    double mem_used_mb;
    double mem_total_mb;
    int nprocs;
    int idle;
    char note[160];
};

static char g_check[2048];
static int g_kind;
static int g_id = -1;
static int g_ready;
static void *g_lib_rt;
static void *g_lib_drv;
static void *g_lib_acl;
static void *g_lib_nnop;
static void *g_lib_opapi;
static void *g_lib_xpu;
static void *g_lib_ppu;
static int g_xpu_flavor;
static int g_xpu_h2d = 1, g_xpu_d2h = 2, g_xpu_d2d = 3;
static void *g_stream;
static void *g_graph;
static void *g_graph_exec;
static int g_graph_ready;
static void *g_launch_a, *g_launch_b, *g_launch_c;
static int g_launch_ready;
static void *g_op_a, *g_op_b, *g_op_c;
static void *g_op_t_self, *g_op_t_other, *g_op_t_out;
static size_t g_op_nelem;
static int g_op_ready;
static void *g_disp_src, *g_disp_dst;
static int g_disp_ready;
static const char *g_launch_method;
static const char *g_op_method;
static int g_allow_copy_fallback;
static char g_last_err[256];
static int g_ppu_async_pending;
static int g_add_pending; /* a provider add was enqueued and not synced yet */
static unsigned g_cuda_n;

/* Optional out-of-tree Add provider (HOST_CPU_BENCH_ADD_LIB). */
static void *g_add_lib;
static int g_add_checked;
static int g_add_ready;
static int g_add_failed;
static int (*hb_add_setup)(const struct hb_add_env *);
static int (*hb_add_enqueue)(const void *, const void *, void *, unsigned);
static int (*hb_add_sync)(void);
static void (*hb_add_teardown)(void);

static int (*cuInit)(unsigned);
static int (*cuCtxGetCurrent)(void *);
static int (*cuCtxSetCurrent)(void *);
static int (*cuDevicePrimaryCtxRetain)(void *, int);
static int (*cuModuleLoadData)(void *, const void *);
static int (*cuModuleGetFunction)(void *, void *, const char *);
static int (*cuLaunchKernel)(void *, unsigned, unsigned, unsigned,
                             unsigned, unsigned, unsigned, unsigned,
                             void *, void **, void **);
static void *g_cufn;
static void *g_cumod;
static void *g_cuctx;

static int (*cudaSetDevice)(int);
static int (*cudaMalloc)(void **, size_t);
static int (*cudaFree)(void *);
static int (*cudaMallocHost)(void **, size_t);
static int (*cudaFreeHost)(void *);
static int (*cudaMemcpy)(void *, const void *, size_t, int);
static int (*cudaMemcpyAsync)(void *, const void *, size_t, int, void *);
static int (*cudaDeviceSynchronize)(void);
static int (*cudaStreamCreate)(void **);
static int (*cudaStreamDestroy)(void *);
static int (*cudaStreamSynchronize)(void *);
static int (*cudaStreamBeginCapture)(void *, int);
static int (*cudaStreamEndCapture)(void *, void **);
static int (*cudaGraphInstantiateWithFlags)(void **, void *, unsigned long long);
static int (*cudaGraphLaunch)(void *, void *);
static int (*cudaGraphExecDestroy)(void *);
static int (*cudaGraphDestroy)(void *);

static int (*xpu_set_device)(int);
static int (*xpu_malloc)(void **, uint64_t, int);
static int (*xpu_free)(void *);
static int (*xpu_memcpy)(void *, const void *, uint64_t, int);
static int (*xpu_wait)(void *);
static int (*xpu_host_alloc)(void **, uint64_t);
static int (*xpu_host_free)(void *);
static int (*xpu_stream_create)(void **);
static int (*xpu_stream_destroy)(void *);

#define ZE_SUCCESS 0
#define ZE_INIT_GPU_ONLY 1
#define ZE_STYPE_CONTEXT_DESC 0xe
#define ZE_STYPE_QUEUE_DESC 0xf
#define ZE_STYPE_DEV_MEM_DESC 0x1e
#define ZE_STYPE_HOST_MEM_DESC 0x1f
#define ZE_QUEUE_MODE_SYNC 1
struct ze_ctx_desc {
    uint32_t stype;
    uint32_t pad0;
    const void *pnext;
    uint32_t flags;
    uint32_t pad1;
};
struct ze_q_desc {
    uint32_t stype;
    uint32_t pad0;
    const void *pnext;
    uint32_t ordinal;
    uint32_t index;
    uint32_t flags;
    uint32_t mode;
    uint32_t priority;
};
struct ze_mem_desc {
    uint32_t stype;
    uint32_t pad0;
    const void *pnext;
    uint32_t flags;
    uint32_t ordinal;
};
static int (*zeInit)(int);
static int (*zeDriverGet)(uint32_t *, void **);
static int (*zeDeviceGet)(void *, uint32_t *, void **);
static int (*zeContextCreate)(void *, const void *, void **);
static int (*zeContextDestroy)(void *);
static int (*zeCommandListCreateImmediate)(void *, void *, const void *, void **);
static int (*zeCommandListDestroy)(void *);
static int (*zeCommandListAppendMemoryCopy)(void *, void *, const void *, size_t,
                                            void *, uint32_t, void **);
static int (*zeCommandListHostSynchronize)(void *, uint64_t);
static int (*zeMemAllocDevice)(void *, const void *, size_t, size_t, void *, void **);
static int (*zeMemAllocHost)(void *, const void *, size_t, size_t, void **);
static int (*zeMemFree)(void *, void *);
static void *g_ze_drv, *g_ze_dev, *g_ze_ctx, *g_ze_list;

static int (*aclInit)(const char *);
static int (*aclFinalize)(void);
static int (*aclrtSetDevice)(int);
static int (*aclrtResetDevice)(int);
static int (*aclrtGetDeviceCount)(unsigned *);
static int (*aclrtMalloc)(void **, size_t, int);
static int (*aclrtFree)(void *);
static int (*aclrtMallocHost)(void **, size_t);
static int (*aclrtFreeHost)(void *);
static int (*aclrtMemcpy)(void *, size_t, const void *, size_t, int);
static int (*aclrtMemcpyAsync)(void *, size_t, const void *, size_t, int, void *);
static int (*aclrtCreateStream)(void **);
static int (*aclrtDestroyStream)(void *);
static int (*aclrtSynchronizeStream)(void *);
static int (*aclrtSynchronizeDevice)(void);
static void *(*aclCreateTensor)(const int64_t *, uint64_t, int, const int64_t *,
                               int64_t, int, const int64_t *, uint64_t, void *);
static int (*aclDestroyTensor)(const void *);
static void *(*aclCreateScalar)(void *, int);
static int (*aclDestroyScalar)(const void *);
static int (*aclnnAddGetWorkspaceSize)(const void *, const void *, const void *,
                                       void *, uint64_t *, void **);
static int (*aclnnAdd)(void *, uint64_t, void *, void *);
static int (*aclSetAclOpExecutorRepeatable)(void *);
static int (*aclDestroyAclOpExecutor)(void *);
static int (*aclmdlRICaptureBegin)(void *, int);
static int (*aclmdlRICaptureEnd)(void *, void **);
static int (*aclmdlRIExecuteAsync)(void *, void *);
static int (*aclmdlRIDestroy)(void *);

/* HGGC PPU (ZW-M890P). Runtime lib is libhggcrt.so; only memcpy is needed for
 * the copy/roundtrip scenes; launch/operator fall back to a D2D copy like XPU. */
#define PPU_H2D 1
#define PPU_D2H 2
#define PPU_D2D 3
static int (*hggcMalloc)(void **, size_t);
static int (*hggcFree)(void *);
static int (*hggcSetDevice)(int);
static int (*hggcMemcpy)(void *, const void *, size_t, int);
static int (*hggcMemcpyAsync)(void *, const void *, size_t, int, void *);
static int (*hggcDeviceSynchronize)(void);
static const char *(*hggcGetErrorString)(int);
static int (*hggcGetLastError)(void);
static int (*hggcStreamCreate)(void **);
static int (*hggcStreamDestroy)(void *);
static int (*hggcStreamSynchronize)(void *);
static int (*hggcStreamBeginCapture)(void *, int);
static int (*hggcStreamEndCapture)(void *, void **);
static int (*hggcGraphInstantiate)(void **, void *, unsigned long long);
static int (*hggcGraphInstantiateWithParams)(void **, void *, void *);
static int (*hggcGraphLaunch)(void *, void *);
static int (*hggcGraphExecDestroy)(void *);
static int (*hggcGraphDestroy)(void *);
static int (*hggc_host_alloc)(void **, size_t);
static int (*hggc_host_alloc_flags)(void **, size_t, unsigned);
static int (*hggc_host_free)(void *);

static void *g_t_self, *g_t_other, *g_t_out, *g_alpha;
static void *g_launch_executor;
static uint64_t g_launch_ws;
static void *g_op_executor;
static uint64_t g_op_ws;
static void *g_workspace;
static uint64_t g_ws_cap;
static int g_ascend_launch_memcpy = 0; /* aclnnAdd unavailable/failed -> D2D memcpy fallback */
static int g_ascend_op_memcpy = 0;     /* operator Add fallback */

static int cand_is_idle(const struct cand *c) {
    if (!c || c->util < 0 || c->util >= UTIL_IDLE_MAX || c->nprocs > 0)
        return 0;
    if (c->mem_used_mb < 0)
        return 1;
    if (c->mem_total_mb > 0)
        return (c->mem_used_mb / c->mem_total_mb) < MEM_IDLE_FRAC;
    return c->mem_used_mb < MEM_IDLE_MAX_MB;
}

static void set_check(const char *s) {
    snprintf(g_check, sizeof(g_check), "%s", s ? s : "");
}

const char *device_check_text(void) { return g_check; }
int device_ready(void) { return g_ready; }
int device_index(void) { return g_id; }
const char *device_backend_name(void) {
    if (g_kind == DEV_CUDA)
        return "cuda";
    if (g_kind == DEV_ASCEND)
        return "ascend";
    if (g_kind == DEV_XPU)
        return "xpu";
    if (g_kind == DEV_PPU)
        return "ppu";
    return "none";
}

const char *device_launch_method(void) { return g_launch_method; }
const char *device_operator_method(void) { return g_op_method; }
const char *device_last_error(void) { return g_last_err; }

void device_set_allow_copy_fallback(int on) { g_allow_copy_fallback = on ? 1 : 0; }

/* XPU is temporarily out of scope. The implementation stays in-tree; set
 * HOST_CPU_BENCH_ENABLE_XPU=1 to probe/select it again. */
static int xpu_enabled(void) {
    const char *v = getenv("HOST_CPU_BENCH_ENABLE_XPU");
    if (!v || !v[0])
        return 0;
    return !(v[0] == '0' || v[0] == 'n' || v[0] == 'N' || v[0] == 'f' || v[0] == 'F');
}

static void set_last_err(const char *msg) {
    snprintf(g_last_err, sizeof(g_last_err), "%s", msg ? msg : "");
}

/* PPU graph failures are usually API/params errors; keep the rc and the
 * vendor string so the skip_reason is actionable. */
static void set_ppu_err(const char *what, int rc) {
    char buf[256];
    const char *s = NULL;
    if (hggcGetErrorString && rc)
        s = hggcGetErrorString(rc);
    if (!s && hggcGetLastError) {
        int le = hggcGetLastError();
        if (le && hggcGetErrorString)
            s = hggcGetErrorString(le);
    }
    snprintf(buf, sizeof(buf), "%s failed rc=%d%s%s", what, rc,
             s ? ": " : "", s ? s : "");
    set_last_err(buf);
}

static int run_cmd(const char *cmd, char *buf, size_t n) {
    if (!cmd || !buf || n < 2)
        return -1;
    buf[0] = 0;
    FILE *f = popen(cmd, "r");
    if (!f)
        return -1;
    size_t off = 0;
    while (off + 1 < n) {
        if (!fgets(buf + off, (int)(n - off), f))
            break;
        off = strlen(buf);
    }
    int st = pclose(f);
    return (st == 0) ? 0 : -1;
}

static int cmd_exists(const char *name) {
    char cmd[128], buf[32];
    snprintf(cmd, sizeof(cmd), "command -v %s >/dev/null 2>&1", name);
    return run_cmd(cmd, buf, sizeof(buf)) == 0;
}

static void *try_dl(const char **names) {
    for (int i = 0; names[i]; i++) {
        void *h = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
        if (h)
            return h;
    }
    return NULL;
}

static int parse_csv_row(const char *line, double *v, int maxn) {
    int n = 0;
    const char *p = line;
    while (*p && n < maxn) {
        while (*p == ' ' || *p == '\t')
            p++;
        if (!*p || *p == '\n')
            break;
        if (!strncasecmp(p, "[N/A]", 5) || !strncasecmp(p, "N/A", 3))
            v[n++] = -1;
        else {
            char *end = NULL;
            v[n++] = strtod(p, &end);
            if (end == p)
                v[n - 1] = -1;
        }
        const char *comma = strchr(p, ',');
        if (!comma)
            break;
        p = comma + 1;
    }
    return n;
}

static int count_procs_for_uuid(const char *apps, const char *uuid) {
    if (!apps || !uuid || !uuid[0])
        return 0;
    int n = 0;
    const char *p = apps;
    while (p && *p) {
        const char *nl = strchr(p, '\n');
        size_t len = nl ? (size_t)(nl - p) : strlen(p);
        if (len > 0 && memmem(p, len, uuid, strlen(uuid)))
            n++;
        p = nl ? nl + 1 : NULL;
    }
    return n;
}

static int cuda_probe(struct cand *out, int maxn, int want_id, char *log, size_t logn) {
    int n = 0;
    char gpus[4096], apps[4096], uuids[4096];
    gpus[0] = apps[0] = uuids[0] = 0;
    int has_smi = cmd_exists("nvidia-smi");
    if (!has_smi) {
        snprintf(log, logn, "cuda: nvidia-smi not found, cannot verify idle GPU");
        return 0;
    }
    run_cmd("nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null",
            gpus, sizeof(gpus));
    run_cmd("nvidia-smi --query-gpu=index,uuid --format=csv,noheader 2>/dev/null",
            uuids, sizeof(uuids));
    run_cmd("nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null",
            apps, sizeof(apps));
    if (!gpus[0]) {
        snprintf(log, logn, "cuda: nvidia-smi returned no GPUs");
        return 0;
    }
    const char *p = gpus;
    const char *up = uuids;
    int parsed = 0;
    while (p && *p && n < maxn) {
        char line[256];
        const char *nl = strchr(p, '\n');
        size_t len = nl ? (size_t)(nl - p) : strlen(p);
        if (len >= sizeof(line))
            len = sizeof(line) - 1;
        memcpy(line, p, len);
        line[len] = 0;
        p = nl ? nl + 1 : NULL;
        double v[8] = {0};
        if (parse_csv_row(line, v, 4) < 4)
            continue;
        int id = (int)v[0];
        parsed++;
        if (want_id >= 0 && id != want_id)
            continue;
        char uuid[96] = {0};
        if (up && *up) {
            const char *unl = strchr(up, '\n');
            char uline[192];
            size_t ulen = unl ? (size_t)(unl - up) : strlen(up);
            if (ulen >= sizeof(uline))
                ulen = sizeof(uline) - 1;
            memcpy(uline, up, ulen);
            uline[ulen] = 0;
            up = unl ? unl + 1 : NULL;
            char *comma = strchr(uline, ',');
            if (comma) {
                comma++;
                while (*comma == ' ')
                    comma++;
                snprintf(uuid, sizeof(uuid), "%s", comma);
                char *sp = strpbrk(uuid, " \r\n");
                if (sp)
                    *sp = 0;
            }
        }
        struct cand *c = &out[n++];
        memset(c, 0, sizeof(*c));
        c->kind = DEV_CUDA;
        c->id = id;
        c->util = v[1];
        c->mem_used_mb = v[2];
        c->mem_total_mb = v[3];
        c->nprocs = count_procs_for_uuid(apps, uuid);
        c->idle = cand_is_idle(c);
        snprintf(c->note, sizeof(c->note),
                 "cuda dev%d util=%.1f%% mem=%.0f/%.0fMB procs=%d%s",
                 id, c->util, c->mem_used_mb, c->mem_total_mb, c->nprocs,
                 c->idle ? " idle" : " busy");
    }
    if (!parsed)
        snprintf(log, logn, "cuda: failed to parse nvidia-smi GPU list");
    else
        snprintf(log, logn, "cuda: %d GPU(s) probed", parsed);
    return n;
}

static const char *xpu_smi_bin(void) {
    if (cmd_exists("xpu-smi"))
        return "xpu-smi";
    if (cmd_exists("xpu_smi"))
        return "xpu_smi";
    return NULL;
}

static int is_smi_self(const char *s) {
    return s && (strcasestr(s, "xpu-smi") || strcasestr(s, "xpu_smi") ||
                 strcasestr(s, "nvidia-smi"));
}

static int extract_int_after(const char *s, const char *key, int *out);

static void cand_fill_xpu(struct cand *c, int id, int flavor, double util,
                          double used, double total, int nprocs) {
    memset(c, 0, sizeof(*c));
    c->kind = DEV_XPU;
    c->id = id;
    c->flavor = flavor;
    c->util = util;
    c->mem_used_mb = used;
    c->mem_total_mb = total;
    c->nprocs = nprocs;
    c->idle = cand_is_idle(c);
    snprintf(c->note, sizeof(c->note),
             "xpu dev%d util=%.1f%% mem=%.0f/%.0fMB procs=%d%s",
             id, util, used, total, nprocs, c->idle ? " idle" : " busy");
}

static int count_xpu_ps_intel(const char *bin, int id) {
    char cmd[192], buf[8192];
    snprintf(cmd, sizeof(cmd), "%s ps -d %d 2>/dev/null", bin, id);
    if (run_cmd(cmd, buf, sizeof(buf)) != 0 || !buf[0])
        return 0;
    int n = 0;
    const char *p = buf;
    while (p && *p) {
        char line[256];
        const char *nl = strchr(p, '\n');
        size_t len = nl ? (size_t)(nl - p) : strlen(p);
        if (len >= sizeof(line))
            len = sizeof(line) - 1;
        memcpy(line, p, len);
        line[len] = 0;
        p = nl ? nl + 1 : NULL;
        if (strcasestr(line, "PID") && strcasestr(line, "Command"))
            continue;
        if (is_smi_self(line))
            continue;
        int pid = 0;
        if (sscanf(line, " %d", &pid) == 1 && pid > 1)
            n++;
    }
    return n;
}

static int xpu_probe_intel(const char *bin, struct cand *out, int maxn, int want_id) {
    char cmd[256], buf[8192];
    snprintf(cmd, sizeof(cmd), "%s discovery --dump 1,16 2>/dev/null", bin);
    if (run_cmd(cmd, buf, sizeof(buf)) != 0 || !buf[0])
        return 0;
    if (!strcasestr(buf, "Device ID") && strchr(buf, ',') == NULL)
        return 0;

    int ids[32], nids = 0;
    double totals[32];
    const char *p = buf;
    while (p && *p && nids < 32) {
        char line[256];
        const char *nl = strchr(p, '\n');
        size_t len = nl ? (size_t)(nl - p) : strlen(p);
        if (len >= sizeof(line))
            len = sizeof(line) - 1;
        memcpy(line, p, len);
        line[len] = 0;
        p = nl ? nl + 1 : NULL;
        if (strcasestr(line, "Device ID"))
            continue;
        double v[4] = {0};
        int nv = parse_csv_row(line, v, 2);
        if (nv < 1 || v[0] < 0)
            continue;
        ids[nids] = (int)v[0];
        totals[nids] = nv >= 2 ? v[1] : -1;
        nids++;
    }
    if (!nids)
        return 0;

    int n = 0;
    for (int i = 0; i < nids && n < maxn; i++) {
        int id = ids[i];
        if (want_id >= 0 && id != want_id)
            continue;
        double util = -1, used = -1;
        char sbuf[8192];
        snprintf(cmd, sizeof(cmd), "%s stats -d %d 2>/dev/null", bin, id);
        if (run_cmd(cmd, sbuf, sizeof(sbuf)) == 0 && sbuf[0]) {
            int iv = 0;
            if (extract_int_after(sbuf, "GPU Memory Used", &iv) == 0)
                used = iv;
            if (extract_int_after(sbuf, "Average % utilization", &iv) == 0)
                util = iv;
            else if (extract_int_after(sbuf, "Compute Engine Util", &iv) == 0)
                util = iv;
            else if (extract_int_after(sbuf, "GPU Memory Util", &iv) == 0)
                util = iv;
        }
        if (util < 0 || used < 0) {
            snprintf(cmd, sizeof(cmd), "%s dump -d %d -m 0,18 -n 1 2>/dev/null", bin, id);
            if (run_cmd(cmd, sbuf, sizeof(sbuf)) == 0 && sbuf[0]) {
                const char *lp = sbuf, *last = NULL;
                while (lp && *lp) {
                    const char *nl = strchr(lp, '\n');
                    if (strchr(lp, ',') && lp[0] >= '0' && lp[0] <= '9')
                        last = lp;
                    lp = nl ? nl + 1 : NULL;
                }
                if (last) {
                    char line[256];
                    size_t len = strcspn(last, "\r\n");
                    if (len >= sizeof(line))
                        len = sizeof(line) - 1;
                    memcpy(line, last, len);
                    line[len] = 0;
                    char *c1 = strchr(line, ',');
                    if (c1) {
                        double v[6] = {0};
                        if (parse_csv_row(c1 + 1, v, 3) >= 3) {
                            if (util < 0)
                                util = v[1];
                            if (used < 0)
                                used = v[2];
                        }
                    }
                }
            }
        }
        cand_fill_xpu(&out[n++], id, XPU_FLAVOR_INTEL, util, used, totals[i],
                      count_xpu_ps_intel(bin, id));
    }
    return n;
}

static int count_xpu_ps_klx(const char *text, int id) {
    if (!text || !text[0])
        return 0;
    if (strcasestr(text, "No running processes"))
        return 0;
    int n = 0, in_proc = 0;
    const char *p = text;
    while (p && *p) {
        char line[256];
        const char *nl = strchr(p, '\n');
        size_t len = nl ? (size_t)(nl - p) : strlen(p);
        if (len >= sizeof(line))
            len = sizeof(line) - 1;
        memcpy(line, p, len);
        line[len] = 0;
        p = nl ? nl + 1 : NULL;
        if (strcasestr(line, "Processes:")) {
            in_proc = 1;
            continue;
        }
        if (!in_proc)
            continue;
        if (is_smi_self(line))
            continue;
        int xid = -1, pid = -1;
        char a[16], b[16];
        if (sscanf(line, " | %d %15s %15s %d", &xid, a, b, &pid) == 4 ||
            sscanf(line, "| %d %15s %15s %d", &xid, a, b, &pid) == 4) {
            if (xid == id && pid > 1)
                n++;
        }
    }
    return n;
}

static int xpu_probe_klx(const char *bin, struct cand *out, int maxn, int want_id) {
    char cmd[192], mbuf[16384], tbuf[16384];
    mbuf[0] = tbuf[0] = 0;
    snprintf(cmd, sizeof(cmd), "%s -m 2>/dev/null", bin);
    run_cmd(cmd, mbuf, sizeof(mbuf));
    snprintf(cmd, sizeof(cmd), "%s 2>/dev/null", bin);
    run_cmd(cmd, tbuf, sizeof(tbuf));
    if (!mbuf[0] && !tbuf[0])
        return 0;
    if (strcasestr(mbuf, "discovery") && strcasestr(mbuf, "Usage"))
        mbuf[0] = 0;

    int n = 0;
    if (mbuf[0]) {
        const char *p = mbuf;
        while (p && *p && n < maxn) {
            char line[512];
            const char *nl = strchr(p, '\n');
            size_t len = nl ? (size_t)(nl - p) : strlen(p);
            if (len >= sizeof(line))
                len = sizeof(line) - 1;
            memcpy(line, p, len);
            line[len] = 0;
            p = nl ? nl + 1 : NULL;
            char *tok[40];
            int nt = 0;
            char *s = line;
            while (*s && nt < 40) {
                while (*s == ' ' || *s == '\t')
                    s++;
                if (!*s)
                    break;
                tok[nt++] = s;
                while (*s && *s != ' ' && *s != '\t')
                    s++;
                if (*s) {
                    *s = 0;
                    s++;
                }
            }
            /* pci, board_id, ..., mem_used(17), mem_total(18), util(19) */
            if (nt < 20)
                continue;
            char *end = NULL;
            int id = (int)strtol(tok[1], &end, 10);
            if (!end || end == tok[1])
                continue;
            if (want_id >= 0 && id != want_id)
                continue;
            double used = strtod(tok[17], NULL);
            double total = strtod(tok[18], NULL);
            double util = strtod(tok[19], NULL);
            cand_fill_xpu(&out[n++], id, XPU_FLAVOR_KLX, util, used, total,
                          count_xpu_ps_klx(tbuf, id));
        }
    }
    if (n > 0)
        return n;

    /* Fallback: nvidia-smi-like two-line table from `xpu-smi`. */
    const char *p = tbuf;
    int cur = -1;
    double used = -1, total = -1, util = -1;
    while (p && *p && n < maxn) {
        char line[512];
        const char *nl = strchr(p, '\n');
        size_t len = nl ? (size_t)(nl - p) : strlen(p);
        if (len >= sizeof(line))
            len = sizeof(line) - 1;
        memcpy(line, p, len);
        line[len] = 0;
        p = nl ? nl + 1 : NULL;
        int id = -1;
        if ((sscanf(line, " | %d", &id) == 1 || sscanf(line, "| %d", &id) == 1) &&
            id >= 0 && strstr(line, ":") && !strcasestr(line, "Processes")) {
            cur = id;
            used = total = util = -1;
            continue;
        }
        if (cur < 0)
            continue;
        const char *mib = strcasestr(line, "MiB");
        if (mib) {
            const char *q = mib;
            while (q > line && (q[-1] == ' ' || (q[-1] >= '0' && q[-1] <= '9') ||
                                q[-1] == '.'))
                q--;
            used = strtod(q, NULL);
            const char *slash = strchr(mib, '/');
            if (slash)
                total = strtod(slash + 1, NULL);
        }
        const char *pct = strrchr(line, '%');
        if (pct) {
            const char *q = pct;
            while (q > line && (q[-1] == ' ' || (q[-1] >= '0' && q[-1] <= '9') ||
                                q[-1] == '.'))
                q--;
            util = strtod(q, NULL);
        }
        if (cur >= 0 && (used >= 0 || util >= 0)) {
            if (want_id < 0 || cur == want_id)
                cand_fill_xpu(&out[n++], cur, XPU_FLAVOR_KLX, util, used, total,
                              count_xpu_ps_klx(tbuf, cur));
            cur = -1;
        }
    }
    return n;
}

static int xpu_probe(struct cand *out, int maxn, int want_id, char *log, size_t logn) {
    const char *bin = xpu_smi_bin();
    if (!bin) {
        snprintf(log, logn, "xpu: xpu-smi not found");
        return 0;
    }
    int n = xpu_probe_intel(bin, out, maxn, want_id);
    if (n > 0) {
        snprintf(log, logn, "xpu: %d GPU(s) from %s discovery", n, bin);
        return n;
    }
    n = xpu_probe_klx(bin, out, maxn, want_id);
    if (n > 0)
        snprintf(log, logn, "xpu: %d GPU(s) from %s", n, bin);
    else
        snprintf(log, logn, "xpu: %s found but no GPUs parsed", bin);
    return n;
}

static int extract_int_after(const char *s, const char *key, int *out) {
    const char *p = strcasestr(s, key);
    if (!p)
        return -1;
    p += strlen(key);
    while (*p && (*p == ' ' || *p == '\t' || *p == ':' || *p == '='))
        p++;
    char *end = NULL;
    long v = strtol(p, &end, 10);
    if (end == p)
        return -1;
    *out = (int)v;
    return 0;
}

static int parse_npu_id_from_line(const char *line, const char *key) {
    const char *p = strcasestr(line, key);
    if (!p)
        return -1;
    p += strlen(key);
    while (*p && (*p < '0' || *p > '9'))
        p++;
    if (!*p)
        return -1;
    return (int)strtol(p, NULL, 10);
}

static int ascend_probe_info_table(struct cand *out, int maxn, int want_id) {
    char buf[32768];
    if (run_cmd("npu-smi info 2>/dev/null", buf, sizeof(buf)) != 0 || !buf[0])
        return 0;
    if (strcasestr(buf, "initialized failed") || strcasestr(buf, "device is used"))
        return 0;

    struct cand tmp[32];
    memset(tmp, 0, sizeof(tmp));
    int nfound = 0, cur = -1;
    const char *p = buf;
    while (p && *p) {
        char line[512];
        const char *nl = strchr(p, '\n');
        size_t len = nl ? (size_t)(nl - p) : strlen(p);
        if (len >= sizeof(line))
            len = sizeof(line) - 1;
        memcpy(line, p, len);
        line[len] = 0;
        p = nl ? nl + 1 : NULL;

        if (strstr(line, "910") && !strstr(line, "0000:")) {
            int id = -1;
            if (sscanf(line, " | %d", &id) == 1 || sscanf(line, "| %d", &id) == 1) {
                cur = id;
                if (cur >= 0 && cur < 32) {
                    tmp[cur].kind = DEV_ASCEND;
                    tmp[cur].id = cur;
                    tmp[cur].util = -1;
                    tmp[cur].mem_used_mb = -1;
                    tmp[cur].mem_total_mb = -1;
                    if (cur + 1 > nfound)
                        nfound = cur + 1;
                }
            }
            continue;
        }
        if (cur >= 0 && cur < 32 && strstr(line, "0000:")) {
            const char *bar = strchr(strstr(line, "0000:"), '|');
            if (bar) {
                double aicore = -1;
                int m1 = -1, m2 = -1, h1 = -1, h2 = -1;
                if (sscanf(bar + 1, " %lf %d / %d %d / %d", &aicore, &m1, &m2, &h1, &h2) >= 1) {
                    tmp[cur].util = aicore;
                    if (h1 >= 0)
                        tmp[cur].mem_used_mb = h1;
                    if (h2 > 0)
                        tmp[cur].mem_total_mb = h2;
                }
            }
            continue;
        }
        if (strcasestr(line, "No running processes found in NPU")) {
            int id = parse_npu_id_from_line(line, "NPU");
            if (id >= 0 && id < 32)
                tmp[id].nprocs = 0;
            continue;
        }
        /* process row: | <npu> <chip> | <pid> | name | */
        {
            int npu = -1, chip = -1, pid = -1;
            if (sscanf(line, " | %d %d | %d", &npu, &chip, &pid) == 3 ||
                sscanf(line, "| %d %d | %d", &npu, &chip, &pid) == 3) {
                if (npu >= 0 && npu < 32 && pid > 0)
                    tmp[npu].nprocs++;
            }
        }
    }

    int n = 0;
    for (int i = 0; i < nfound && n < maxn; i++) {
        if (!tmp[i].kind)
            continue;
        if (want_id >= 0 && i != want_id)
            continue;
        tmp[i].idle = cand_is_idle(&tmp[i]);
        snprintf(tmp[i].note, sizeof(tmp[i].note),
                 "ascend npu%d util=%.1f%% mem=%.0f/%.0fMB procs=%d%s",
                 tmp[i].id, tmp[i].util, tmp[i].mem_used_mb, tmp[i].mem_total_mb, tmp[i].nprocs,
                 tmp[i].idle ? " idle" : " busy");
        out[n++] = tmp[i];
    }
    return n;
}

static int npu_count(void) {
    char buf[8192];
    if (run_cmd("npu-smi info -l 2>/dev/null", buf, sizeof(buf)) != 0 || !buf[0]) {
        if (run_cmd("npu-smi info 2>/dev/null", buf, sizeof(buf)) != 0)
            return 0;
    }
    int n = 0;
    if (extract_int_after(buf, "Total Count", &n) == 0 && n > 0)
        return n;
    /* Fallback: count "NPU ID" lines. */
    int cnt = 0;
    const char *p = buf;
    while ((p = strcasestr(p, "NPU ID")) != NULL) {
        cnt++;
        p += 6;
    }
    return cnt;
}

static int npu_probe_one(int id, struct cand *c) {
    char cmd[192], buf[4096];
    memset(c, 0, sizeof(*c));
    c->kind = DEV_ASCEND;
    c->id = id;
    c->util = -1;
    c->mem_used_mb = -1;
    c->mem_total_mb = -1;
    snprintf(cmd, sizeof(cmd), "npu-smi info -t usages -i %d 2>/dev/null", id);
    if (run_cmd(cmd, buf, sizeof(buf)) != 0 || !buf[0])
        snprintf(cmd, sizeof(cmd), "npu-smi info -t usages -i %d -c 0 2>/dev/null", id),
            run_cmd(cmd, buf, sizeof(buf));
    if (buf[0]) {
        const char *pct = strchr(buf, '%');
        /* Scan numbers that look like AiCore(%). Prefer a value on a data line. */
        double found[8];
        int nf = 0;
        const char *p = buf;
        while (*p && nf < 8) {
            while (*p && (*p < '0' || *p > '9') && *p != '.')
                p++;
            if (!*p)
                break;
            found[nf++] = strtod(p, (char **)&p);
        }
        if (nf >= 3)
            c->util = found[2]; /* skip NPU/Chip indices */
        else if (nf >= 1)
            c->util = found[nf - 1];
        (void)pct;
    }
    buf[0] = 0;
    snprintf(cmd, sizeof(cmd), "npu-smi info -t memory -i %d 2>/dev/null", id);
    if (run_cmd(cmd, buf, sizeof(buf)) != 0 || !buf[0]) {
        snprintf(cmd, sizeof(cmd), "npu-smi info -t memory -i %d -c 0 2>/dev/null", id);
        run_cmd(cmd, buf, sizeof(buf));
    }
    if (buf[0]) {
        int used = -1;
        if (extract_int_after(buf, "HBM Usage", &used) != 0)
            extract_int_after(buf, "HBM-Usage", &used);
        /* lines like "Capacity(MB) : 32768" "Usage Rate(%) : 3" */
        int cap = -1, rate = -1;
        extract_int_after(buf, "Capacity", &cap);
        extract_int_after(buf, "Usage Rate", &rate);
        if (cap > 0) {
            c->mem_total_mb = cap;
            if (rate >= 0)
                c->mem_used_mb = cap * (rate / 100.0);
        }
        if (used >= 0)
            c->mem_used_mb = used;
    }
    buf[0] = 0;
    snprintf(cmd, sizeof(cmd), "npu-smi info -t proc -i %d 2>/dev/null", id);
    run_cmd(cmd, buf, sizeof(buf));
    c->nprocs = 0;
    if (buf[0] && !strcasestr(buf, "No running") && !strcasestr(buf, "not support")) {
        const char *p = buf;
        while (p && *p) {
            const char *nl = strchr(p, '\n');
            size_t len = nl ? (size_t)(nl - p) : strlen(p);
            int any_digit = 0, looks_pid = 0;
            for (size_t i = 0; i < len; i++) {
                if (p[i] >= '0' && p[i] <= '9')
                    any_digit = 1;
            }
            if (any_digit && !strcasestr(p, "NPU") && !strcasestr(p, "Process") &&
                !strcasestr(p, "Chip") && !strcasestr(p, "-----"))
                looks_pid = 1;
            if (looks_pid)
                c->nprocs++;
            p = nl ? nl + 1 : NULL;
        }
    }
    c->idle = cand_is_idle(c);
    snprintf(c->note, sizeof(c->note),
             "ascend npu%d util=%.1f%% mem=%.0f/%.0fMB procs=%d%s",
             id, c->util, c->mem_used_mb, c->mem_total_mb, c->nprocs,
             c->idle ? " idle" : " busy");
    return 0;
}

static int ascend_probe(struct cand *out, int maxn, int want_id, char *log, size_t logn) {
    if (!cmd_exists("npu-smi")) {
        snprintf(log, logn, "ascend: npu-smi not found, cannot verify idle NPU");
        return 0;
    }
    int n = ascend_probe_info_table(out, maxn, want_id);
    if (n > 0) {
        snprintf(log, logn, "ascend: %d NPU(s) from npu-smi info", n);
        return n;
    }
    int ndev = npu_count();
    if (ndev < 1) {
        snprintf(log, logn, "ascend: npu-smi found no NPU");
        return 0;
    }
    n = 0;
    for (int i = 0; i < ndev && n < maxn; i++) {
        if (want_id >= 0 && i != want_id)
            continue;
        npu_probe_one(i, &out[n]);
        n++;
    }
    snprintf(log, logn, "ascend: %d NPU(s) probed (per-device)", ndev);
    return n;
}

static void *sym(void *h, const char *name) {
    return h ? dlsym(h, name) : NULL;
}

static int cuda_bind_syms(void) {
    static const char *rt[] = {
        "libcudart.so.12", "libcudart.so.11", "libcudart.so", "libcudart.so.1", NULL};
    static const char *drv[] = {"libcuda.so.1", "libcuda.so", NULL};
    g_lib_rt = try_dl(rt);
    g_lib_drv = try_dl(drv);
    if (!g_lib_rt)
        return -1;
#define S(fn) do { fn = (void *)sym(g_lib_rt, #fn); if (!fn) return -1; } while (0)
    S(cudaSetDevice);
    S(cudaMalloc);
    S(cudaFree);
    S(cudaMemcpy);
    S(cudaDeviceSynchronize);
#undef S
    cudaMallocHost = (void *)sym(g_lib_rt, "cudaMallocHost");
    cudaFreeHost = (void *)sym(g_lib_rt, "cudaFreeHost");
    cudaStreamCreate = (void *)sym(g_lib_rt, "cudaStreamCreate");
    cudaStreamDestroy = (void *)sym(g_lib_rt, "cudaStreamDestroy");
    cudaStreamSynchronize = (void *)sym(g_lib_rt, "cudaStreamSynchronize");
    cudaStreamBeginCapture = (void *)sym(g_lib_rt, "cudaStreamBeginCapture");
    cudaStreamEndCapture = (void *)sym(g_lib_rt, "cudaStreamEndCapture");
    cudaGraphInstantiateWithFlags = (void *)sym(g_lib_rt, "cudaGraphInstantiateWithFlags");
    cudaGraphLaunch = (void *)sym(g_lib_rt, "cudaGraphLaunch");
    cudaGraphExecDestroy = (void *)sym(g_lib_rt, "cudaGraphExecDestroy");
    cudaGraphDestroy = (void *)sym(g_lib_rt, "cudaGraphDestroy");
    cudaMemcpyAsync = (void *)sym(g_lib_rt, "cudaMemcpyAsync");
    if (g_lib_drv) {
        cuInit = (void *)sym(g_lib_drv, "cuInit");
        cuCtxGetCurrent = (void *)sym(g_lib_drv, "cuCtxGetCurrent");
        cuCtxSetCurrent = (void *)sym(g_lib_drv, "cuCtxSetCurrent");
        cuDevicePrimaryCtxRetain = (void *)sym(g_lib_drv, "cuDevicePrimaryCtxRetain");
        cuModuleLoadData = (void *)sym(g_lib_drv, "cuModuleLoadData");
        cuModuleGetFunction = (void *)sym(g_lib_drv, "cuModuleGetFunction");
        cuLaunchKernel = (void *)sym(g_lib_drv, "cuLaunchKernel");
    }
    return 0;
}

static void *try_dl_in(const char *soname, const char **homes, const char **rel) {
    char extra[40][384];
    const char *list[48];
    int n = 0, ei = 0;
    list[n++] = soname;
    for (int h = 0; homes[h]; h++) {
        if (!homes[h] || !homes[h][0])
            continue;
        for (int r = 0; rel[r] && ei < 40 && n < 44; r++) {
            snprintf(extra[ei], sizeof(extra[0]), "%s/", homes[h]);
            snprintf(extra[ei] + strlen(extra[ei]),
                     sizeof(extra[0]) - strlen(extra[ei]), rel[r], soname);
            list[n++] = extra[ei];
            ei++;
        }
    }
    list[n] = NULL;
    for (int i = 0; list[i]; i++) {
        void *h = dlopen(list[i], RTLD_NOW | RTLD_GLOBAL);
        if (h)
            return h;
    }
    return NULL;
}

static void *try_dl_named(const char *soname) {
    const char *homes[] = {
        getenv("ASCEND_HOME_PATH"),
        getenv("ASCEND_TOOLKIT_HOME"),
        getenv("ASCEND_TOOLKIT_LATEST_HOME"),
        getenv("ASCEND_AICPU_PATH"),
        "/usr/local/Ascend/cann-9.2.0",
        "/usr/local/Ascend/cann-9.1.0",
        "/usr/local/Ascend/cann-8.5.1",
        "/usr/local/Ascend/cann-8.5.0",
        "/usr/local/Ascend/cann-8.0.0",
        "/usr/local/Ascend/cann",
        "/usr/local/Ascend/ascend-toolkit/latest",
        "/usr/local/Ascend/ascend-toolkit/8.0.0",
        "/usr/local/Ascend/nnrt/latest",
        "/usr/local/Ascend/runtime",
        "/usr/local/Ascend",
        NULL};
    const char *rel[] = {
        "lib64/%s",
        "aarch64-linux/lib64/%s",
        "x86_64-linux/lib64/%s",
        "fwkacllib/lib64/%s",
        NULL};
    return try_dl_in(soname, homes, rel);
}

static void *try_dl_xpu_named(const char *soname) {
    const char *homes[] = {
        getenv("XPU_ROOT"),
        getenv("XPUSDK_ROOT"),
        getenv("XPU_HOME"),
        getenv("KLX_ROOT"),
        "/usr/local/xpu",
        "/opt/xpu",
        "/usr/lib64",
        "/usr/lib",
        NULL};
    const char *rel[] = {
        "so/%s",
        "lib/%s",
        "lib64/%s",
        "%s",
        NULL};
    return try_dl_in(soname, homes, rel);
}

static void *try_dl_ppu_named(const char *soname) {
    const char *homes[] = {
        getenv("PPU_SDK_ROOT"),
        getenv("PPU_SDK_HOME"),
        getenv("PPU_ROOT"),
        "/usr/local/PPU_SDK",
        "/opt/PPU_SDK",
        "/usr/local/PPU_SDK/targets/x86_64-linux",
        "/usr/local/PPU_SDK/targets/aarch64-linux",
        "/usr/lib64",
        "/usr/lib",
        NULL};
    const char *rel[] = {
        "lib/%s",
        "lib64/%s",
        "targets/x86_64-linux/lib/%s",
        "targets/aarch64-linux/lib/%s",
        "%s",
        NULL};
    return try_dl_in(soname, homes, rel);
}

/* Version-agnostic fallback: glob libhggcrt*.so* across the PPU SDK dirs so a
 * bumped SONAME (e.g. libhggcrt.so.14) still loads. */
static void *try_dl_ppu_glob(void) {
    const char *homes[] = {
        getenv("PPU_SDK_ROOT"),
        getenv("PPU_SDK_HOME"),
        getenv("PPU_ROOT"),
        "/usr/local/PPU_SDK",
        "/opt/PPU_SDK",
        "/usr/local/PPU_SDK/targets/x86_64-linux",
        "/usr/local/PPU_SDK/targets/aarch64-linux",
        "/usr/lib64",
        "/usr/lib",
        NULL};
    const char *dirs[] = {
        "lib", "lib64", "targets/x86_64-linux/lib", "targets/aarch64-linux/lib", "", NULL};
    for (int h = 0; homes[h]; h++) {
        if (!homes[h] || !homes[h][0])
            continue;
        for (int d = 0; dirs[d]; d++) {
            char pat[512];
            if (dirs[d][0])
                snprintf(pat, sizeof(pat), "%s/%s/libhggcrt*.so*", homes[h], dirs[d]);
            else
                snprintf(pat, sizeof(pat), "%s/libhggcrt*.so*", homes[h]);
            glob_t g;
            if (glob(pat, 0, NULL, &g) != 0) {
                globfree(&g);
                continue;
            }
            for (size_t i = 0; i < g.gl_pathc; i++) {
                void *h = dlopen(g.gl_pathv[i], RTLD_NOW | RTLD_GLOBAL);
                if (h) {
                    globfree(&g);
                    return h;
                }
            }
            globfree(&g);
        }
    }
    return NULL;
}

static int xpu_bind_klx(void) {
    g_lib_xpu = try_dl_xpu_named("libxpurt.so");
    if (!g_lib_xpu)
        g_lib_xpu = try_dl_xpu_named("libxpurt.so.1");
    if (!g_lib_xpu)
        return -1;
    xpu_set_device = (void *)sym(g_lib_xpu, "xpu_set_device");
    xpu_malloc = (void *)sym(g_lib_xpu, "xpu_malloc");
    xpu_free = (void *)sym(g_lib_xpu, "xpu_free");
    xpu_memcpy = (void *)sym(g_lib_xpu, "xpu_memcpy");
    xpu_wait = (void *)sym(g_lib_xpu, "xpu_wait");
    xpu_host_alloc = (void *)sym(g_lib_xpu, "xpu_host_alloc");
    if (!xpu_host_alloc)
        xpu_host_alloc = (void *)sym(g_lib_xpu, "xpu_malloc_host");
    xpu_host_free = (void *)sym(g_lib_xpu, "xpu_host_free");
    if (!xpu_host_free)
        xpu_host_free = (void *)sym(g_lib_xpu, "xpu_free_host");
    xpu_stream_create = (void *)sym(g_lib_xpu, "xpu_stream_create");
    xpu_stream_destroy = (void *)sym(g_lib_xpu, "xpu_stream_destroy");
    if (!xpu_set_device || !xpu_malloc || !xpu_free || !xpu_memcpy)
        return -1;
    /* Without a real wait, "sync" would be a no-op and the copy scenes would
     * time the enqueue only. Refuse instead of reporting that number. */
    if (!xpu_wait)
        return -1;
    return 0;
}

static int xpu_bind_intel(void) {
    static const char *ze[] = {
        "libze_loader.so.1", "libze_loader.so", NULL};
    g_lib_xpu = try_dl(ze);
    if (!g_lib_xpu)
        g_lib_xpu = try_dl_xpu_named("libze_loader.so.1");
    if (!g_lib_xpu)
        g_lib_xpu = try_dl_xpu_named("libze_loader.so");
    if (!g_lib_xpu)
        return -1;
#define Z(fn) do { fn = (void *)sym(g_lib_xpu, #fn); if (!fn) return -1; } while (0)
    Z(zeInit);
    Z(zeDriverGet);
    Z(zeDeviceGet);
    Z(zeContextCreate);
    Z(zeMemAllocDevice);
    Z(zeMemFree);
    Z(zeCommandListCreateImmediate);
    Z(zeCommandListAppendMemoryCopy);
    Z(zeCommandListHostSynchronize);
#undef Z
    zeContextDestroy = (void *)sym(g_lib_xpu, "zeContextDestroy");
    zeCommandListDestroy = (void *)sym(g_lib_xpu, "zeCommandListDestroy");
    zeMemAllocHost = (void *)sym(g_lib_xpu, "zeMemAllocHost");
    return 0;
}

static int xpu_do_wait(void) {
    if (g_xpu_flavor == XPU_FLAVOR_INTEL) {
        if (zeCommandListHostSynchronize && g_ze_list)
            return zeCommandListHostSynchronize(g_ze_list, ~(uint64_t)0) == ZE_SUCCESS ? 0 : -1;
        return 0;
    }
    if (xpu_wait)
        return xpu_wait(g_stream) == 0 ? 0 : -1;
    return 0;
}

static int xpu_do_malloc(void **p, size_t n) {
    if (g_xpu_flavor == XPU_FLAVOR_INTEL) {
        struct ze_mem_desc desc = {ZE_STYPE_DEV_MEM_DESC, 0, NULL, 0, 0};
        return zeMemAllocDevice(g_ze_ctx, &desc, n, 1, g_ze_dev, p) == ZE_SUCCESS ? 0 : -1;
    }
    if (xpu_malloc && xpu_malloc(p, (uint64_t)n, 0) == 0)
        return 0;
    return -1;
}

static int xpu_do_free(void *p) {
    if (!p)
        return 0;
    if (g_xpu_flavor == XPU_FLAVOR_INTEL)
        return zeMemFree(g_ze_ctx, p) == ZE_SUCCESS ? 0 : -1;
    return xpu_free ? (xpu_free(p) == 0 ? 0 : -1) : 0;
}

static int xpu_do_copy(void *dst, const void *src, size_t n, int kind) {
    if (g_xpu_flavor == XPU_FLAVOR_INTEL) {
        if (zeCommandListAppendMemoryCopy(g_ze_list, dst, src, n, NULL, 0, NULL) != ZE_SUCCESS)
            return -1;
        return xpu_do_wait();
    }
    if (!xpu_memcpy)
        return -1;
    if (xpu_memcpy(dst, src, (uint64_t)n, kind) != 0)
        return -1;
    return xpu_do_wait();
}

/* Async copy without a wait: lets the launch/operator scenes queue N dispatches
 * and drain them with one device_sync(), matching the CUDA/Ascend structure. */
static int xpu_do_copy_async(void *dst, const void *src, size_t n, int kind) {
    if (g_xpu_flavor == XPU_FLAVOR_INTEL)
        return zeCommandListAppendMemoryCopy(g_ze_list, dst, src, n, NULL, 0, NULL) == ZE_SUCCESS ? 0 : -1;
    if (!xpu_memcpy)
        return -1;
    return xpu_memcpy(dst, src, (uint64_t)n, kind) == 0 ? 0 : -1;
}

static int xpu_learn_kinds(void) {
    if (g_xpu_flavor == XPU_FLAVOR_INTEL) {
        g_xpu_h2d = g_xpu_d2h = g_xpu_d2d = 0;
        return 0;
    }
    void *d = NULL;
    if (xpu_do_malloc(&d, sizeof(float)) != 0)
        return -1;
    float src = 3.5f;
    int h2d = -1, d2h = -1;
    for (int k = 0; k < 4 && h2d < 0; k++) {
        if (xpu_memcpy(d, &src, sizeof(float), k) != 0)
            continue;
        xpu_do_wait();
        for (int k2 = 0; k2 < 4; k2++) {
            float dst = 0.f;
            if (xpu_memcpy(&dst, d, sizeof(float), k2) != 0)
                continue;
            xpu_do_wait();
            if (dst > 3.4f && dst < 3.6f) {
                h2d = k;
                d2h = k2;
                break;
            }
        }
    }
    int d2d = -1;
    if (h2d >= 0) {
        void *d2 = NULL;
        if (xpu_do_malloc(&d2, sizeof(float)) == 0) {
            for (int k = 0; k < 4; k++) {
                if (k == h2d || k == d2h)
                    continue;
                float back = 0.f;
                if (xpu_memcpy(d2, d, sizeof(float), k) != 0)
                    continue;
                xpu_do_wait();
                if (xpu_memcpy(&back, d2, sizeof(float), d2h) == 0) {
                    xpu_do_wait();
                    if (back > 3.4f && back < 3.6f) {
                        d2d = k;
                        break;
                    }
                }
            }
            xpu_do_free(d2);
        }
    }
    xpu_do_free(d);
    if (h2d < 0)
        return -1;
    g_xpu_h2d = h2d;
    g_xpu_d2h = d2h;
    g_xpu_d2d = d2d >= 0 ? d2d : h2d;
    return 0;
}

static int xpu_open_intel(int id, char *err, size_t errn) {
    if (zeInit(ZE_INIT_GPU_ONLY) != ZE_SUCCESS && zeInit(0) != ZE_SUCCESS) {
        snprintf(err, errn, "zeInit failed");
        return -1;
    }
    uint32_t ndrv = 0;
    if (zeDriverGet(&ndrv, NULL) != ZE_SUCCESS || ndrv < 1) {
        snprintf(err, errn, "zeDriverGet found no driver");
        return -1;
    }
    void *drvs[8] = {0};
    if (ndrv > 8)
        ndrv = 8;
    if (zeDriverGet(&ndrv, drvs) != ZE_SUCCESS) {
        snprintf(err, errn, "zeDriverGet failed");
        return -1;
    }
    g_ze_drv = drvs[0];
    uint32_t ndev = 0;
    if (zeDeviceGet(g_ze_drv, &ndev, NULL) != ZE_SUCCESS || ndev < 1) {
        snprintf(err, errn, "zeDeviceGet found no GPU");
        return -1;
    }
    void *devs[32] = {0};
    if (ndev > 32)
        ndev = 32;
    if (zeDeviceGet(g_ze_drv, &ndev, devs) != ZE_SUCCESS) {
        snprintf(err, errn, "zeDeviceGet failed");
        return -1;
    }
    if (id < 0 || (uint32_t)id >= ndev) {
        snprintf(err, errn, "xpu device %d out of range (have %u)", id, ndev);
        return -1;
    }
    g_ze_dev = devs[id];
    struct ze_ctx_desc ctxd = {ZE_STYPE_CONTEXT_DESC, 0, NULL, 0, 0};
    if (zeContextCreate(g_ze_drv, &ctxd, &g_ze_ctx) != ZE_SUCCESS) {
        snprintf(err, errn, "zeContextCreate failed");
        return -1;
    }
    struct ze_q_desc qd = {ZE_STYPE_QUEUE_DESC, 0, NULL, 0, 0, 0, ZE_QUEUE_MODE_SYNC, 0};
    if (zeCommandListCreateImmediate(g_ze_ctx, g_ze_dev, &qd, &g_ze_list) != ZE_SUCCESS) {
        snprintf(err, errn, "zeCommandListCreateImmediate failed");
        return -1;
    }
    g_stream = g_ze_list;
    return 0;
}

static int xpu_open(int flavor, int id, char *err, size_t errn) {
    g_xpu_flavor = flavor;
    if (flavor == XPU_FLAVOR_INTEL) {
        if (xpu_bind_intel() != 0) {
            snprintf(err, errn, "dlopen libze_loader failed");
            return -1;
        }
        if (xpu_open_intel(id, err, errn) != 0)
            return -1;
    } else {
        if (xpu_bind_klx() != 0) {
            snprintf(err, errn, "dlopen libxpurt.so failed");
            return -1;
        }
        if (xpu_set_device(id) != 0) {
            snprintf(err, errn, "xpu_set_device(%d) failed", id);
            return -1;
        }
        if (xpu_stream_create && xpu_stream_create(&g_stream) != 0)
            g_stream = NULL;
    }
    if (xpu_learn_kinds() != 0) {
        snprintf(err, errn, "xpu memcpy kind probe failed");
        if (flavor == XPU_FLAVOR_INTEL) {
            if (g_ze_list && zeCommandListDestroy)
                zeCommandListDestroy(g_ze_list);
            if (g_ze_ctx && zeContextDestroy)
                zeContextDestroy(g_ze_ctx);
            g_ze_list = g_ze_ctx = g_ze_dev = g_ze_drv = NULL;
        }
        return -1;
    }
    return 0;
}

static void *try_dl_acl(void) {
    void *h = try_dl_named("libascendcl.so");
    if (h)
        return h;
    /* CANN installs vary (cann-25.x, custom ASCEND_HOME_PATH).  Fall back to
     * version-independent globs when the environment was not sourced. */
    const char *homes[] = {getenv("ASCEND_HOME_PATH"), "/usr/local/Ascend", NULL};
    const char *rel[] = {
        "aarch64-linux/lib64/libascendcl.so",
        "aarch64-linux/lib/libascendcl.so",
        "x86_64-linux/lib64/libascendcl.so",
        "x86_64-linux/lib/libascendcl.so",
        "lib64/libascendcl.so",
        "lib/libascendcl.so",
        NULL};
    for (int i = 0; homes[i]; i++) {
        if (!homes[i] || !homes[i][0])
            continue;
        for (int r = 0; rel[r]; r++) {
            char pat[512];
            if (!strcmp(homes[i], "/usr/local/Ascend"))
                snprintf(pat, sizeof(pat), "/usr/local/Ascend/cann-*/%s", rel[r]);
            else
                snprintf(pat, sizeof(pat), "%s/%s", homes[i], rel[r]);
            glob_t g;
            if (glob(pat, 0, NULL, &g) != 0) {
                globfree(&g);
                continue;
            }
            for (size_t j = 0; j < g.gl_pathc; j++) {
                h = dlopen(g.gl_pathv[j], RTLD_NOW | RTLD_GLOBAL);
                if (h) {
                    globfree(&g);
                    return h;
                }
            }
            globfree(&g);
        }
    }
    return NULL;
}

static int ascend_bind_syms(void) {
    g_lib_acl = try_dl_acl();
    if (!g_lib_acl)
        return -1;
#define S(fn) do { fn = (void *)sym(g_lib_acl, #fn); if (!fn) return -1; } while (0)
    S(aclInit);
    S(aclrtSetDevice);
    S(aclrtMalloc);
    S(aclrtFree);
    S(aclrtMemcpy);
#undef S
    aclFinalize = (void *)sym(g_lib_acl, "aclFinalize");
    aclrtResetDevice = (void *)sym(g_lib_acl, "aclrtResetDevice");
    aclrtGetDeviceCount = (void *)sym(g_lib_acl, "aclrtGetDeviceCount");
    aclrtMallocHost = (void *)sym(g_lib_acl, "aclrtMallocHost");
    aclrtFreeHost = (void *)sym(g_lib_acl, "aclrtFreeHost");
    aclrtCreateStream = (void *)sym(g_lib_acl, "aclrtCreateStream");
    aclrtDestroyStream = (void *)sym(g_lib_acl, "aclrtDestroyStream");
    aclrtSynchronizeStream = (void *)sym(g_lib_acl, "aclrtSynchronizeStream");
    aclrtSynchronizeDevice = (void *)sym(g_lib_acl, "aclrtSynchronizeDevice");
    aclrtMemcpyAsync = (void *)sym(g_lib_acl, "aclrtMemcpyAsync");
    g_lib_nnop = try_dl_named("libnnopbase.so");
    g_lib_opapi = try_dl_named("libopapi_math.so");
    if (!g_lib_opapi)
        g_lib_opapi = try_dl_named("libopapi.so");
    aclCreateTensor = (void *)sym(g_lib_acl, "aclCreateTensor");
    if (!aclCreateTensor && g_lib_opapi)
        aclCreateTensor = (void *)sym(g_lib_opapi, "aclCreateTensor");
    aclDestroyTensor = (void *)sym(g_lib_acl, "aclDestroyTensor");
    if (!aclDestroyTensor && g_lib_opapi)
        aclDestroyTensor = (void *)sym(g_lib_opapi, "aclDestroyTensor");
    aclCreateScalar = (void *)sym(g_lib_acl, "aclCreateScalar");
    if (!aclCreateScalar && g_lib_opapi)
        aclCreateScalar = (void *)sym(g_lib_opapi, "aclCreateScalar");
    aclDestroyScalar = (void *)sym(g_lib_acl, "aclDestroyScalar");
    if (!aclDestroyScalar && g_lib_opapi)
        aclDestroyScalar = (void *)sym(g_lib_opapi, "aclDestroyScalar");
    if (g_lib_opapi) {
        aclnnAddGetWorkspaceSize = (void *)sym(g_lib_opapi, "aclnnAddGetWorkspaceSize");
        aclnnAdd = (void *)sym(g_lib_opapi, "aclnnAdd");
    }
    if (!aclnnAddGetWorkspaceSize)
        aclnnAddGetWorkspaceSize = (void *)sym(g_lib_acl, "aclnnAddGetWorkspaceSize");
    if (!aclnnAdd)
        aclnnAdd = (void *)sym(g_lib_acl, "aclnnAdd");
    /* One-shot executors are released after aclnnAdd; opt into reuse. The
     * symbol lives in libnnopbase.so on CANN 8.2. */
    if (g_lib_nnop) {
        aclSetAclOpExecutorRepeatable = (void *)sym(g_lib_nnop, "aclSetAclOpExecutorRepeatable");
        aclDestroyAclOpExecutor = (void *)sym(g_lib_nnop, "aclDestroyAclOpExecutor");
    }
    if (!aclSetAclOpExecutorRepeatable && g_lib_opapi)
        aclSetAclOpExecutorRepeatable = (void *)sym(g_lib_opapi, "aclSetAclOpExecutorRepeatable");
    if (!aclSetAclOpExecutorRepeatable && g_lib_acl)
        aclSetAclOpExecutorRepeatable = (void *)sym(g_lib_acl, "aclSetAclOpExecutorRepeatable");
    aclmdlRICaptureBegin = (void *)sym(g_lib_acl, "aclmdlRICaptureBegin");
    aclmdlRICaptureEnd = (void *)sym(g_lib_acl, "aclmdlRICaptureEnd");
    aclmdlRIExecuteAsync = (void *)sym(g_lib_acl, "aclmdlRIExecuteAsync");
    aclmdlRIDestroy = (void *)sym(g_lib_acl, "aclmdlRIDestroy");
    return 0;
}

static int ppu_bind_syms(void) {
    /* fast path: known sonames, then version-agnostic glob */
    static const char *names[] = {
        "libhggcrt.so.13", "libhggcrt.13.0.so", "libhggcrt.so", "libhggcrt.so.1", NULL};
    for (int i = 0; names[i]; i++) {
        g_lib_ppu = try_dl_ppu_named(names[i]);
        if (g_lib_ppu)
            break;
    }
    if (!g_lib_ppu)
        g_lib_ppu = try_dl_ppu_glob();
    if (!g_lib_ppu)
        return -1;
    hggcMemcpy = (void *)sym(g_lib_ppu, "hggcMemcpy");
    if (!hggcMemcpy)
        return -1;
    hggcMemcpyAsync = (void *)sym(g_lib_ppu, "hggcMemcpyAsync");
    hggcMalloc = (void *)sym(g_lib_ppu, "hggcMalloc");
    hggcFree = (void *)sym(g_lib_ppu, "hggcFree");
    hggcSetDevice = (void *)sym(g_lib_ppu, "hggcSetDevice");
    if (!hggcSetDevice)
        return -1;
    hggcDeviceSynchronize = (void *)sym(g_lib_ppu, "hggcDeviceSynchronize");
    hggcGetErrorString = (void *)sym(g_lib_ppu, "hggcGetErrorString");
    hggcGetLastError = (void *)sym(g_lib_ppu, "hggcGetLastError");
    hggcStreamCreate = (void *)sym(g_lib_ppu, "hggcStreamCreate");
    hggcStreamDestroy = (void *)sym(g_lib_ppu, "hggcStreamDestroy");
    hggcStreamSynchronize = (void *)sym(g_lib_ppu, "hggcStreamSynchronize");
    hggcStreamBeginCapture = (void *)sym(g_lib_ppu, "hggcStreamBeginCapture");
    hggcStreamEndCapture = (void *)sym(g_lib_ppu, "hggcStreamEndCapture");
    hggcGraphInstantiate = (void *)sym(g_lib_ppu, "hggcGraphInstantiate");
    hggcGraphInstantiateWithParams = (void *)sym(g_lib_ppu, "hggcGraphInstantiateWithParams");
    hggcGraphLaunch = (void *)sym(g_lib_ppu, "hggcGraphLaunch");
    hggcGraphExecDestroy = (void *)sym(g_lib_ppu, "hggcGraphExecDestroy");
    hggcGraphDestroy = (void *)sym(g_lib_ppu, "hggcGraphDestroy");
    /* Pinned host memory: hggcMallocHost(void**,size_t) is confirmed by the
     * PPU SDK. hggcHostAlloc has a third `flags` argument, so it must not be
     * bound as a 2-arg function. */
    hggc_host_alloc = (void *)sym(g_lib_ppu, "hggcMallocHost");
    if (!hggc_host_alloc)
        hggc_host_alloc = (void *)sym(g_lib_ppu, "hggcHostMalloc");
    hggc_host_alloc_flags = (void *)sym(g_lib_ppu, "hggcHostAlloc");
    hggc_host_free = (void *)sym(g_lib_ppu, "hggcFreeHost");
    if (!hggc_host_free)
        hggc_host_free = (void *)sym(g_lib_ppu, "hggcHostFree");
    return 0;
}

/* ppu-smi prints each card as a "| <id>  Name ..." header line followed by a
 * "| ... | <used>MiB / <total>MiB ... | <util%> ..." line. */
static int ppu_probe(struct cand *out, int maxn, int want_id, char *log, size_t logn) {
    if (!cmd_exists("ppu-smi")) {
        snprintf(log, logn, "ppu: ppu-smi not found");
        return 0;
    }
    char buf[32768];
    if (run_cmd("ppu-smi 2>/dev/null", buf, sizeof(buf)) != 0 || !buf[0]) {
        snprintf(log, logn, "ppu: ppu-smi returned nothing");
        return 0;
    }

    struct cand tmp[32];
    memset(tmp, 0, sizeof(tmp));
    for (int i = 0; i < 32; i++) {
        tmp[i].util = -1;
        tmp[i].mem_used_mb = -1;
        tmp[i].mem_total_mb = -1;
    }
    int nfound = 0, cur = -1, in_procs = 0;

    const char *p = buf;
    while (p && *p) {
        char line[512];
        const char *nl = strchr(p, '\n');
        size_t len = nl ? (size_t)(nl - p) : strlen(p);
        if (len >= sizeof(line))
            len = sizeof(line) - 1;
        memcpy(line, p, len);
        line[len] = 0;
        p = nl ? nl + 1 : NULL;

        const char *bar = strchr(line, '|');
        if (!bar)
            continue;
        if (strstr(line, "PPU-SMI") || strstr(line, "PPU  Name") || strstr(line, "Fan  Temp"))
            continue;
        if (strstr(line, "Processes")) {
            in_procs = 1;
            continue;
        }
        if (strstr(line, "PPU    GI"))
            continue;

        const char *q = bar + 1;
        while (*q == ' ')
            q++;

        if (in_procs) {
            /* process row: "| <id>  ..." or "No running processes" */
            if (*q >= '0' && *q <= '9') {
                int id = atoi(q);
                if (id >= 0 && id < 32)
                    tmp[id].nprocs++;
            } else if (strcasestr(line, "No running processes")) {
                for (int i = 0; i < nfound; i++)
                    tmp[i].nprocs = 0;
            }
            continue;
        }

        if (*q >= '0' && *q <= '9') {
            int id = atoi(q);
            if (id >= 0 && id < 32) {
                tmp[id].kind = DEV_PPU;
                tmp[id].id = id;
                if (id + 1 > nfound)
                    nfound = id + 1;
                cur = id;
            }
            continue;
        }

        if (cur >= 0 && cur < 32 && strstr(line, "MiB") && strstr(line, "%")) {
            const char *b2 = strchr(bar + 1, '|');
            const char *b3 = b2 ? strchr(b2 + 1, '|') : NULL;
            if (b2 && b3) {
                double used = 0, total = 0, util = 0;
                if (sscanf(b2 + 1, " %lfMiB / %lfMiB", &used, &total) == 2) {
                    tmp[cur].mem_used_mb = used;
                    tmp[cur].mem_total_mb = total;
                }
                if (sscanf(b3 + 1, " %lf%%", &util) == 1)
                    tmp[cur].util = util;
            }
            continue;
        }
    }

    int n = 0;
    for (int i = 0; i < nfound && n < maxn; i++) {
        if (tmp[i].kind != DEV_PPU)
            continue;
        if (want_id >= 0 && i != want_id)
            continue;
        out[n] = tmp[i];
        out[n].idle = cand_is_idle(&out[n]);
        snprintf(out[n].note, sizeof(out[n].note),
                 "ppu dev%d util=%.0f%% mem=%.0f/%.0fMB procs=%d %s",
                 out[n].id, out[n].util, out[n].mem_used_mb, out[n].mem_total_mb,
                 out[n].nprocs, out[n].idle ? "idle" : "busy");
        n++;
    }
    snprintf(log, logn, "ppu: %d PPU(s) from ppu-smi", n);
    return n;
}

static const char *kPtx =
    ".version 6.4\n"
    ".target sm_60\n"
    ".address_size 64\n"
    ".visible .entry host_bench_add(\n"
    "\t.param .u64 _a,\n"
    "\t.param .u64 _b,\n"
    "\t.param .u64 _c,\n"
    "\t.param .u32 _n\n"
    ")\n"
    "{\n"
    "\t.reg .pred %p;\n"
    "\t.reg .u32 %tid, %ntid, %cta, %i, %n;\n"
    "\t.reg .u64 %a, %b, %c, %off, %pa, %pb, %pc;\n"
    "\t.reg .f32 %x, %y, %z;\n"
    "\tld.param.u32 %n, [_n];\n"
    "\tmov.u32 %tid, %tid.x;\n"
    "\tmov.u32 %ntid, %ntid.x;\n"
    "\tmov.u32 %cta, %ctaid.x;\n"
    "\tmad.lo.u32 %i, %cta, %ntid, %tid;\n"
    "\tsetp.ge.u32 %p, %i, %n;\n"
    "\t@%p ret;\n"
    "\tld.param.u64 %a, [_a];\n"
    "\tld.param.u64 %b, [_b];\n"
    "\tld.param.u64 %c, [_c];\n"
    "\tmul.wide.u32 %off, %i, 4;\n"
    "\tadd.u64 %pa, %a, %off;\n"
    "\tadd.u64 %pb, %b, %off;\n"
    "\tadd.u64 %pc, %c, %off;\n"
    "\tld.global.f32 %x, [%pa];\n"
    "\tld.global.f32 %y, [%pb];\n"
    "\tadd.f32 %z, %x, %y;\n"
    "\tst.global.f32 [%pc], %z;\n"
    "\tret;\n"
    "}\n";

static int cuda_prepare_launch(void) {
    if (g_cufn)
        return 0;
    if (!cuInit || !cuModuleLoadData || !cuModuleGetFunction || !cuLaunchKernel)
        return -1;
    if (cuInit(0) != CUDA_SUCCESS)
        return -1;
    if (cuDevicePrimaryCtxRetain && cuCtxSetCurrent) {
        if (cuDevicePrimaryCtxRetain(&g_cuctx, g_id) != CUDA_SUCCESS)
            return -1;
        if (cuCtxSetCurrent(g_cuctx) != CUDA_SUCCESS)
            return -1;
    } else if (cuCtxGetCurrent) {
        if (cuCtxGetCurrent(&g_cuctx) != CUDA_SUCCESS || !g_cuctx)
            return -1;
    }
    if (cuModuleLoadData(&g_cumod, kPtx) != CUDA_SUCCESS)
        return -1;
    if (cuModuleGetFunction(&g_cufn, g_cumod, "host_bench_add") != CUDA_SUCCESS)
        return -1;
    return 0;
}

static int ascend_prepare_launch(void) {
    if (!aclCreateTensor || !aclCreateScalar || !aclnnAddGetWorkspaceSize || !aclnnAdd) {
        fprintf(stderr,
                "[warn] CANN aclnnAdd unavailable; D2D copy fallback needs "
                "--allow-copy-fallback (aclnnAdd=%p GetWorkspaceSize=%p)\n",
                (void *)aclnnAdd, (void *)aclnnAddGetWorkspaceSize);
        g_ascend_launch_memcpy = 1;
        return 0;
    }
    int64_t dims[1] = {LAUNCH_N};
    int64_t strides[1] = {1};
    g_t_self = aclCreateTensor(dims, 1, ACL_FLOAT, strides, 0, ACL_FORMAT_ND,
                               dims, 1, g_launch_a);
    g_t_other = aclCreateTensor(dims, 1, ACL_FLOAT, strides, 0, ACL_FORMAT_ND,
                                dims, 1, g_launch_b);
    g_t_out = aclCreateTensor(dims, 1, ACL_FLOAT, strides, 0, ACL_FORMAT_ND,
                              dims, 1, g_launch_c);
    float alpha = 1.0f;
    g_alpha = aclCreateScalar(&alpha, ACL_FLOAT);
    if (!g_t_self || !g_t_other || !g_t_out || !g_alpha) {
        fprintf(stderr, "[warn] aclCreateTensor/Scalar failed; D2D copy fallback needs --allow-copy-fallback\n");
        g_ascend_launch_memcpy = 1;
        return 0;
    }
    uint64_t ws = 0;
    void *executor = NULL;
    int rc = aclnnAddGetWorkspaceSize(g_t_self, g_t_other, g_alpha, g_t_out, &ws, &executor);
    if (rc != ACL_SUCCESS) {
        fprintf(stderr, "[warn] aclnnAddGetWorkspaceSize rc=%d; D2D copy fallback needs --allow-copy-fallback\n", rc);
        g_ascend_launch_memcpy = 1;
        return 0;
    }
    if (!aclSetAclOpExecutorRepeatable ||
        aclSetAclOpExecutorRepeatable(executor) != 0) {
        fprintf(stderr, "[warn] aclSetAclOpExecutorRepeatable unavailable; "
                        "cannot reuse executor for launch\n");
        g_ascend_launch_memcpy = 1;
        return 0;
    }
    if (ws > 0 && ws > g_ws_cap) {
        if (g_workspace)
            device_free(g_workspace);
        g_workspace = NULL;
        if (device_malloc(&g_workspace, (size_t)ws) != 0)
            return -1;
        g_ws_cap = ws;
    }
    /* Cache the executor + workspace size: the timed loop then calls only the
     * execute phase, matching CUDA/PPU's one-host-call dispatch. */
    g_launch_ws = ws;
    g_launch_executor = executor;
    rc = aclnnAdd(g_workspace, g_launch_ws, g_launch_executor, g_stream);
    if (rc != ACL_SUCCESS) {
        fprintf(stderr, "[warn] aclnnAdd rc=%d; D2D copy fallback needs --allow-copy-fallback\n", rc);
        g_ascend_launch_memcpy = 1;
        g_launch_executor = NULL;
        return 0;
    }
    return 0;
}

int device_malloc(void **p, size_t n) {
    if (!p)
        return -1;
    *p = NULL;
    if (g_kind == DEV_CUDA)
        return cudaMalloc(p, n) == CUDA_SUCCESS ? 0 : -1;
    if (g_kind == DEV_ASCEND)
        return aclrtMalloc(p, n, ACL_HUGE_FIRST) == ACL_SUCCESS ? 0 : -1;
    if (g_kind == DEV_XPU)
        return xpu_do_malloc(p, n);
    if (g_kind == DEV_PPU)
        return (hggcMalloc && hggcMalloc(p, n) == 0) ? 0 : -1;
    return -1;
}

int device_free(void *p) {
    if (!p)
        return 0;
    if (g_kind == DEV_CUDA)
        return cudaFree(p) == CUDA_SUCCESS ? 0 : -1;
    if (g_kind == DEV_ASCEND)
        return aclrtFree(p) == ACL_SUCCESS ? 0 : -1;
    if (g_kind == DEV_XPU)
        return xpu_do_free(p);
    if (g_kind == DEV_PPU)
        return (hggcFree && hggcFree(p) == 0) ? 0 : -1;
    return -1;
}

int device_host_alloc(void **p, size_t n, int *pinned) {
    if (!p)
        return -1;
    *p = NULL;
    if (pinned)
        *pinned = 0;
    if (g_kind == DEV_CUDA && cudaMallocHost && cudaMallocHost(p, n) == CUDA_SUCCESS) {
        if (pinned)
            *pinned = 1;
        return 0;
    }
    if (g_kind == DEV_ASCEND && aclrtMallocHost && aclrtMallocHost(p, n) == ACL_SUCCESS) {
        if (pinned)
            *pinned = 1;
        return 0;
    }
    if (g_kind == DEV_XPU && g_xpu_flavor == XPU_FLAVOR_INTEL && zeMemAllocHost) {
        struct ze_mem_desc d = {ZE_STYPE_HOST_MEM_DESC, 0, NULL, 0, 0};
        if (zeMemAllocHost(g_ze_ctx, &d, n, 1, p) == ZE_SUCCESS) {
            if (pinned)
                *pinned = 1;
            return 0;
        }
    }
    if (g_kind == DEV_XPU && xpu_host_alloc && xpu_host_alloc(p, (uint64_t)n) == 0) {
        if (pinned)
            *pinned = 1;
        return 0;
    }
    if (g_kind == DEV_PPU) {
        if (hggc_host_alloc && hggc_host_alloc(p, n) == 0) {
            if (pinned)
                *pinned = 1;
            return 0;
        }
        if (hggc_host_alloc_flags && hggc_host_alloc_flags(p, n, 0) == 0) {
            if (pinned)
                *pinned = 1;
            return 0;
        }
    }
    *p = malloc(n);
    return *p ? 0 : -1;
}

void device_host_free(void *p, int pinned) {
    if (!p)
        return;
    /* Pinned allocations must go back to the runtime that produced them. If a
     * matching free symbol is missing, leak instead of calling free() on it. */
    if (pinned && g_kind == DEV_CUDA) {
        if (cudaFreeHost)
            cudaFreeHost(p);
        return;
    }
    if (pinned && g_kind == DEV_ASCEND) {
        if (aclrtFreeHost)
            aclrtFreeHost(p);
        return;
    }
    if (pinned && g_kind == DEV_XPU) {
        if (g_xpu_flavor == XPU_FLAVOR_INTEL) {
            if (zeMemFree)
                zeMemFree(g_ze_ctx, p);
        } else if (xpu_host_free) {
            xpu_host_free(p);
        }
        return;
    }
    if (pinned && g_kind == DEV_PPU) {
        if (hggc_host_free)
            hggc_host_free(p);
        return;
    }
    free(p);
}

int device_h2d(void *d, const void *h, size_t n) {
    if (g_kind == DEV_CUDA)
        return cudaMemcpy(d, h, n, CUDA_H2D) == CUDA_SUCCESS ? 0 : -1;
    if (g_kind == DEV_ASCEND)
        return aclrtMemcpy(d, n, h, n, ACL_H2D) == ACL_SUCCESS ? 0 : -1;
    if (g_kind == DEV_XPU)
        return xpu_do_copy(d, h, n, g_xpu_h2d);
    if (g_kind == DEV_PPU)
        return hggcMemcpy(d, h, n, PPU_H2D) == 0 ? 0 : -1;
    return -1;
}

int device_d2h(void *h, const void *d, size_t n) {
    if (g_kind == DEV_CUDA)
        return cudaMemcpy(h, d, n, CUDA_D2H) == CUDA_SUCCESS ? 0 : -1;
    if (g_kind == DEV_ASCEND)
        return aclrtMemcpy(h, n, d, n, ACL_D2H) == ACL_SUCCESS ? 0 : -1;
    if (g_kind == DEV_XPU)
        return xpu_do_copy(h, d, n, g_xpu_d2h);
    if (g_kind == DEV_PPU)
        return hggcMemcpy(h, d, n, PPU_D2H) == 0 ? 0 : -1;
    return -1;
}

int device_sync(void) {
    int rc = -1;
    if (g_kind == DEV_CUDA) {
        if (cudaStreamSynchronize && g_stream)
            rc = cudaStreamSynchronize(g_stream) == CUDA_SUCCESS ? 0 : -1;
        else if (cudaDeviceSynchronize)
            rc = cudaDeviceSynchronize() == CUDA_SUCCESS ? 0 : -1;
    } else if (g_kind == DEV_ASCEND) {
        if (aclrtSynchronizeStream && g_stream)
            rc = aclrtSynchronizeStream(g_stream) == ACL_SUCCESS ? 0 : -1;
        else if (aclrtSynchronizeDevice)
            rc = aclrtSynchronizeDevice() == ACL_SUCCESS ? 0 : -1;
    } else if (g_kind == DEV_XPU) {
        rc = xpu_do_wait();
    } else if (g_kind == DEV_PPU) {
        /* Never assume async work completed. If no sync symbol exists and async
         * copies were actually issued, fail instead of reporting enqueue time. */
        if (hggcStreamSynchronize && g_stream)
            rc = hggcStreamSynchronize(g_stream) == 0 ? 0 : -1;
        else if (hggcDeviceSynchronize)
            rc = hggcDeviceSynchronize() == 0 ? 0 : -1;
        else if (!g_ppu_async_pending)
            rc = 0; /* only synchronous hggcMemcpy was used */
        else
            rc = -1;
        if (rc == 0)
            g_ppu_async_pending = 0;
    }
    /* Only wait on the provider when it actually has an add in flight; calling
     * it after a plain dispatch would add vendor-wide sync overhead to a
     * microsecond-scale dispatch measurement. */
    if (rc == 0 && g_add_ready && g_add_pending && hb_add_sync) {
        rc = hb_add_sync() == 0 ? 0 : -1;
        if (rc == 0)
            g_add_pending = 0;
    }
    return rc;
}

/* Optional out-of-tree Add provider. 1 = ready, 0 = not configured,
 * -1 = configured but broken (g_last_err says why). */
static int add_provider_try(void) {
    if (g_add_ready)
        return 1;
    if (g_add_failed)
        return -1;
    if (g_add_checked)
        return 0;
    g_add_checked = 1;
    const char *path = getenv("HOST_CPU_BENCH_ADD_LIB");
    if (!path || !path[0])
        return 0;
    g_add_lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!g_add_lib) {
        set_last_err("HOST_CPU_BENCH_ADD_LIB: dlopen failed (Add provider)");
        g_add_failed = 1;
        return -1;
    }
    hb_add_setup = (void *)sym(g_add_lib, "hb_add_setup");
    hb_add_enqueue = (void *)sym(g_add_lib, "hb_add_enqueue");
    hb_add_sync = (void *)sym(g_add_lib, "hb_add_sync");
    hb_add_teardown = (void *)sym(g_add_lib, "hb_add_teardown");
    if (!hb_add_setup || !hb_add_enqueue || !hb_add_sync) {
        set_last_err("HOST_CPU_BENCH_ADD_LIB: missing hb_add_setup/hb_add_enqueue/hb_add_sync");
        g_add_failed = 1;
        return -1;
    }
    struct hb_add_env env;
    memset(&env, 0, sizeof(env));
    env.abi = HOST_BENCH_ADD_ABI;
    env.backend = device_backend_name();
    env.device_id = g_id;
    env.stream = g_stream;
    if (g_kind == DEV_XPU && g_xpu_flavor == XPU_FLAVOR_INTEL) {
        env.context = g_ze_ctx;
        env.device = g_ze_dev;
    }
    if (hb_add_setup(&env) != 0) {
        set_last_err("HOST_CPU_BENCH_ADD_LIB: hb_add_setup failed");
        g_add_failed = 1;
        return -1;
    }
    g_add_ready = 1;
    return 1;
}

int device_launch_once(void) {
    if (!g_launch_ready)
        return -1;
    if (g_add_ready) {
        if (hb_add_enqueue(g_launch_a, g_launch_b, g_launch_c, LAUNCH_N) != 0)
            return -1;
        g_add_pending = 1;
        return 0;
    }
    if (g_kind == DEV_CUDA) {
        g_cuda_n = (unsigned)LAUNCH_N;
        void *args[] = {&g_launch_a, &g_launch_b, &g_launch_c, &g_cuda_n};
        void *stream = g_stream ? g_stream : NULL;
        if (cuLaunchKernel(g_cufn, 1, 1, 1, LAUNCH_N, 1, 1, 0, stream, args, NULL) != CUDA_SUCCESS)
            return -1;
        return 0;
    }
    if (g_kind == DEV_ASCEND) {
        if (g_ascend_launch_memcpy) {
            size_t n = (size_t)LAUNCH_N * sizeof(float);
            return aclrtMemcpyAsync(g_launch_c, n, g_launch_a, n, ACL_D2D, g_stream) == ACL_SUCCESS
                       ? 0
                       : -1;
        }
        if (!g_launch_executor)
            return -1;
        int rc = aclnnAdd(g_workspace, g_launch_ws, g_launch_executor, g_stream);
        if (rc != ACL_SUCCESS) {
            fprintf(stderr, "[warn] aclnnAdd (cached executor) rc=%d\n", rc);
            return -1;
        }
        return 0;
    }
    if (g_kind == DEV_XPU)
        return xpu_do_copy_async(g_launch_c, g_launch_a, (size_t)LAUNCH_N * sizeof(float), g_xpu_d2d);
    if (g_kind == DEV_PPU) {
        size_t n = (size_t)LAUNCH_N * sizeof(float);
        if (hggcMemcpyAsync) {
            if (hggcMemcpyAsync(g_launch_c, g_launch_a, n, PPU_D2D, g_stream) != 0)
                return -1;
            g_ppu_async_pending = 1;
            return 0;
        }
        return hggcMemcpy(g_launch_c, g_launch_a, n, PPU_D2D) == 0 ? 0 : -1;
    }
    return -1;
}

int device_prepare_launch(void) {
    if (g_launch_ready)
        return 0;
    g_last_err[0] = 0;
    size_t bytes = (size_t)LAUNCH_N * sizeof(float);
    if (!g_launch_a && device_malloc(&g_launch_a, bytes) != 0) {
        set_last_err("launch device alloc failed");
        return -1;
    }
    if (!g_launch_b && device_malloc(&g_launch_b, bytes) != 0) {
        set_last_err("launch device alloc failed");
        return -1;
    }
    if (!g_launch_c && device_malloc(&g_launch_c, bytes) != 0) {
        set_last_err("launch device alloc failed");
        return -1;
    }
    float *tmp = NULL;
    int pin = 0;
    if (device_host_alloc((void **)&tmp, bytes, &pin) != 0) {
        set_last_err("launch host alloc failed");
        return -1;
    }
    for (int i = 0; i < LAUNCH_N; i++)
        tmp[i] = (float)(i + 1);
    int seed = device_h2d(g_launch_a, tmp, bytes) != 0 ||
               device_h2d(g_launch_b, tmp, bytes) != 0;
    device_host_free(tmp, pin);
    if (seed) {
        set_last_err("launch seed H2D failed");
        return -1;
    }

    /* Make the CUDA primary context current before any provider runs too. */
    if (g_kind == DEV_CUDA && cuda_prepare_launch() != 0) {
        set_last_err("CUDA PTX JIT failed for the Add kernel");
        return -1;
    }

    int prov = add_provider_try();
    if (prov < 0)
        return -1;
    if (prov > 0) {
        g_launch_method = "add";
    } else if (g_kind == DEV_CUDA) {
        g_launch_method = "add";
    } else if (g_kind == DEV_ASCEND) {
        if (ascend_prepare_launch() != 0) {
            set_last_err("Ascend launch prepare failed (aclnnAdd/workspace)");
            return -1;
        }
        if (g_ascend_launch_memcpy) {
            if (!g_allow_copy_fallback) {
                set_last_err("aclnnAdd unavailable on this CANN; pass --allow-copy-fallback "
                             "to measure the D2D copy path instead (method=copy)");
                return -1;
            }
            if (!aclrtMemcpyAsync) {
                set_last_err("aclrtMemcpyAsync unavailable; cannot measure the async copy path");
                return -1;
            }
            g_launch_method = "copy";
        } else {
            g_launch_method = "add";
        }
    } else if (g_kind == DEV_XPU || g_kind == DEV_PPU) {
        if (!g_allow_copy_fallback) {
            set_last_err("no Add kernel wired for this backend; set "
                         "HOST_CPU_BENCH_ADD_LIB=<provider.so> or pass "
                         "--allow-copy-fallback (method=copy)");
            return -1;
        }
        if (g_kind == DEV_PPU && !hggcMemcpyAsync) {
            set_last_err("hggcMemcpyAsync unavailable; cannot measure the async copy path");
            return -1;
        }
        g_launch_method = "copy";
    } else {
        set_last_err("unknown device backend");
        return -1;
    }
    g_launch_ready = 1;
    if (device_launch_once() != 0) {
        g_launch_ready = 0;
        set_last_err("first launch dispatch failed");
        return -1;
    }
    if (device_sync() != 0) {
        g_launch_ready = 0;
        set_last_err("launch sync failed (no usable device sync API?)");
        return -1;
    }
    return 0;
}

static int ascend_prepare_operator(size_t nelem) {
    if (!aclCreateTensor || !aclCreateScalar || !aclnnAddGetWorkspaceSize || !aclnnAdd) {
        fprintf(stderr, "[warn] CANN aclnnAdd unavailable; D2D copy fallback needs --allow-copy-fallback\n");
        g_ascend_op_memcpy = 1;
        return 0;
    }
    if (g_op_t_self && aclDestroyTensor)
        aclDestroyTensor(g_op_t_self);
    if (g_op_t_other && aclDestroyTensor)
        aclDestroyTensor(g_op_t_other);
    if (g_op_t_out && aclDestroyTensor)
        aclDestroyTensor(g_op_t_out);
    g_op_t_self = g_op_t_other = g_op_t_out = NULL;
    int64_t dims[1] = {(int64_t)nelem};
    int64_t strides[1] = {1};
    g_op_t_self = aclCreateTensor(dims, 1, ACL_FLOAT, strides, 0, ACL_FORMAT_ND,
                                  dims, 1, g_op_a);
    g_op_t_other = aclCreateTensor(dims, 1, ACL_FLOAT, strides, 0, ACL_FORMAT_ND,
                                   dims, 1, g_op_b);
    g_op_t_out = aclCreateTensor(dims, 1, ACL_FLOAT, strides, 0, ACL_FORMAT_ND,
                                 dims, 1, g_op_c);
    if (!g_alpha) {
        float alpha = 1.0f;
        g_alpha = aclCreateScalar(&alpha, ACL_FLOAT);
    }
    if (!g_op_t_self || !g_op_t_other || !g_op_t_out || !g_alpha) {
        fprintf(stderr, "[warn] aclCreateTensor/Scalar failed; D2D copy fallback needs --allow-copy-fallback\n");
        g_ascend_op_memcpy = 1;
        return 0;
    }
    uint64_t ws = 0;
    void *executor = NULL;
    int rc = aclnnAddGetWorkspaceSize(g_op_t_self, g_op_t_other, g_alpha, g_op_t_out,
                                      &ws, &executor);
    if (rc != ACL_SUCCESS) {
        fprintf(stderr, "[warn] aclnnAddGetWorkspaceSize rc=%d; D2D copy fallback needs --allow-copy-fallback\n", rc);
        g_ascend_op_memcpy = 1;
        return 0;
    }
    if (!aclSetAclOpExecutorRepeatable ||
        aclSetAclOpExecutorRepeatable(executor) != 0) {
        fprintf(stderr, "[warn] aclSetAclOpExecutorRepeatable unavailable; "
                        "cannot reuse executor for operator\n");
        g_ascend_op_memcpy = 1;
        return 0;
    }
    if (ws > g_ws_cap) {
        if (g_workspace)
            device_free(g_workspace);
        g_workspace = NULL;
        g_ws_cap = 0;
        if (ws > 0 && device_malloc(&g_workspace, (size_t)ws) != 0)
            return -1;
        g_ws_cap = ws;
    }
    /* Cache for the timed loop; see ascend_prepare_launch. */
    g_op_ws = ws;
    g_op_executor = executor;
    rc = aclnnAdd(g_workspace, g_op_ws, g_op_executor, g_stream);
    if (rc != ACL_SUCCESS) {
        fprintf(stderr, "[warn] aclnnAdd rc=%d; D2D copy fallback needs --allow-copy-fallback\n", rc);
        g_ascend_op_memcpy = 1;
        g_op_executor = NULL;
        return 0;
    }
    return 0;
}

int device_prepare_operator(size_t nelem) {
    if (nelem < 1)
        return -1;
    if (g_op_ready && g_op_nelem == nelem)
        return 0;
    g_last_err[0] = 0;
    if (g_op_a) {
        device_free(g_op_a);
        device_free(g_op_b);
        device_free(g_op_c);
        g_op_a = g_op_b = g_op_c = NULL;
    }
    g_op_ready = 0;
    g_op_nelem = nelem;
    size_t bytes = nelem * sizeof(float);
    if (device_malloc(&g_op_a, bytes) != 0 ||
        device_malloc(&g_op_b, bytes) != 0 ||
        device_malloc(&g_op_c, bytes) != 0) {
        set_last_err("operator device alloc failed");
        return -1;
    }

    /* Make the CUDA primary context current before any provider runs too. */
    if (g_kind == DEV_CUDA && cuda_prepare_launch() != 0) {
        set_last_err("CUDA PTX JIT failed for the Add kernel");
        return -1;
    }

    int prov = add_provider_try();
    if (prov < 0)
        return -1;
    if (prov > 0) {
        g_op_method = "add";
    } else if (g_kind == DEV_CUDA) {
        g_op_method = "add";
    } else if (g_kind == DEV_ASCEND) {
        if (ascend_prepare_operator(nelem) != 0) {
            set_last_err("Ascend operator prepare failed (aclnnAdd/workspace)");
            return -1;
        }
        if (g_ascend_op_memcpy) {
            if (!g_allow_copy_fallback) {
                set_last_err("aclnnAdd unavailable on this CANN; pass --allow-copy-fallback "
                             "to measure the D2D copy path instead (method=copy)");
                return -1;
            }
            if (!aclrtMemcpyAsync) {
                set_last_err("aclrtMemcpyAsync unavailable; cannot measure the async copy path");
                return -1;
            }
            g_op_method = "copy";
        } else {
            g_op_method = "add";
        }
    } else if (g_kind == DEV_XPU || g_kind == DEV_PPU) {
        if (!g_allow_copy_fallback) {
            set_last_err("no Add kernel wired for this backend; set "
                         "HOST_CPU_BENCH_ADD_LIB=<provider.so> or pass "
                         "--allow-copy-fallback (method=copy)");
            return -1;
        }
        if (g_kind == DEV_PPU && !hggcMemcpyAsync) {
            set_last_err("hggcMemcpyAsync unavailable; cannot measure the async copy path");
            return -1;
        }
        g_op_method = "copy";
    } else {
        set_last_err("unknown device backend");
        return -1;
    }
    g_op_ready = 1;
    if (device_operator_once() != 0 || device_sync() != 0) {
        g_op_ready = 0;
        set_last_err("first operator dispatch failed");
        return -1;
    }
    return 0;
}

int device_operator_once(void) {
    if (!g_op_ready)
        return -1;
    if (g_add_ready) {
        if (hb_add_enqueue(g_op_a, g_op_b, g_op_c, (unsigned)g_op_nelem) != 0)
            return -1;
        g_add_pending = 1;
        return 0;
    }
    if (g_kind == DEV_CUDA) {
        g_cuda_n = (unsigned)g_op_nelem;
        unsigned block = 256;
        unsigned grid = (g_cuda_n + block - 1) / block;
        if (grid < 1)
            grid = 1;
        void *args[] = {&g_op_a, &g_op_b, &g_op_c, &g_cuda_n};
        void *stream = g_stream ? g_stream : NULL;
        if (cuLaunchKernel(g_cufn, grid, 1, 1, block, 1, 1, 0, stream, args, NULL) != CUDA_SUCCESS)
            return -1;
        return 0;
    }
    if (g_kind == DEV_ASCEND) {
        if (g_ascend_op_memcpy) {
            size_t n = g_op_nelem * sizeof(float);
            return aclrtMemcpyAsync(g_op_c, n, g_op_a, n, ACL_D2D, g_stream) == ACL_SUCCESS ? 0 : -1;
        }
        if (!g_op_executor)
            return -1;
        int rc = aclnnAdd(g_workspace, g_op_ws, g_op_executor, g_stream);
        if (rc != ACL_SUCCESS) {
            fprintf(stderr, "[warn] aclnnAdd (cached executor) rc=%d\n", rc);
            return -1;
        }
        return 0;
    }
    if (g_kind == DEV_XPU)
        return xpu_do_copy_async(g_op_c, g_op_a, g_op_nelem * sizeof(float), g_xpu_d2d);
    if (g_kind == DEV_PPU) {
        size_t n = g_op_nelem * sizeof(float);
        if (hggcMemcpyAsync) {
            if (hggcMemcpyAsync(g_op_c, g_op_a, n, PPU_D2D, g_stream) != 0)
                return -1;
            g_ppu_async_pending = 1;
            return 0;
        }
        return hggcMemcpy(g_op_c, g_op_a, n, PPU_D2D) == 0 ? 0 : -1;
    }
    return -1;
}

int device_operator_roundtrip(const void *ha, const void *hb, void *hc, size_t bytes) {
    if (!g_op_ready || bytes != g_op_nelem * sizeof(float))
        return -1;
    if (device_h2d(g_op_a, ha, bytes) != 0)
        return -1;
    if (device_h2d(g_op_b, hb, bytes) != 0)
        return -1;
    if (device_operator_once() != 0 || device_sync() != 0)
        return -1;
    return device_d2h(hc, g_op_c, bytes) != 0 || device_sync() != 0 ? -1 : 0;
}

/* Aligned dispatch floor: every backend enqueues one native async D2D copy of
 * the same 8 floats and drains with one device_sync(). No kernel, no fallback:
 * if a backend has no async copy there is no comparable number, so prepare
 * fails instead of timing a synchronous memcpy. */
int device_prepare_dispatch(void) {
    if (g_disp_ready)
        return 0;
    g_last_err[0] = 0;
    size_t bytes = (size_t)LAUNCH_N * sizeof(float);
    if (!g_disp_src && device_malloc(&g_disp_src, bytes) != 0) {
        set_last_err("dispatch device alloc failed");
        return -1;
    }
    if (!g_disp_dst && device_malloc(&g_disp_dst, bytes) != 0) {
        set_last_err("dispatch device alloc failed");
        return -1;
    }
    float *tmp = NULL;
    int pin = 0;
    if (device_host_alloc((void **)&tmp, bytes, &pin) != 0) {
        set_last_err("dispatch host alloc failed");
        return -1;
    }
    for (int i = 0; i < LAUNCH_N; i++)
        tmp[i] = (float)(i + 1);
    int seed = device_h2d(g_disp_src, tmp, bytes);
    device_host_free(tmp, pin);
    if (seed != 0 || device_sync() != 0) {
        set_last_err("dispatch seed H2D failed");
        return -1;
    }
    if (g_kind == DEV_CUDA && !cudaMemcpyAsync) {
        set_last_err("cudaMemcpyAsync unavailable; no comparable dispatch path");
        return -1;
    }
    if (g_kind == DEV_ASCEND && !aclrtMemcpyAsync) {
        set_last_err("aclrtMemcpyAsync unavailable; no comparable dispatch path");
        return -1;
    }
    if (g_kind == DEV_PPU && !hggcMemcpyAsync) {
        set_last_err("hggcMemcpyAsync unavailable; no comparable dispatch path");
        return -1;
    }
    if (g_kind != DEV_CUDA && g_kind != DEV_ASCEND && g_kind != DEV_XPU && g_kind != DEV_PPU) {
        set_last_err("unknown device backend");
        return -1;
    }
    g_disp_ready = 1;
    if (device_dispatch_once() != 0 || device_sync() != 0) {
        g_disp_ready = 0;
        set_last_err("first dispatch failed");
        return -1;
    }
    return 0;
}

int device_dispatch_once(void) {
    if (!g_disp_ready)
        return -1;
    size_t n = (size_t)LAUNCH_N * sizeof(float);
    if (g_kind == DEV_CUDA)
        return cudaMemcpyAsync(g_disp_dst, g_disp_src, n, CUDA_D2D, g_stream) == CUDA_SUCCESS ? 0 : -1;
    if (g_kind == DEV_ASCEND)
        return aclrtMemcpyAsync(g_disp_dst, n, g_disp_src, n, ACL_D2D, g_stream) == ACL_SUCCESS ? 0 : -1;
    if (g_kind == DEV_XPU)
        return xpu_do_copy_async(g_disp_dst, g_disp_src, n, g_xpu_d2d);
    if (g_kind == DEV_PPU) {
        if (hggcMemcpyAsync(g_disp_dst, g_disp_src, n, PPU_D2D, g_stream) != 0)
            return -1;
        g_ppu_async_pending = 1;
        return 0;
    }
    return -1;
}

static int open_runtime(int kind, int id, char *err, size_t errn) {
    if (kind == DEV_CUDA) {
        if (cuda_bind_syms() != 0) {
            snprintf(err, errn, "dlopen libcudart/libcuda failed");
            return -1;
        }
        if (cudaSetDevice(id) != CUDA_SUCCESS) {
            snprintf(err, errn, "cudaSetDevice(%d) failed", id);
            return -1;
        }
        if (cudaStreamCreate && cudaStreamCreate(&g_stream) != CUDA_SUCCESS)
            g_stream = NULL;
        return 0;
    }
    if (kind == DEV_ASCEND) {
        if (ascend_bind_syms() != 0) {
            snprintf(err, errn, "dlopen libascendcl failed");
            return -1;
        }
        if (aclInit(NULL) != ACL_SUCCESS) {
            snprintf(err, errn, "aclInit failed");
            return -1;
        }
        if (aclrtSetDevice(id) != ACL_SUCCESS) {
            snprintf(err, errn, "aclrtSetDevice(%d) failed", id);
            return -1;
        }
        if (aclrtCreateStream && aclrtCreateStream(&g_stream) != ACL_SUCCESS)
            g_stream = NULL;
        return 0;
    }
    if (kind == DEV_XPU)
        return xpu_open(g_xpu_flavor, id, err, errn);
    if (kind == DEV_PPU) {
        if (ppu_bind_syms() != 0) {
            snprintf(err, errn, "dlopen libhggcrt.so failed");
            return -1;
        }
        /* Must happen before any hggcMalloc/hggcMemcpy: the probe may have
         * selected a card other than the runtime's default device 0. */
        if (!hggcSetDevice || hggcSetDevice(id) != 0) {
            snprintf(err, errn, "hggcSetDevice(%d) failed", id);
            return -1;
        }
        /* Match CUDA/Ascend: issue async copies/launches on one non-default
         * stream and sync that stream, instead of the legacy default stream. */
        g_stream = NULL;
        if (hggcStreamCreate && hggcStreamCreate(&g_stream) != 0)
            g_stream = NULL;
        return 0;
    }
    snprintf(err, errn, "unknown device kind");
    return -1;
}

static void append_notes(char *dst, size_t n, struct cand *c, int nc) {
    size_t off = strlen(dst);
    for (int i = 0; i < nc && off + 8 < n; i++) {
        int w = snprintf(dst + off, n - off, "%s%s", off && dst[off - 1] != ' ' ? "; " : "", c[i].note);
        if (w < 0)
            break;
        off += (size_t)w;
    }
}

int device_acquire(const char *backend, int device_id, char *err, size_t errn) {
    if (g_ready)
        return 0;
    g_kind = DEV_NONE;
    g_id = -1;
    g_check[0] = 0;
    if (err && errn)
        err[0] = 0;

    int want_cuda = 0, want_asc = 0, want_xpu = 0, want_ppu = 0;
    int xpu_ok = xpu_enabled();
    int show_xpu_state =
        !backend || !backend[0] || !strcmp(backend, "cpu") || !strcmp(backend, "auto") ||
        !strcmp(backend, "cuda") || !strcmp(backend, "gpu");
    if (!backend || !backend[0] || !strcmp(backend, "cpu") || !strcmp(backend, "auto")) {
        want_cuda = 1;
        want_asc = 1;
        want_xpu = xpu_ok;
        want_ppu = 1;
    } else if (!strcmp(backend, "cuda") || !strcmp(backend, "gpu")) {
        want_cuda = 1;
        want_xpu = xpu_ok;
    } else if (!strcmp(backend, "xpu")) {
        if (!xpu_ok) {
            snprintf(err, errn,
                     "XPU support is temporarily disabled; set "
                     "HOST_CPU_BENCH_ENABLE_XPU=1 to re-enable");
            set_check(err);
            return -1;
        }
        want_xpu = 1;
    } else if (!strcmp(backend, "ascend") || !strcmp(backend, "npu"))
        want_asc = 1;
    else if (!strcmp(backend, "ppu"))
        want_ppu = 1;
    else {
        snprintf(err, errn, "unknown --backend %s (use cpu|auto|cuda|gpu|npu|ascend|xpu|ppu)", backend);
        set_check(err);
        return -1;
    }

    struct cand cands[32];
    int nc = 0;
    char logc[192] = {0}, loga[192] = {0}, logx[192] = {0}, logp[192] = {0};
    if (want_cuda)
        nc += cuda_probe(cands + nc, 32 - nc, device_id, logc, sizeof(logc));
    if (want_xpu)
        nc += xpu_probe(cands + nc, 32 - nc, device_id, logx, sizeof(logx));
    else if (show_xpu_state && !xpu_ok)
        snprintf(logx, sizeof(logx), "xpu: disabled (HOST_CPU_BENCH_ENABLE_XPU=1 to enable)");
    if (want_asc)
        nc += ascend_probe(cands + nc, 32 - nc, device_id, loga, sizeof(loga));
    if (want_ppu)
        nc += ppu_probe(cands + nc, 32 - nc, device_id, logp, sizeof(logp));

    char summary[1600];
    summary[0] = 0;
    if (logc[0])
        snprintf(summary + strlen(summary), sizeof(summary) - strlen(summary), "%s", logc);
    if (logx[0])
        snprintf(summary + strlen(summary), sizeof(summary) - strlen(summary),
                 "%s%s", summary[0] ? " | " : "", logx);
    if (loga[0])
        snprintf(summary + strlen(summary), sizeof(summary) - strlen(summary),
                 "%s%s", summary[0] ? " | " : "", loga);
    if (logp[0])
        snprintf(summary + strlen(summary), sizeof(summary) - strlen(summary),
                 "%s%s", summary[0] ? " | " : "", logp);
    append_notes(summary, sizeof(summary), cands, nc);
    set_check(summary);

    struct cand *pick = NULL;
    for (int i = 0; i < nc; i++) {
        if (cands[i].idle) {
            pick = &cands[i];
            break;
        }
    }
    if (!pick) {
        /* Escape hatch for hosts whose vendor SMI cannot report utilization.
         * It is honoured only when exactly one backend was requested, so it can
         * never silently pick the wrong vendor. */
        const char *assume = getenv("HOST_CPU_BENCH_ASSUME_IDLE");
        int wanted = want_cuda + want_xpu + want_asc + want_ppu;
        if (assume && assume[0] && assume[0] != '0' && device_id >= 0 && wanted == 1) {
            static struct cand forced;
            memset(&forced, 0, sizeof(forced));
            forced.kind = want_cuda ? DEV_CUDA : want_xpu ? DEV_XPU : want_asc ? DEV_ASCEND : DEV_PPU;
            forced.id = device_id;
            forced.idle = 1;
            snprintf(forced.note, sizeof(forced.note),
                     "%s dev%d assume-idle (host prechecked)",
                     forced.kind == DEV_CUDA ? "cuda"
                     : forced.kind == DEV_XPU ? "xpu"
                     : forced.kind == DEV_ASCEND ? "ascend"
                                                : "ppu",
                     device_id);
            pick = &forced;
            snprintf(summary + strlen(summary),
                     sizeof(summary) - strlen(summary),
                     " | HOST_CPU_BENCH_ASSUME_IDLE device=%d", device_id);
            set_check(summary);
        }
    }
    if (!pick) {
        snprintf(err, errn,
                 "no idle accelerator (need util<%.0f%%, 0 compute procs, "
                 "HBM used < %.0f%% of capacity or <%gMB). %s",
                 UTIL_IDLE_MAX, MEM_IDLE_FRAC * 100.0, MEM_IDLE_MAX_MB, summary);
        return -1;
    }
    g_xpu_flavor = pick->flavor;
    if (open_runtime(pick->kind, pick->id, err, errn) != 0) {
        char tmp[512];
        snprintf(tmp, sizeof(tmp), "%s | open failed: %s", summary, err ? err : "");
        set_check(tmp);
        return -1;
    }
    g_kind = pick->kind;
    g_id = pick->id;
    g_ready = 1;
    snprintf(summary + strlen(summary), sizeof(summary) - strlen(summary),
             " | claimed %s id=%d", device_backend_name(), g_id);
    set_check(summary);
    printf("device_check backend=%s id=%d %s\n", device_backend_name(), g_id, pick->note);
    return 0;
}

int device_prepare_graph(void) {
    if (g_graph_ready)
        return 0;
    g_graph = NULL;
    g_graph_exec = NULL;
    if (g_kind == DEV_CUDA) {
        if (!cudaStreamBeginCapture || !cudaStreamEndCapture ||
            !cudaGraphInstantiateWithFlags || !cudaGraphLaunch) {
            set_last_err("CUDA graph API unavailable");
            return -1;
        }
        if (device_prepare_launch() != 0)
            return -1;
        if (!g_cufn || !cuLaunchKernel ||
            (device_launch_method() && strcmp(device_launch_method(), "add") != 0)) {
            set_last_err("CUDA real Add kernel unavailable for graph");
            return -1;
        }
        if (cudaStreamBeginCapture(g_stream, 0) != 0) {
            set_last_err("cudaStreamBeginCapture failed");
            return -1;
        }
        void *pa = g_launch_a, *pb = g_launch_b, *pc = g_launch_c;
        unsigned n = HOST_BENCH_LAUNCH_N;
        for (int k = 0; k < HOST_BENCH_GRAPH_NODES; k++) {
            void *args[] = {&pa, &pb, &pc, &n};
            if (cuLaunchKernel(g_cufn, 1, 1, 1, HOST_BENCH_LAUNCH_N, 1, 1, 0,
                               g_stream, args, NULL) != CUDA_SUCCESS) {
                cudaStreamEndCapture(g_stream, &g_graph);
                set_last_err("cuLaunchKernel during graph capture failed");
                return -1;
            }
        }
        if (cudaStreamEndCapture(g_stream, &g_graph) != 0) {
            set_last_err("cudaStreamEndCapture failed");
            return -1;
        }
        if (cudaGraphInstantiateWithFlags(&g_graph_exec, g_graph, 0) != 0) {
            set_last_err("cudaGraphInstantiateWithFlags failed");
            return -1;
        }
    } else if (g_kind == DEV_ASCEND) {
        if (!aclmdlRICaptureBegin || !aclmdlRICaptureEnd || !aclmdlRIExecuteAsync) {
            set_last_err("ACL graph capture API unavailable");
            return -1;
        }
        if (device_prepare_launch() != 0)
            return -1;
        if (g_ascend_launch_memcpy || !g_launch_executor) {
            set_last_err("aclnnAdd real Add unavailable; graph needs method=add");
            return -1;
        }
        if (aclmdlRICaptureBegin(g_stream, 0) != 0) {
            set_last_err("aclmdlRICaptureBegin failed");
            return -1;
        }
        for (int k = 0; k < HOST_BENCH_GRAPH_NODES; k++) {
            if (aclnnAdd(g_workspace, g_launch_ws, g_launch_executor, g_stream) != 0) {
                aclmdlRICaptureEnd(g_stream, &g_graph);
                set_last_err("aclnnAdd during graph capture failed");
                return -1;
            }
        }
        if (aclmdlRICaptureEnd(g_stream, &g_graph) != 0) {
            set_last_err("aclmdlRICaptureEnd failed");
            return -1;
        }
    } else if (g_kind == DEV_PPU) {
        if (!hggcStreamBeginCapture || !hggcStreamEndCapture ||
            !hggcGraphLaunch || (!hggcGraphInstantiate && !hggcGraphInstantiateWithParams)) {
            set_last_err("PPU graph API unavailable");
            return -1;
        }
        if (device_prepare_launch() != 0)
            return -1;
        if (!g_add_ready || !hb_add_enqueue) {
            set_last_err("PPU graph needs HOST_CPU_BENCH_ADD_LIB provider");
            return -1;
        }
        int rc = hggcStreamBeginCapture(g_stream, 0);
        int tried = 0;
        if (rc != 0) {
            set_ppu_err("hggcStreamBeginCapture", rc);
            return -1;
        }
        for (int k = 0; k < HOST_BENCH_GRAPH_NODES; k++) {
            if (hb_add_enqueue(g_launch_a, g_launch_b, g_launch_c,
                               HOST_BENCH_LAUNCH_N) != 0) {
                hggcStreamEndCapture(g_stream, &g_graph);
                set_last_err("Add enqueue during graph capture failed");
                return -1;
            }
        }
        rc = hggcStreamEndCapture(g_stream, &g_graph);
        if (rc != 0) {
            set_ppu_err("hggcStreamEndCapture", rc);
            return -1;
        }
        if (!g_graph) {
            set_last_err("hggcStreamEndCapture returned NULL graph");
            return -1;
        }
        if (hggcGraphInstantiateWithParams) {
            /* PPU 5.x exposes the params variant; a zeroed block means
             * defaults (flags=0, no error node/log). */
            unsigned char params[256];
            memset(params, 0, sizeof(params));
            tried = 1;
            rc = hggcGraphInstantiateWithParams(&g_graph_exec, g_graph, params);
            if (rc != 0) {
                set_ppu_err("hggcGraphInstantiateWithParams", rc);
                g_graph_exec = NULL;
            } else if (!g_graph_exec) {
                set_last_err("hggcGraphInstantiateWithParams returned NULL exec");
            }
        }
        if (!g_graph_exec && hggcGraphInstantiate) {
            tried = 1;
            rc = hggcGraphInstantiate(&g_graph_exec, g_graph, 0);
            if (rc != 0) {
                set_ppu_err("hggcGraphInstantiate", rc);
                g_graph_exec = NULL;
            } else if (!g_graph_exec) {
                set_last_err("hggcGraphInstantiate returned NULL exec");
            }
        }
        if (!g_graph_exec) {
            if (!tried)
                set_last_err("PPU graph instantiate API unavailable");
            return -1;
        }
    } else {
        set_last_err("graph not supported on this backend");
        return -1;
    }
    g_graph_ready = 1;
    return 0;
}

int device_graph_launch(void) {
    if (!g_graph_ready)
        return -1;
    if (g_kind == DEV_CUDA) {
        if (!cudaGraphLaunch || cudaGraphLaunch(g_graph_exec, g_stream) != 0) {
            set_last_err("cudaGraphLaunch failed");
            return -1;
        }
        return 0;
    }
    if (g_kind == DEV_ASCEND) {
        if (!aclmdlRIExecuteAsync || aclmdlRIExecuteAsync(g_graph, g_stream) != 0) {
            set_last_err("aclmdlRIExecuteAsync failed");
            return -1;
        }
        return 0;
    }
    if (g_kind == DEV_PPU) {
        if (!hggcGraphLaunch) {
            set_last_err("hggcGraphLaunch unavailable");
            return -1;
        }
        int rc = hggcGraphLaunch(g_graph_exec, g_stream);
        if (rc != 0) {
            set_ppu_err("hggcGraphLaunch", rc);
            return -1;
        }
        return 0;
    }
    return -1;
}

void device_release(void) {
    if (!g_ready)
        return;
    if (g_kind == DEV_ASCEND) {
        if (g_t_self && aclDestroyTensor)
            aclDestroyTensor(g_t_self);
        if (g_t_other && aclDestroyTensor)
            aclDestroyTensor(g_t_other);
        if (g_t_out && aclDestroyTensor)
            aclDestroyTensor(g_t_out);
        if (g_alpha && aclDestroyScalar)
            aclDestroyScalar(g_alpha);
        if (g_op_t_self && aclDestroyTensor)
            aclDestroyTensor(g_op_t_self);
        if (g_op_t_other && aclDestroyTensor)
            aclDestroyTensor(g_op_t_other);
        if (g_op_t_out && aclDestroyTensor)
            aclDestroyTensor(g_op_t_out);
        g_t_self = g_t_other = g_t_out = g_alpha = NULL;
        g_op_t_self = g_op_t_other = g_op_t_out = NULL;
        if (g_workspace)
            device_free(g_workspace);
        g_workspace = NULL;
        g_ws_cap = 0;
    }
    if (g_launch_a)
        device_free(g_launch_a);
    if (g_launch_b)
        device_free(g_launch_b);
    if (g_launch_c)
        device_free(g_launch_c);
    g_launch_a = g_launch_b = g_launch_c = NULL;
    if (g_disp_src)
        device_free(g_disp_src);
    if (g_disp_dst)
        device_free(g_disp_dst);
    g_disp_src = g_disp_dst = NULL;
    g_disp_ready = 0;
    if (g_op_a)
        device_free(g_op_a);
    if (g_op_b)
        device_free(g_op_b);
    if (g_op_c)
        device_free(g_op_c);
    g_op_a = g_op_b = g_op_c = NULL;
    /* Tear the provider down while its stream/context is still alive. */
    if (g_add_ready && hb_add_teardown)
        hb_add_teardown();
    if (g_add_lib)
        dlclose(g_add_lib);
    g_add_lib = NULL;
    g_add_ready = 0;
    g_add_failed = 0;
    g_add_checked = 0;
    if (g_kind == DEV_CUDA) {
        if (g_graph_exec && cudaGraphExecDestroy)
            cudaGraphExecDestroy(g_graph_exec);
        if (g_graph && cudaGraphDestroy)
            cudaGraphDestroy(g_graph);
    } else if (g_kind == DEV_PPU) {
        if (g_graph_exec && hggcGraphExecDestroy)
            hggcGraphExecDestroy(g_graph_exec);
        if (g_graph && hggcGraphDestroy)
            hggcGraphDestroy(g_graph);
    } else if (g_kind == DEV_ASCEND) {
        if (g_graph && aclmdlRIDestroy)
            aclmdlRIDestroy(g_graph);
    }
    g_graph = NULL;
    g_graph_exec = NULL;
    g_graph_ready = 0;
    if (g_kind == DEV_ASCEND) {
        if (g_launch_executor && aclDestroyAclOpExecutor)
            aclDestroyAclOpExecutor(g_launch_executor);
        if (g_op_executor && aclDestroyAclOpExecutor)
            aclDestroyAclOpExecutor(g_op_executor);
        g_launch_executor = NULL;
        g_op_executor = NULL;
        if (g_stream && aclrtDestroyStream)
            aclrtDestroyStream(g_stream);
        if (aclrtResetDevice)
            aclrtResetDevice(g_id);
    } else if (g_kind == DEV_CUDA) {
        if (g_stream && cudaStreamDestroy)
            cudaStreamDestroy(g_stream);
    } else if (g_kind == DEV_XPU) {
        if (g_xpu_flavor == XPU_FLAVOR_INTEL) {
            if (g_ze_list && zeCommandListDestroy)
                zeCommandListDestroy(g_ze_list);
            if (g_ze_ctx && zeContextDestroy)
                zeContextDestroy(g_ze_ctx);
            g_ze_list = g_ze_ctx = g_ze_dev = g_ze_drv = NULL;
        } else if (g_stream && xpu_stream_destroy) {
            xpu_stream_destroy(g_stream);
        }
    } else if (g_kind == DEV_PPU) {
        if (g_stream && hggcStreamDestroy)
            hggcStreamDestroy(g_stream);
    }
    g_stream = NULL;
    g_cufn = NULL;
    g_cumod = NULL;
    g_cuctx = NULL;
    g_launch_method = NULL;
    g_op_method = NULL;
    g_launch_executor = NULL;
    g_launch_ws = 0;
    g_op_executor = NULL;
    g_op_ws = 0;
    g_ppu_async_pending = 0;
    g_add_pending = 0;
    g_last_err[0] = 0;
    g_ready = 0;
    g_launch_ready = 0;
    g_op_ready = 0;
    g_op_nelem = 0;
    g_kind = DEV_NONE;
    g_id = -1;
    g_xpu_flavor = XPU_FLAVOR_NONE;
}
