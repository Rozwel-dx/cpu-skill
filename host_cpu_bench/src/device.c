#define _GNU_SOURCE
#include "bench.h"

#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define UTIL_IDLE_MAX 5.0
#define MEM_IDLE_MAX_MB 1024.0
#define MEM_IDLE_FRAC 0.10
#define LAUNCH_N 8

#define CUDA_SUCCESS 0
#define CUDA_H2D 1
#define CUDA_D2H 2
#define ACL_SUCCESS 0
#define ACL_H2D 1
#define ACL_D2H 2
#define ACL_HUGE_FIRST 0
#define ACL_FLOAT 0
#define ACL_FORMAT_ND 2

enum { DEV_NONE = 0, DEV_CUDA, DEV_ASCEND };

struct cand {
    int kind;
    int id;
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
static void *g_stream;
static void *g_launch_a, *g_launch_b, *g_launch_c;
static int g_launch_ready;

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
static int (*cudaDeviceSynchronize)(void);
static int (*cudaStreamCreate)(void **);
static int (*cudaStreamDestroy)(void *);
static int (*cudaStreamSynchronize)(void *);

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

static void *g_t_self, *g_t_other, *g_t_out, *g_alpha;
static void *g_workspace;
static uint64_t g_ws_cap;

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
    return "none";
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

static void *try_dl_named(const char *soname) {
    char extra[40][384];
    const char *list[48];
    int n = 0;
    list[n++] = soname;
    const char *homes[] = {
        getenv("ASCEND_HOME_PATH"),
        getenv("ASCEND_TOOLKIT_HOME"),
        getenv("ASCEND_TOOLKIT_LATEST_HOME"),
        getenv("ASCEND_AICPU_PATH"),
        "/usr/local/Ascend/cann-9.2.0",
        "/usr/local/Ascend/cann-9.1.0",
        "/usr/local/Ascend/cann",
        "/usr/local/Ascend/ascend-toolkit/latest",
        "/usr/local/Ascend/runtime",
        NULL};
    const char *rel[] = {
        "lib64/%s",
        "aarch64-linux/lib64/%s",
        "x86_64-linux/lib64/%s",
        "fwkacllib/lib64/%s",
        NULL};
    int ei = 0;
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

static void *try_dl_acl(void) {
    return try_dl_named("libascendcl.so");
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
    return 0;
}

static const char *kPtx =
    ".version 6.4\n"
    ".target sm_60\n"
    ".address_size 64\n"
    ".visible .entry host_bench_add(\n"
    "\t.param .u64 _a,\n"
    "\t.param .u64 _b,\n"
    "\t.param .u64 _c\n"
    ")\n"
    "{\n"
    "\t.reg .u64 %a, %b, %c;\n"
    "\t.reg .f32 %x, %y, %z;\n"
    "\tld.param.u64 %a, [_a];\n"
    "\tld.param.u64 %b, [_b];\n"
    "\tld.param.u64 %c, [_c];\n"
    "\tld.global.f32 %x, [%a];\n"
    "\tld.global.f32 %y, [%b];\n"
    "\tadd.f32 %z, %x, %y;\n"
    "\tst.global.f32 [%c], %z;\n"
    "\tret;\n"
    "}\n";

static int cuda_prepare_launch(void) {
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
                "[error] CANN 9.x launch needs aclnnAdd in libopapi_math.so "
                "(aclnnAdd=%p GetWorkspaceSize=%p CreateTensor=%p)\n",
                (void *)aclnnAdd, (void *)aclnnAddGetWorkspaceSize, (void *)aclCreateTensor);
        return -1;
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
        fprintf(stderr, "[error] aclCreateTensor/Scalar failed\n");
        return -1;
    }
    uint64_t ws = 0;
    void *executor = NULL;
    int rc = aclnnAddGetWorkspaceSize(g_t_self, g_t_other, g_alpha, g_t_out, &ws, &executor);
    if (rc != ACL_SUCCESS) {
        fprintf(stderr, "[error] aclnnAddGetWorkspaceSize rc=%d\n", rc);
        return -1;
    }
    if (ws > 0 && ws > g_ws_cap) {
        if (g_workspace)
            device_free(g_workspace);
        g_workspace = NULL;
        if (device_malloc(&g_workspace, (size_t)ws) != 0)
            return -1;
        g_ws_cap = ws;
    }
    rc = aclnnAdd(g_workspace, ws, executor, g_stream);
    if (rc != ACL_SUCCESS) {
        fprintf(stderr, "[error] aclnnAdd rc=%d\n", rc);
        return -1;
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
    return -1;
}

int device_free(void *p) {
    if (!p)
        return 0;
    if (g_kind == DEV_CUDA)
        return cudaFree(p) == CUDA_SUCCESS ? 0 : -1;
    if (g_kind == DEV_ASCEND)
        return aclrtFree(p) == ACL_SUCCESS ? 0 : -1;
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
    *p = malloc(n);
    return *p ? 0 : -1;
}

void device_host_free(void *p, int pinned) {
    if (!p)
        return;
    if (pinned && g_kind == DEV_CUDA && cudaFreeHost)
        cudaFreeHost(p);
    else if (pinned && g_kind == DEV_ASCEND && aclrtFreeHost)
        aclrtFreeHost(p);
    else
        free(p);
}

int device_h2d(void *d, const void *h, size_t n) {
    if (g_kind == DEV_CUDA)
        return cudaMemcpy(d, h, n, CUDA_H2D) == CUDA_SUCCESS ? 0 : -1;
    if (g_kind == DEV_ASCEND)
        return aclrtMemcpy(d, n, h, n, ACL_H2D) == ACL_SUCCESS ? 0 : -1;
    return -1;
}

int device_d2h(void *h, const void *d, size_t n) {
    if (g_kind == DEV_CUDA)
        return cudaMemcpy(h, d, n, CUDA_D2H) == CUDA_SUCCESS ? 0 : -1;
    if (g_kind == DEV_ASCEND)
        return aclrtMemcpy(h, n, d, n, ACL_D2H) == ACL_SUCCESS ? 0 : -1;
    return -1;
}

int device_sync(void) {
    if (g_kind == DEV_CUDA) {
        if (cudaStreamSynchronize && g_stream)
            return cudaStreamSynchronize(g_stream) == CUDA_SUCCESS ? 0 : -1;
        return cudaDeviceSynchronize() == CUDA_SUCCESS ? 0 : -1;
    }
    if (g_kind == DEV_ASCEND) {
        if (aclrtSynchronizeStream && g_stream)
            return aclrtSynchronizeStream(g_stream) == ACL_SUCCESS ? 0 : -1;
        if (aclrtSynchronizeDevice)
            return aclrtSynchronizeDevice() == ACL_SUCCESS ? 0 : -1;
    }
    return -1;
}

int device_launch_once(void) {
    if (!g_launch_ready)
        return -1;
    if (g_kind == DEV_CUDA) {
        void *args[] = {&g_launch_a, &g_launch_b, &g_launch_c};
        if (cuLaunchKernel(g_cufn, 1, 1, 1, 1, 1, 1, 0, NULL, args, NULL) != CUDA_SUCCESS)
            return -1;
        return 0;
    }
    if (g_kind == DEV_ASCEND) {
        uint64_t ws = 0;
        void *executor = NULL;
        int rc = aclnnAddGetWorkspaceSize(g_t_self, g_t_other, g_alpha, g_t_out, &ws, &executor);
        if (rc != ACL_SUCCESS)
            return -1;
        if (ws > g_ws_cap) {
            if (g_workspace)
                device_free(g_workspace);
            g_workspace = NULL;
            g_ws_cap = 0;
            if (ws > 0 && device_malloc(&g_workspace, (size_t)ws) != 0)
                return -1;
            g_ws_cap = ws;
        }
        return aclnnAdd(g_workspace, ws, executor, g_stream) == ACL_SUCCESS ? 0 : -1;
    }
    return -1;
}

int device_prepare_launch(void) {
    if (g_launch_ready)
        return 0;
    size_t bytes = (size_t)LAUNCH_N * sizeof(float);
    if (device_malloc(&g_launch_a, bytes) != 0 ||
        device_malloc(&g_launch_b, bytes) != 0 ||
        device_malloc(&g_launch_c, bytes) != 0)
        return -1;
    float tmp[LAUNCH_N];
    for (int i = 0; i < LAUNCH_N; i++)
        tmp[i] = (float)(i + 1);
    if (device_h2d(g_launch_a, tmp, bytes) != 0 ||
        device_h2d(g_launch_b, tmp, bytes) != 0)
        return -1;
    if (g_kind == DEV_CUDA) {
        if (cuda_prepare_launch() != 0)
            return -1;
    } else if (g_kind == DEV_ASCEND) {
        if (ascend_prepare_launch() != 0)
            return -1;
    } else
        return -1;
    g_launch_ready = 1;
    if (device_launch_once() != 0) {
        g_launch_ready = 0;
        return -1;
    }
    if (device_sync() != 0) {
        g_launch_ready = 0;
        return -1;
    }
    return 0;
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

    int want_cuda = 0, want_asc = 0;
    if (!backend || !backend[0] || !strcmp(backend, "cpu") || !strcmp(backend, "auto")) {
        want_cuda = 1;
        want_asc = 1;
    } else if (!strcmp(backend, "cuda"))
        want_cuda = 1;
    else if (!strcmp(backend, "ascend"))
        want_asc = 1;
    else {
        snprintf(err, errn, "unknown --backend %s (use cpu|auto|cuda|ascend)", backend);
        set_check(err);
        return -1;
    }

    struct cand cands[32];
    int nc = 0;
    char logc[192] = {0}, loga[192] = {0};
    if (want_cuda)
        nc += cuda_probe(cands + nc, 32 - nc, device_id, logc, sizeof(logc));
    if (want_asc)
        nc += ascend_probe(cands + nc, 32 - nc, device_id, loga, sizeof(loga));

    char summary[1600];
    snprintf(summary, sizeof(summary), "%s%s%s", logc, (logc[0] && loga[0]) ? " | " : "", loga);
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
        const char *assume = getenv("HOST_CPU_BENCH_ASSUME_IDLE");
        if (assume && assume[0] && assume[0] != '0' && device_id >= 0 && want_asc) {
            static struct cand forced;
            memset(&forced, 0, sizeof(forced));
            forced.kind = DEV_ASCEND;
            forced.id = device_id;
            forced.idle = 1;
            snprintf(forced.note, sizeof(forced.note),
                     "ascend npu%d assume-idle (host prechecked)", device_id);
            pick = &forced;
            snprintf(summary + strlen(summary),
                     sizeof(summary) - strlen(summary),
                     " | HOST_CPU_BENCH_ASSUME_IDLE device=%d", device_id);
            set_check(summary);
        }
    }
    if (!pick) {
        snprintf(err, errn,
                 "no idle NPU/GPU (need util<%.0f%%, 0 compute procs, "
                 "HBM used < %.0f%% of capacity or <%gMB). %s",
                 UTIL_IDLE_MAX, MEM_IDLE_FRAC * 100.0, MEM_IDLE_MAX_MB, summary);
        return -1;
    }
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
        g_t_self = g_t_other = g_t_out = g_alpha = NULL;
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
    if (g_kind == DEV_ASCEND) {
        if (g_stream && aclrtDestroyStream)
            aclrtDestroyStream(g_stream);
        if (aclrtResetDevice)
            aclrtResetDevice(g_id);
    } else if (g_kind == DEV_CUDA) {
        if (g_stream && cudaStreamDestroy)
            cudaStreamDestroy(g_stream);
    }
    g_stream = NULL;
    g_ready = 0;
    g_launch_ready = 0;
    g_kind = DEV_NONE;
    g_id = -1;
}
