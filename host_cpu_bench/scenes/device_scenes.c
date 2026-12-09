#include "bench.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LAUNCHES_PER_ITER 64

static char g_why[192];

static int fail_skip(struct scene_result *out, const char *why) {
    memset(out, 0, sizeof(*out));
    snprintf(g_why, sizeof(g_why), "%s", why ? why : "device error");
    out->skipped = 1;
    out->skip_reason = g_why;
    out->unit_name = "none";
    return 0;
}

static size_t tensor_bytes_f32(const struct scene_cfg *cfg) {
    return (size_t)cfg->n * (size_t)cfg->c * (size_t)cfg->h * (size_t)cfg->w * sizeof(float);
}

static int need_device(struct scene_result *out) {
    if (device_ready())
        return 0;
    fail_skip(out, "no idle accelerator (NPU/GPU/PPU)");
    return -1;
}

/* The last prepare error carries the actionable hint (missing Add kernel, no
 * async copy, aclnnAdd absent, ...). Fall back to a generic line if empty. */
static const char *prepare_error(const char *fallback) {
    const char *e = device_last_error();
    return (e && e[0]) ? e : fallback;
}

int scene_h2d(const struct scene_cfg *cfg, struct scene_result *out) {
    memset(out, 0, sizeof(*out));
    out->unit_name = "copies";
    if (need_device(out) != 0)
        return 0;
    size_t n = tensor_bytes_f32(cfg);
    if (n < 64)
        return fail_skip(out, "invalid shape");

    void *h = NULL, *d = NULL;
    int pinned = 0;
    if (device_host_alloc(&h, n, &pinned) != 0 || device_malloc(&d, n) != 0) {
        device_host_free(h, pinned);
        device_free(d);
        return fail_skip(out, "device/host alloc failed");
    }
    out->host_mem = pinned ? "pinned" : "pageable";
    unsigned char *hb = h;
    for (size_t i = 0; i < n; i++)
        hb[i] = (unsigned char)(i * 131u);

    uint64_t checksum = 0;
    uint64_t iters = cfg->iters;
    for (uint64_t t = 0; t < iters; t++) {
        hb[0] = (unsigned char)t;
        /* cudaMemcpy / aclrtMemcpy / hggcMemcpy are synchronous APIs; an
         * extra device_sync() only adds latency, especially at 1K/32K. */
        if (device_h2d(d, h, n) != 0) {
            device_host_free(h, pinned);
            device_free(d);
            return fail_skip(out, "H2D memcpy failed");
        }
        checksum += hb[0];
        checksum += t;
    }

    out->iters_done = iters;
    out->bytes_in = n * iters;
    out->units_done = iters;
    out->checksum = checksum;
    device_host_free(h, pinned);
    device_free(d);
    return 0;
}

int scene_d2h(const struct scene_cfg *cfg, struct scene_result *out) {
    memset(out, 0, sizeof(*out));
    out->unit_name = "copies";
    if (need_device(out) != 0)
        return 0;
    size_t n = tensor_bytes_f32(cfg);
    if (n < 64)
        return fail_skip(out, "invalid shape");

    void *h = NULL, *d = NULL;
    int pinned = 0;
    if (device_host_alloc(&h, n, &pinned) != 0 || device_malloc(&d, n) != 0) {
        device_host_free(h, pinned);
        device_free(d);
        return fail_skip(out, "device/host alloc failed");
    }
    out->host_mem = pinned ? "pinned" : "pageable";
    unsigned char *hb = h;
    for (size_t i = 0; i < n; i++)
        hb[i] = (unsigned char)(i * 17u);
    if (device_h2d(d, h, n) != 0) {
        device_host_free(h, pinned);
        device_free(d);
        return fail_skip(out, "seed H2D failed");
    }

    uint64_t checksum = 0;
    uint64_t iters = cfg->iters;
    for (uint64_t t = 0; t < iters; t++) {
        if (device_d2h(h, d, n) != 0) {
            device_host_free(h, pinned);
            device_free(d);
            return fail_skip(out, "D2H memcpy failed");
        }
        checksum += hb[0];
        checksum += hb[n - 1];
        checksum += t;
    }

    out->iters_done = iters;
    out->bytes_in = n * iters;
    out->units_done = iters;
    out->checksum = checksum;
    device_host_free(h, pinned);
    device_free(d);
    return 0;
}

int scene_launch(const struct scene_cfg *cfg, struct scene_result *out) {
    memset(out, 0, sizeof(*out));
    out->unit_name = "launches";
    if (need_device(out) != 0)
        return 0;
    if (device_prepare_launch() != 0)
        return fail_skip(out, prepare_error("launch prepare failed"));

    out->method = device_launch_method();
    /* Nominal bytes touched per dispatch: add reads two arrays, copy reads one. */
    int arrays = (out->method && strcmp(out->method, "add") == 0) ? 3 : 2;

    uint64_t checksum = 0;
    uint64_t iters = cfg->iters;
    uint64_t nlaunch = 0;
    for (uint64_t t = 0; t < iters; t++) {
        for (int k = 0; k < LAUNCHES_PER_ITER; k++) {
            if (device_launch_once() != 0) {
                return fail_skip(out, "device launch failed");
            }
            nlaunch++;
        }
        if (device_sync() != 0)
            return fail_skip(out, "launch sync failed");
        checksum += t;
        checksum += nlaunch;
    }

    out->iters_done = iters;
    out->bytes_in = nlaunch * (uint64_t)arrays * sizeof(float);
    out->units_done = nlaunch;
    out->checksum = checksum;
    return 0;
}

int scene_graph(const struct scene_cfg *cfg, struct scene_result *out) {
    memset(out, 0, sizeof(*out));
    out->unit_name = "graph_ops";
    if (need_device(out) != 0)
        return 0;
    if (device_prepare_graph() != 0)
        return fail_skip(out, prepare_error("graph prepare failed"));

    out->method = "add";
    uint64_t checksum = 0;
    uint64_t iters = cfg->iters;
    for (uint64_t t = 0; t < iters; t++) {
        if (device_graph_launch() != 0)
            return fail_skip(out, "graph launch failed");
        if (device_sync() != 0)
            return fail_skip(out, "graph sync failed");
        checksum += t;
        checksum += (uint64_t)HOST_BENCH_GRAPH_NODES;
    }

    out->iters_done = iters;
    out->bytes_in = 0;
    out->units_done = iters * HOST_BENCH_GRAPH_NODES;
    out->checksum = checksum;
    return 0;
}

int scene_operator(const struct scene_cfg *cfg, struct scene_result *out) {
    memset(out, 0, sizeof(*out));
    out->unit_name = "ops";
    if (need_device(out) != 0)
        return 0;
    int n = cfg->n, c = cfg->c, h = cfg->h, w = cfg->w;
    if (n < 1 || c < 1 || h < 1 || w < 1)
        return fail_skip(out, "invalid shape");
    size_t nelem = (size_t)n * (size_t)c * (size_t)h * (size_t)w;
    size_t bytes = nelem * sizeof(float);
    if (device_prepare_operator(nelem) != 0)
        return fail_skip(out, prepare_error("operator prepare failed"));

    float *ha = NULL, *hb = NULL, *hc = NULL;
    int p1 = 0, p2 = 0, p3 = 0;
    if (device_host_alloc((void **)&ha, bytes, &p1) != 0 ||
        device_host_alloc((void **)&hb, bytes, &p2) != 0 ||
        device_host_alloc((void **)&hc, bytes, &p3) != 0) {
        device_host_free(ha, p1);
        device_host_free(hb, p2);
        device_host_free(hc, p3);
        return fail_skip(out, "operator alloc failed");
    }
    out->method = device_operator_method();
    out->host_mem = (p1 && p2 && p3) ? "pinned" : "pageable";
    for (size_t i = 0; i < nelem; i++) {
        ha[i] = (float)((i * 131u) & 0xffffu) * (1.0f / 256.0f);
        hb[i] = (float)((i * 17u) & 0xffu) * (1.0f / 16.0f);
    }

    uint64_t checksum = 0;
    uint64_t iters = cfg->iters;
    for (uint64_t t = 0; t < iters; t++) {
        ha[0] = (float)t;
        if (device_operator_roundtrip(ha, hb, hc, bytes) != 0) {
            device_host_free(ha, p1);
            device_host_free(hb, p2);
            device_host_free(hc, p3);
            return fail_skip(out, "operator H2D/Add/D2H failed");
        }
        uint32_t b0, b1;
        memcpy(&b0, &hc[0], sizeof(b0));
        memcpy(&b1, &hc[nelem - 1], sizeof(b1));
        checksum += b0;
        checksum += b1;
        checksum += t;
    }

    out->iters_done = iters;
    out->bytes_in = bytes * 2ull * iters;
    out->units_done = iters;
    out->checksum = checksum;
    device_host_free(ha, p1);
    device_host_free(hb, p2);
    device_host_free(hc, p3);
    return 0;
}

int scene_dispatch(const struct scene_cfg *cfg, struct scene_result *out) {
    memset(out, 0, sizeof(*out));
    out->unit_name = "launches";
    if (need_device(out) != 0)
        return 0;
    if (device_prepare_dispatch() != 0)
        return fail_skip(out, prepare_error("dispatch prepare failed"));

    out->method = "copy";

    uint64_t checksum = 0;
    uint64_t iters = cfg->iters;
    uint64_t nlaunch = 0;
    for (uint64_t t = 0; t < iters; t++) {
        for (int k = 0; k < LAUNCHES_PER_ITER; k++) {
            if (device_dispatch_once() != 0)
                return fail_skip(out, "dispatch enqueue failed");
            nlaunch++;
        }
        if (device_sync() != 0)
            return fail_skip(out, "dispatch sync failed");
        checksum += t;
        checksum += nlaunch;
    }

    out->iters_done = iters;
    out->bytes_in = nlaunch * 2ull * HOST_BENCH_LAUNCH_N * sizeof(float);
    out->units_done = nlaunch;
    out->checksum = checksum;
    return 0;
}
