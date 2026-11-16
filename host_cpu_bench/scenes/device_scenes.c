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
    fail_skip(out, "no idle NPU/GPU");
    return -1;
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
    unsigned char *hb = h;
    for (size_t i = 0; i < n; i++)
        hb[i] = (unsigned char)(i * 131u);

    uint64_t checksum = 0;
    uint64_t iters = cfg->iters;
    for (uint64_t t = 0; t < iters; t++) {
        hb[0] = (unsigned char)t;
        if (device_h2d(d, h, n) != 0 || device_sync() != 0) {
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
    unsigned char *hb = h;
    for (size_t i = 0; i < n; i++)
        hb[i] = (unsigned char)(i * 17u);
    if (device_h2d(d, h, n) != 0 || device_sync() != 0) {
        device_host_free(h, pinned);
        device_free(d);
        return fail_skip(out, "seed H2D failed");
    }

    uint64_t checksum = 0;
    uint64_t iters = cfg->iters;
    for (uint64_t t = 0; t < iters; t++) {
        if (device_d2h(h, d, n) != 0 || device_sync() != 0) {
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
        return fail_skip(out, "launch prepare failed (PTX JIT, aclnnAdd, or xpu copy)");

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
    out->bytes_in = nlaunch * 3ull * sizeof(float);
    out->units_done = nlaunch;
    out->checksum = checksum;
    return 0;
}

int scene_pipeline(const struct scene_cfg *cfg, struct scene_result *out) {
    memset(out, 0, sizeof(*out));
    out->unit_name = "samples";
    if (need_device(out) != 0)
        return 0;
    int n = cfg->n, c = cfg->c, h = cfg->h, w = cfg->w;
    if (n < 1 || c < 1 || h < 1 || w < 1)
        return fail_skip(out, "invalid shape");
    if (device_prepare_launch() != 0)
        return fail_skip(out, "launch prepare failed (PTX JIT, aclnnAdd, or xpu copy)");

    size_t elems = (size_t)n * (size_t)c * (size_t)h * (size_t)w;
    size_t bin = elems * sizeof(float);
    size_t bout = elems * sizeof(uint16_t);
    float *in = malloc(bin);
    uint16_t *nhwc = NULL;
    void *d = NULL;
    uint16_t *back = NULL;
    int pin1 = 0, pin2 = 0;
    if (!in || device_host_alloc((void **)&nhwc, bout, &pin1) != 0 ||
        device_malloc(&d, bout) != 0 ||
        device_host_alloc((void **)&back, bout, &pin2) != 0) {
        free(in);
        device_host_free(nhwc, pin1);
        device_free(d);
        device_host_free(back, pin2);
        return fail_skip(out, "pipeline alloc failed");
    }
    for (size_t i = 0; i < elems; i++)
        in[i] = (float)((i * 131u) & 0xffffu) * (1.0f / 256.0f);

    uint64_t checksum = 0;
    uint64_t iters = cfg->iters;
    for (uint64_t t = 0; t < iters; t++) {
        host_nhwc_f32_to_nchw_f16(in, nhwc, n, h, w, c);
        if (device_h2d(d, nhwc, bout) != 0 || device_sync() != 0) {
            free(in);
            device_host_free(nhwc, pin1);
            device_free(d);
            device_host_free(back, pin2);
            return fail_skip(out, "pipeline H2D failed");
        }
        if (device_launch_once() != 0 || device_sync() != 0) {
            free(in);
            device_host_free(nhwc, pin1);
            device_free(d);
            device_host_free(back, pin2);
            return fail_skip(out, "pipeline launch failed");
        }
        if (device_d2h(back, d, bout) != 0 || device_sync() != 0) {
            free(in);
            device_host_free(nhwc, pin1);
            device_free(d);
            device_host_free(back, pin2);
            return fail_skip(out, "pipeline D2H failed");
        }
        checksum += back[0];
        checksum += back[elems - 1];
        checksum += t;
    }

    out->iters_done = iters;
    out->bytes_in = bin * iters;
    out->units_done = (uint64_t)n * iters;
    out->checksum = checksum;
    free(in);
    device_host_free(nhwc, pin1);
    device_free(d);
    device_host_free(back, pin2);
    return 0;
}
