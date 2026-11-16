#include "bench.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/*
 * Typical host preprocess before H2D: layout + narrow dtype.
 * Input  NHWC fp32
 * Output NCHW fp16
 * Same C on x86 and ARM; do not enable -ffast-math.
 */

uint16_t host_f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x7fffffu;
    if (exp <= 0)
        return (uint16_t)sign;
    if (exp >= 31)
        return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

void host_nhwc_f32_to_nchw_f16(const float *in, uint16_t *out,
                               int n, int h, int w, int c) {
    for (int ni = 0; ni < n; ni++) {
        for (int ci = 0; ci < c; ci++) {
            for (int hi = 0; hi < h; hi++) {
                for (int wi = 0; wi < w; wi++) {
                    size_t si = (((size_t)ni * (size_t)h + (size_t)hi) * (size_t)w + (size_t)wi) * (size_t)c + (size_t)ci;
                    size_t di = (((size_t)ni * (size_t)c + (size_t)ci) * (size_t)h + (size_t)hi) * (size_t)w + (size_t)wi;
                    out[di] = host_f32_to_f16(in[si]);
                }
            }
        }
    }
}

int scene_preprocess(const struct scene_cfg *cfg, struct scene_result *out) {
    memset(out, 0, sizeof(*out));
    out->unit_name = "samples";

    if (cfg->backend && strcmp(cfg->backend, "cpu") != 0 &&
        strcmp(cfg->backend, "auto") != 0) {
        /* Preprocess is host-only; other backends still run the CPU path. */
    }

    int n = cfg->n, c = cfg->c, h = cfg->h, w = cfg->w;
    if (n < 1 || c < 1 || h < 1 || w < 1) {
        out->skipped = 1;
        out->skip_reason = "invalid shape";
        return -1;
    }

    size_t elems = (size_t)n * (size_t)c * (size_t)h * (size_t)w;
    float *in = malloc(elems * sizeof(float));
    uint16_t *dst = malloc(elems * sizeof(uint16_t));
    if (!in || !dst) {
        free(in);
        free(dst);
        out->skipped = 1;
        out->skip_reason = "oom";
        return -1;
    }

    for (size_t i = 0; i < elems; i++)
        in[i] = (float)((i * 131u) & 0xffffu) * (1.0f / 256.0f);

    uint64_t checksum = 0;
    uint64_t iters = cfg->iters;
    for (uint64_t t = 0; t < iters; t++) {
        host_nhwc_f32_to_nchw_f16(in, dst, n, h, w, c);
        checksum += dst[0];
        checksum += dst[elems - 1];
        checksum += (uint64_t)t;
    }

    out->iters_done = iters;
    out->bytes_in = elems * sizeof(float) * iters;
    out->units_done = (uint64_t)n * iters;
    out->checksum = checksum;
    out->skipped = 0;

    free(in);
    free(dst);
    return 0;
}
