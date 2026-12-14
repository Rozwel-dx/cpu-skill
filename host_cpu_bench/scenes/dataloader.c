#include "bench.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/*
 * In-memory DataLoader worker path (no disk, no device):
 *   length-prefixed varint token records -> decode -> pad/collate a batch
 *   of input_ids + attention_mask (int32).
 *
 * Shape (default 8 64 128 128):
 *   n = batch size
 *   c = pool multiplier (n*c samples stored in RAM)
 *   max_seq = h*w
 */

static uint32_t lcg(uint32_t *s) {
    *s = *s * 1664525u + 1013904223u;
    return *s;
}

static size_t put_varint(unsigned char *p, uint32_t v) {
    if (v < 128u) {
        p[0] = (unsigned char)v;
        return 1;
    }
    p[0] = (unsigned char)(0x80u | (v & 0x7fu));
    p[1] = (unsigned char)((v >> 7) & 0x7fu);
    return 2;
}

static uint32_t get_varint(const unsigned char *p, size_t n, size_t *off) {
    if (*off >= n)
        return 0;
    unsigned char b = p[(*off)++];
    if ((b & 0x80u) == 0)
        return b;
    if (*off >= n)
        return (uint32_t)(b & 0x7fu);
    unsigned char c = p[(*off)++];
    return (uint32_t)(b & 0x7fu) | ((uint32_t)c << 7);
}

int scene_dataloader(const struct scene_cfg *cfg, struct scene_result *out) {
    memset(out, 0, sizeof(*out));
    out->unit_name = "batches";

    int batch = cfg->n;
    int n_pool = cfg->n * cfg->c;
    int max_seq = cfg->h * cfg->w;
    if (batch < 1 || n_pool < batch || max_seq < 8) {
        out->skipped = 1;
        out->skip_reason = "invalid shape (need n>=1, c>=1, h*w>=8)";
        return -1;
    }

    /* The packed pool is setup, not workload: build it during warmup and
     * reuse it in the timed pass. Otherwise a fixed ~20ms of blob generation
     * is charged to every run and 50 iters looks ~2x slower than 500 iters. */
    static int g_batch = -1, g_c = -1, g_h = -1, g_w = -1;
    static unsigned char *g_blob;
    static size_t *g_off;
    static size_t g_blob_cap, g_packed_bytes;

    if (g_batch != batch || g_c != cfg->c || g_h != cfg->h || g_w != cfg->w || !g_blob) {
        free(g_blob);
        free(g_off);
        g_blob = NULL;
        g_off = NULL;

        size_t rec_cap = 8 + (size_t)max_seq * 2;
        size_t blob_cap = (size_t)n_pool * rec_cap;
        unsigned char *blob = malloc(blob_cap);
        size_t *off = malloc((size_t)n_pool * sizeof(size_t));
        if (!blob || !off) {
            free(blob);
            free(off);
            out->skipped = 1;
            out->skip_reason = "oom";
            return -1;
        }

        uint32_t rng = 0xC0FFEEu;
        size_t cursor = 0;
        size_t packed_bytes = 0;
        for (int s = 0; s < n_pool; s++) {
            uint32_t ntok = (uint32_t)(max_seq / 2) + (lcg(&rng) % (uint32_t)(max_seq / 2));
            if (ntok < 1)
                ntok = 1;
            if (ntok > (uint32_t)max_seq)
                ntok = (uint32_t)max_seq;
            off[s] = cursor;
            unsigned char *rec = blob + cursor;
            rec[0] = (unsigned char)(ntok);
            rec[1] = (unsigned char)(ntok >> 8);
            rec[2] = (unsigned char)(ntok >> 16);
            rec[3] = (unsigned char)(ntok >> 24);
            size_t p = 4;
            uint32_t crc = ntok;
            for (uint32_t t = 0; t < ntok; t++) {
                uint32_t tok = lcg(&rng) % 50000u;
                p += put_varint(rec + p, tok);
                crc = crc * 16777619u ^ tok;
            }
            rec[p++] = (unsigned char)crc;
            rec[p++] = (unsigned char)(crc >> 8);
            rec[p++] = (unsigned char)(crc >> 16);
            rec[p++] = (unsigned char)(crc >> 24);
            cursor += p;
            packed_bytes += p;
        }
        g_blob = blob;
        g_off = off;
        g_blob_cap = blob_cap;
        g_packed_bytes = packed_bytes;
        g_batch = batch;
        g_c = cfg->c;
        g_h = cfg->h;
        g_w = cfg->w;
    }

    unsigned char *blob = g_blob;
    size_t *off = g_off;
    size_t blob_cap = g_blob_cap;
    size_t packed_bytes = g_packed_bytes;

    uint32_t *ids = malloc((size_t)batch * (size_t)max_seq * sizeof(uint32_t));
    uint32_t *mask = malloc((size_t)batch * (size_t)max_seq * sizeof(uint32_t));
    uint32_t *tmp = malloc((size_t)max_seq * sizeof(uint32_t));
    if (!ids || !mask || !tmp) {
        free(ids); free(mask); free(tmp);
        out->skipped = 1;
        out->skip_reason = "oom";
        return -1;
    }

    uint64_t checksum = 0;
    uint64_t iters = cfg->iters;
    for (uint64_t it = 0; it < iters; it++) {
        for (int b = 0; b < batch; b++) {
            int si = (int)((it * (uint64_t)batch + (uint64_t)b) % (uint64_t)n_pool);
            const unsigned char *rec = blob + off[si];
            size_t remain = blob_cap - off[si];
            if (remain < 8)
                remain = 8;
            uint32_t ntok = (uint32_t)rec[0] | ((uint32_t)rec[1] << 8) |
                            ((uint32_t)rec[2] << 16) | ((uint32_t)rec[3] << 24);
            if (ntok > (uint32_t)max_seq)
                ntok = (uint32_t)max_seq;
            size_t p = 4;
            for (uint32_t t = 0; t < ntok; t++)
                tmp[t] = get_varint(rec, remain, &p);
            uint32_t crc = 0;
            if (p + 4 <= remain)
                crc = (uint32_t)rec[p] | ((uint32_t)rec[p + 1] << 8) |
                      ((uint32_t)rec[p + 2] << 16) | ((uint32_t)rec[p + 3] << 24);
            checksum += crc;
            uint32_t *row = ids + (size_t)b * (size_t)max_seq;
            uint32_t *mrow = mask + (size_t)b * (size_t)max_seq;
            for (int i = 0; i < max_seq; i++) {
                if (i < (int)ntok) {
                    row[i] = tmp[i];
                    mrow[i] = 1;
                } else {
                    row[i] = 0;
                    mrow[i] = 0;
                }
            }
        }
        checksum += ids[0];
        checksum += ids[(size_t)batch * (size_t)max_seq - 1];
        checksum += mask[(size_t)batch * (size_t)max_seq - 1];
        checksum += it;
    }

    out->iters_done = iters;
    out->bytes_in = packed_bytes * iters;
    out->units_done = (uint64_t)batch * iters;
    out->checksum = checksum;
    out->skipped = 0;
    free(ids);
    free(mask);
    free(tmp);
    return 0;
}
