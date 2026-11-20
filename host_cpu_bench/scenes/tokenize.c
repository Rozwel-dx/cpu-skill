#include "bench.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/*
 * Steady-state BPE encode (step 5: serving / agent prompt path).
 * Same C on x86/ARM; no HuggingFace / no files.
 * Shape: n documents / iter, each document is h*w bytes; c unused.
 */

#define BPE_BASE 256
#define BPE_MERGES 8192
#define BPE_HCAP 16384
#define BPE_MAX_PASSES 12

struct bpe_slot {
    uint32_t a, b, rank, nid;
    uint8_t used;
};

static uint32_t mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

static void bpe_make_merges(uint32_t *a, uint32_t *b) {
    uint32_t s = 0x9e3779b9u;
    for (int k = 0; k < BPE_MERGES; k++) {
        s = s * 1664525u + 1013904223u;
        a[k] = s % (uint32_t)(BPE_BASE + k);
        s = s * 1664525u + 1013904223u;
        b[k] = s % (uint32_t)(BPE_BASE + k);
    }
}

static int bpe_build_hash(struct bpe_slot *tab, const uint32_t *a, const uint32_t *b) {
    memset(tab, 0, (size_t)BPE_HCAP * sizeof(*tab));
    for (int k = 0; k < BPE_MERGES; k++) {
        uint32_t h = mix32(a[k] * 0x9e3779b1u ^ b[k]);
        int placed = 0;
        for (int p = 0; p < BPE_HCAP; p++) {
            uint32_t j = (h + (uint32_t)p) & (BPE_HCAP - 1);
            if (!tab[j].used) {
                tab[j].used = 1;
                tab[j].a = a[k];
                tab[j].b = b[k];
                tab[j].rank = (uint32_t)k;
                tab[j].nid = (uint32_t)(BPE_BASE + k);
                placed = 1;
                break;
            }
            if (tab[j].a == a[k] && tab[j].b == b[k]) {
                placed = 1;
                break;
            }
        }
        if (!placed)
            return -1;
    }
    return 0;
}

static int bpe_lookup(const struct bpe_slot *tab, uint32_t a, uint32_t b,
                      uint32_t *rank, uint32_t *nid) {
    uint32_t h = mix32(a * 0x9e3779b1u ^ b);
    for (int p = 0; p < BPE_HCAP; p++) {
        uint32_t j = (h + (uint32_t)p) & (BPE_HCAP - 1);
        if (!tab[j].used)
            return 0;
        if (tab[j].a == a && tab[j].b == b) {
            *rank = tab[j].rank;
            *nid = tab[j].nid;
            return 1;
        }
    }
    return 0;
}

/* Left-to-right greedy pair merge, repeated until stable or cap. */
static uint32_t bpe_encode(const struct bpe_slot *tab, const unsigned char *text,
                           uint32_t ntext, uint32_t *cur, uint32_t *nxt) {
    for (uint32_t i = 0; i < ntext; i++)
        cur[i] = text[i];
    uint32_t len = ntext;
    for (int pass = 0; pass < BPE_MAX_PASSES; pass++) {
        uint32_t out = 0;
        int merged = 0;
        for (uint32_t i = 0; i < len; i++) {
            uint32_t rank, nid;
            if (i + 1 < len && bpe_lookup(tab, cur[i], cur[i + 1], &rank, &nid)) {
                nxt[out++] = nid;
                i++;
                merged = 1;
            } else {
                nxt[out++] = cur[i];
            }
        }
        memcpy(cur, nxt, (size_t)out * sizeof(uint32_t));
        len = out;
        if (!merged)
            break;
    }
    return len;
}

static void fill_corpus(unsigned char *text, size_t n) {
    static const char pat[] =
        "the quick brown fox jumps over the lazy dog 0123456789 "
        "Attention is all you need. Transformer tokenizer warmup. ";
    size_t plen = sizeof(pat) - 1;
    for (size_t i = 0; i < n; i++)
        text[i] = (unsigned char)pat[i % plen];
}

int scene_tokenize(const struct scene_cfg *cfg, struct scene_result *out) {
    memset(out, 0, sizeof(*out));
    out->unit_name = "tokens";

    int n_docs = cfg->n;
    int doc_bytes = cfg->h * cfg->w;
    if (n_docs < 1 || doc_bytes < 1) {
        out->skipped = 1;
        out->skip_reason = "invalid shape (need n>=1 and h*w>=1)";
        return -1;
    }

    uint32_t *ma = malloc((size_t)BPE_MERGES * sizeof(uint32_t));
    uint32_t *mb = malloc((size_t)BPE_MERGES * sizeof(uint32_t));
    struct bpe_slot *tab = malloc((size_t)BPE_HCAP * sizeof(*tab));
    size_t corpus = (size_t)n_docs * (size_t)doc_bytes;
    unsigned char *text = malloc(corpus);
    uint32_t *cur = malloc((size_t)doc_bytes * sizeof(uint32_t));
    uint32_t *nxt = malloc((size_t)doc_bytes * sizeof(uint32_t));
    if (!ma || !mb || !tab || !text || !cur || !nxt) {
        free(ma); free(mb); free(tab); free(text); free(cur); free(nxt);
        out->skipped = 1;
        out->skip_reason = "oom";
        return -1;
    }

    bpe_make_merges(ma, mb);
    if (bpe_build_hash(tab, ma, mb) != 0) {
        free(ma); free(mb); free(tab); free(text); free(cur); free(nxt);
        out->skipped = 1;
        out->skip_reason = "bpe hash full";
        return -1;
    }
    fill_corpus(text, corpus);

    uint64_t checksum = 0;
    uint64_t ntok_all = 0;
    uint64_t iters = cfg->iters;
    for (uint64_t t = 0; t < iters; t++) {
        for (int d = 0; d < n_docs; d++) {
            uint32_t ntok = bpe_encode(tab, text + (size_t)d * (size_t)doc_bytes,
                                       (uint32_t)doc_bytes, cur, nxt);
            ntok_all += ntok;
            checksum += cur[0];
            checksum += cur[ntok - 1];
            checksum += ntok;
            checksum += (uint64_t)t;
        }
    }

    out->iters_done = iters;
    out->bytes_in = corpus * iters;
    out->units_done = ntok_all;
    out->checksum = checksum;
    out->skipped = 0;

    free(ma); free(mb); free(tab); free(text); free(cur); free(nxt);
    return 0;
}
